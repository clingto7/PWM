"""Generate and evaluate independent Hunyuan meshes from checked RGB evidence.

Each object keeps its raw mesh, several decimation tiers and a diagnostic record.
Only a calibrated original-view fit and a separately validated hull produce
entity-local geometry eligible for later physics verification.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.indoor_objects import da3_mask_proxy, object_physics, skeleton_mesh_bridge
from experiments.indoor_static import da3_observation, da3_single_completion
from experiments.indoor_static.da3_geometry import load_prediction

from .contracts import sha256
from .object_fit import (FitLimits, Mesh, evaluate_object_meshes,
                         place_like_reference, scaled_view_evidence)

SCHEMA = "pwm.independent-object-mesh-stage.v1"
PROFILE_SCHEMA = "pwm.object-fit-limits.v1"
YAW_DEGREES = list(range(0, 360, 45))


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _profile(path: Path | None) -> tuple[FitLimits | None, dict | None, str | None]:
    if path is None:
        return None, None, None
    doc = json.loads(path.read_text())
    if (doc.get("schema") != PROFILE_SCHEMA or
            not isinstance(doc.get("development_observation_sha256"), list) or
            not doc["development_observation_sha256"] or
            any(not isinstance(value, str) or len(value) != 64 for value in doc["development_observation_sha256"])):
        raise ValueError("fit profile must identify development observations")
    limits = FitLimits(**doc["fit_limits"])
    if limits.yaw_margin_min <= 0:
        raise ValueError("fit profile must require positive orientation evidence")
    simplification = doc["simplification_limits"]
    if (not isinstance(simplification, dict) or
            set(simplification) != {"silhouette_iou_min", "edge_f1_min", "depth_mae_max_m"} or
            any(not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in simplification.values())):
        raise ValueError("invalid simplification limits")
    if (not 0 <= simplification["silhouette_iou_min"] <= 1 or
            not 0 <= simplification["edge_f1_min"] <= 1 or
            simplification["depth_mae_max_m"] < 0):
        raise ValueError("invalid simplification quality range")
    return limits, simplification, sha256(path)


def _tiers(face_count: int) -> list[int]:
    if face_count < 4:
        raise ValueError("raw mesh has too few faces")
    return sorted({max(4, round(face_count * ratio)) for ratio in (.5, .25, .125)}
                  - {face_count}, reverse=True)


def _mesh(path: Path) -> Mesh:
    import trimesh

    loaded = trimesh.load(path, force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError("model output is not one triangle mesh")
    return Mesh(np.asarray(loaded.vertices), np.asarray(loaded.faces))


def _geometry(raw: Mesh, selected: Mesh, dimensions: np.ndarray, center: np.ndarray,
              yaw: float, output: Path) -> dict:
    import trimesh

    fitted = place_like_reference(selected, raw, dimensions, center, yaw)
    visual = trimesh.Trimesh(vertices=fitted.vertices - center, faces=fitted.faces,
                             process=False)
    hull = visual.convex_hull
    if len(hull.faces) < 4 or not hull.is_watertight or hull.volume <= 0:
        raise ValueError("generated collision hull is not closed positive-volume geometry")
    visual.export(output / "visual_local.obj")
    hull.export(output / "collision_local.obj")
    return {"visual_faces": len(visual.faces), "hull_faces": len(hull.faces),
            "hull_volume_m3": float(hull.volume)}


def _candidate(output: Path, *, rgb: Path, mask: np.ndarray,
               aligned_mask: np.ndarray, entry: dict,
               proxy: dict, floor_plane: np.ndarray, optical_depth: np.ndarray,
               intrinsics: np.ndarray, scale: float, weights: Path,
               fit_limits: FitLimits | None, simplification_limits: dict | None,
               provider) -> dict:
    output.mkdir(parents=True)
    started = time.perf_counter()
    record = {"object_id": entry["object_id"], "status": "candidate",
              "stage_status": "running", "failure_reason": None,
              "timing_s": {}, "tiers": []}
    phase = "crop"
    try:
        rgba, crop = skeleton_mesh_bridge.prepare_rgba(rgb, mask)
        rgba.save(output / "visual_input.png")
        record["crop"] = crop
        phase = "model_generation"
        model_started = time.perf_counter()
        if provider is None:
            import torch
            torch.manual_seed(42)
        record["model"] = (provider or object_physics.hunyuan_provider)(
            output / "visual_input.png", output / "raw.glb", weights)
        record["timing_s"]["model"] = time.perf_counter() - model_started
        raw = _mesh(output / "raw.glb")
        phase = "decimation"
        candidates, paths = [], []
        decimation_started = time.perf_counter()
        for target in _tiers(len(raw.faces)):
            path = output / f"tier_{target}.glb"
            shutil.copyfile(output / "raw.glb", path)
            tier = {"target_faces": target, "file": path.name}
            try:
                tier["decimation"] = object_physics.decimate_visual_glb(path, target)
                mesh = _mesh(path)
                candidates.append(mesh)
                paths.append(path)
                tier["actual_faces"] = len(mesh.faces)
                tier["status"] = "complete"
            except Exception as exc:
                tier["status"] = "failed"
                tier["failure_reason"] = str(exc)
            record["tiers"].append(tier)
        record["timing_s"]["decimation"] = time.perf_counter() - decimation_started
        if not candidates:
            raise ValueError("all decimation tiers failed")
        phase = "image_fit"
        evaluation_started = time.perf_counter()
        aligned, depth_m, k = scaled_view_evidence(aligned_mask, optical_depth,
                                                    intrinsics, scale)
        dimensions = np.asarray(proxy["dimensions_m"], dtype=np.float64)
        center = np.asarray(proxy["center_world_m"], dtype=np.float64).copy()
        plane = np.asarray(floor_plane, dtype=np.float64)
        if (plane.shape != (4,) or not np.isfinite(plane).all() or plane[1] <= 0 or
                dimensions.shape != (3,) or np.any(dimensions <= 0)):
            raise ValueError("object support prior is invalid")
        center[1] = ((-plane[3] - plane[0] * center[0] - plane[2] * center[2]) /
                     plane[1] + dimensions[1] / 2)
        fit = evaluate_object_meshes(raw, candidates, dimensions, center, k,
                                     aligned, depth_m, plane, YAW_DEGREES,
                                     fit_limits=fit_limits,
                                     simplification_limits=simplification_limits)
        record["timing_s"]["evaluation"] = time.perf_counter() - evaluation_started
        record["evaluation"] = fit
        record["placement"] = {"center_world_m": center.tolist(),
                               "dimensions_m": dimensions.tolist(),
                               "yaw_candidates_deg": YAW_DEGREES,
                               "floor_support_fraction": proxy["floor_support_fraction"],
                               "footprint_floor_coverage": proxy["footprint_floor_coverage"],
                               "static_clearance": proxy["static_clearance"]}
        support_ok = (proxy["floor_support_fraction"] >= .05 and
                      proxy["footprint_floor_coverage"] == 1 and
                      proxy["static_clearance"] is True and
                      proxy["depth_samples"] >= 24)
        if fit["status"] == "shape_verified" and support_ok and provider is None:
            chosen = fit["selected_index"]
            phase = "collision_geometry"
            geometry_started = time.perf_counter()
            record["geometry"] = _geometry(raw, candidates[chosen], dimensions,
                                           center, fit["fit"]["best"]["yaw_deg"], output)
            record["timing_s"]["geometry"] = time.perf_counter() - geometry_started
            record["selected_tier"] = paths[chosen].name
            record["status"] = "fit_and_hull_verified"
        else:
            record["failure_reason"] = (
                fit["failure_reason"] if fit["status"] != "shape_verified" else
                "injected model provider is fixture evidence only" if provider is not None else
                "observed floor support or static clearance unverified")
        record["stage_status"] = ("failed" if fit.get("lowpoly") is not None and
                                  fit["lowpoly"]["status"] == "failed" else "complete")
        if record["stage_status"] == "failed":
            record["failure_phase"] = "decimation_quality"
    except Exception as exc:
        record["failure_reason"] = str(exc)
        record["failure_phase"] = phase
        record["stage_status"] = "failed"
    record["timing_s"]["total"] = time.perf_counter() - started
    return record


def _inventory(output: Path) -> dict[str, str]:
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("object mesh stage contains a symlink")
    return {path.relative_to(output).as_posix(): sha256(path)
            for path in output.rglob("*") if path.is_file() and path != output / "stage.json"}


def run(da3_dir: Path, completion_dir: Path, proposals_path: Path, weights: Path,
        output: Path, *, profile_path: Path | None = None, provider=None) -> dict:
    started = time.perf_counter()
    da3_dir, completion_dir, proposals_path, weights, output = (Path(value).resolve()
        for value in (da3_dir, completion_dir, proposals_path, weights, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("object mesh output must be empty")
    da3_observation.check(da3_dir)
    da3_single_completion.check(completion_dir)
    completion = json.loads((completion_dir / "run.json").read_text())
    if sha256(proposals_path) != completion["inputs"]["sam_proposals_sha256"]:
        raise ValueError("SAM archive differs from checked completion")
    limits, simplification, profile_hash = _profile(Path(profile_path) if profile_path else None)
    checkpoint = weights / "hunyuan3d-dit-v2-1" / "model.fp16.ckpt"
    if provider is None and (not checkpoint.is_file() or checkpoint.is_symlink()):
        raise ValueError("local Hunyuan 2.1 shape checkpoint required")
    prediction = load_prediction(da3_dir / "prediction.npz")
    scene = json.loads((completion_dir / "scene.json").read_text())
    floor = np.asarray(scene["floor"]["plane"], dtype=np.float64)
    scale = float(scene["source"]["eye_height_calibration"]["depth_to_scene_scale"])
    frame = json.loads((da3_dir / "run.json").read_text())["input"]["frames"][0]["file"]
    rgb_path = da3_dir / "inputs" / frame
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    _, first, final = da3_mask_proxy.preprocess_rgb(rgb, 504)
    with np.load(proposals_path, allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"], dtype=bool)
    index = json.loads((completion_dir / "objects.json").read_text())["objects"]
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in index:
        object_id = entry["object_id"]
        source = json.loads((completion_dir / entry["record"]).read_text())
        proposal_index = source["inference"]["sam_proposal_index"]
        mask = masks[proposal_index]
        if mask.shape != rgb.shape[:2]:
            raise ValueError("selected SAM mask differs from source RGB")
        aligned = da3_mask_proxy.align_mask(mask, first, final)
        record = _candidate(output / object_id, rgb=rgb_path, mask=mask,
                            aligned_mask=aligned,
                            entry=entry, proxy=source["proxy"], floor_plane=floor,
                            optical_depth=prediction.depth[0],
                            intrinsics=prediction.intrinsics[0], scale=scale,
                            weights=weights, fit_limits=limits,
                            simplification_limits=simplification, provider=provider)
        # Fitting uses aligned pixels; crop generation uses the original SAM mask.
        # Store the alignment hash so a later promotion can check this exact view.
        record["aligned_mask_sha256"] = __import__("hashlib").sha256(
            np.packbits(aligned).tobytes()).hexdigest()
        _write(output / object_id / "report.json", record)
        records.append({"object_id": object_id, "report": f"{object_id}/report.json",
                        "status": record["status"]})
    stage = {"schema": SCHEMA, "status": "complete", "source": {
        "da3_run_sha256": sha256(da3_dir / "run.json"),
        "prediction_sha256": sha256(da3_dir / "prediction.npz"),
        "completion_run_sha256": sha256(completion_dir / "run.json"),
        "proposals_sha256": sha256(proposals_path), "profile_sha256": profile_hash,
        "hunyuan_weight_sha256": sha256(checkpoint) if provider is None else None},
        "model_implementation": ("hunyuan3d-2.1-shape-only" if provider is None
                                 else "injected_provider_fixture"),
        "source_paths": {"da3": str(da3_dir), "completion": str(completion_dir),
                         "proposals": str(proposals_path),
                         "hunyuan_weights": str(weights),
                         "profile": str(profile_path.resolve()) if profile_path else None},
        "objects": records,
        "failed_object_count": sum(1 for entry in records if
            json.loads((output / entry["report"]).read_text())["stage_status"] == "failed"),
        "timing_s": {"total": time.perf_counter() - started},
        "inventory": _inventory(output)}
    _write(output / "stage.json", stage)
    return stage


def check(output: Path) -> dict:
    output = Path(output)
    if output.is_symlink():
        raise ValueError("object mesh output cannot be a symlink")
    output = output.resolve()
    stage = json.loads((output / "stage.json").read_text())
    if stage.get("schema") != SCHEMA or stage.get("status") != "complete":
        raise ValueError("invalid object mesh stage")
    if _inventory(output) != stage["inventory"]:
        raise ValueError("object mesh artifact hash mismatch")
    paths = stage["source_paths"]
    source = stage["source"]
    for key, path in (("da3_run_sha256", Path(paths["da3"]) / "run.json"),
                      ("prediction_sha256", Path(paths["da3"]) / "prediction.npz"),
                      ("completion_run_sha256", Path(paths["completion"]) / "run.json"),
                      ("proposals_sha256", Path(paths["proposals"]))):
        if sha256(path) != source[key]:
            raise ValueError(f"object mesh source changed: {key}")
    da3_observation.check(Path(paths["da3"]))
    da3_single_completion.check(Path(paths["completion"]))
    completion = json.loads((Path(paths["completion"]) / "run.json").read_text())
    if source["proposals_sha256"] != completion["inputs"]["sam_proposals_sha256"]:
        raise ValueError("object meshes use a different SAM archive")
    if paths["profile"] is not None and sha256(Path(paths["profile"])) != source["profile_sha256"]:
        raise ValueError("object fit profile changed")
    if paths["profile"] is not None:
        _profile(Path(paths["profile"]))
    if stage["model_implementation"] == "hunyuan3d-2.1-shape-only":
        checkpoint = Path(paths["hunyuan_weights"]) / "hunyuan3d-dit-v2-1/model.fp16.ckpt"
        if sha256(checkpoint) != source["hunyuan_weight_sha256"]:
            raise ValueError("Hunyuan shape checkpoint changed")
    elif stage["model_implementation"] != "injected_provider_fixture":
        raise ValueError("unknown object mesh implementation")
    expected_ids = [item["object_id"] for item in
                    json.loads((Path(paths["completion"]) / "objects.json").read_text())["objects"]]
    if [item["object_id"] for item in stage["objects"]] != expected_ids:
        raise ValueError("object mesh IDs differ from completion")
    for item in stage["objects"]:
        report = json.loads((output / item["report"]).read_text())
        if item["object_id"] != report["object_id"] or item["status"] != report["status"]:
            raise ValueError("object mesh report index differs")
        if report["status"] == "fit_and_hull_verified":
            if (report["evaluation"]["status"] != "shape_verified" or
                    not (output / item["object_id"] / "visual_local.obj").is_file() or
                    not (output / item["object_id"] / "collision_local.obj").is_file()):
                raise ValueError("verified object geometry is missing")
            if (stage["model_implementation"] != "hunyuan3d-2.1-shape-only" or
                    report["model"].get("weights_sha256") != source["hunyuan_weight_sha256"] or
                    not any(tier.get("file") == report.get("selected_tier") and
                            tier.get("status") == "complete" for tier in report["tiers"]) or
                    report["geometry"]["hull_volume_m3"] <= 0):
                raise ValueError("verified object lacks model, tier or hull evidence")
        elif report["status"] != "candidate" or not report["failure_reason"]:
            raise ValueError("object candidate lacks failure reason")
        if report["stage_status"] not in ("complete", "failed"):
            raise ValueError("object stage status is invalid")
        if report["stage_status"] == "failed" and not report.get("failure_phase"):
            raise ValueError("failed object lacks a failure phase")
        if report["status"] == "fit_and_hull_verified" and report["stage_status"] != "complete":
            raise ValueError("verified geometry cannot have a failed stage")
    failed_count = sum(json.loads((output / item["report"]).read_text())["stage_status"] == "failed"
                       for item in stage["objects"])
    if stage.get("failed_object_count") != failed_count:
        raise ValueError("object failure count differs")
    return stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("run")
    for name in ("da3_dir", "completion_dir", "proposals", "weights", "output"):
        builder.add_argument(name, type=Path)
    builder.add_argument("--profile", type=Path)
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    args = parser.parse_args()
    result = (run(args.da3_dir, args.completion_dir, args.proposals, args.weights,
                  args.output, profile_path=args.profile)
              if args.command == "run" else check(args.output))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
