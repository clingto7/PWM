"""Extract visible structural meshes from one metric DA3 view.

This stage keeps the source view's measured triangles. It does not complete
unseen walls or a ceiling. Occluding object masks must be supplied by the
upstream discovery stage; masked pixels remain unknown here.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from .contracts import check_stage, record_stage, sha256
except ImportError:  # direct script execution
    from contracts import check_stage, record_stage, sha256

CLASSES = ("floor", "wall", "ceiling")
CLASS_CODE = {name: index + 1 for index, name in enumerate(CLASSES)}


def _supported_region(triangles: np.ndarray, shape: tuple[int, int], label: str) -> np.ndarray:
    """Keep broad image-anchored patches; small props remain unknown."""
    height, width = shape
    occupied = np.zeros(shape, dtype=bool)
    occupied.ravel()[triangles.reshape(-1)] = True
    accepted = np.zeros(shape, dtype=bool)
    visited = np.zeros(shape, dtype=bool)
    minimum = max(50, int(height * width * (0.08 if label == "ceiling" else 0.04)))
    for seed_y, seed_x in zip(*np.nonzero(occupied)):
        if visited[seed_y, seed_x]:
            continue
        queue = deque([(int(seed_y), int(seed_x))])
        visited[seed_y, seed_x] = True
        component = []
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < height and 0 <= xx < width and occupied[yy, xx] and not visited[yy, xx]:
                    visited[yy, xx] = True
                    queue.append((yy, xx))
        if len(component) < minimum:
            continue
        xs = [x for _, x in component]
        ys = [y for y, _ in component]
        if label == "wall" and not (min(xs) <= 1 or max(xs) >= width - 2 or min(ys) <= 1):
            continue
        if label == "ceiling" and (min(ys) > 1 or max(xs) - min(xs) < width * 0.5):
            continue
        for y, x in component:
            accepted[y, x] = True
    return accepted


def visible_surfaces(depth: np.ndarray, intrinsics: np.ndarray,
                     floor_pixels: np.ndarray, excluded_pixels: np.ndarray,
                     *, scale: float = 1.0, max_depth_jump_m: float = 0.25
                     ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Return shared-camera xyz, indexed triangles by class, and pixel coverage.

    Coordinates are x right, y up, z forward in meters. Zero coverage is
    unknown. Floor evidence comes from the independently fitted floor plane.
    Wall and ceiling labels require local depth geometry and are conservative
    geometric hypotheses, not semantic segmentation labels.
    """
    depth = np.asarray(depth, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    floor = np.asarray(floor_pixels)
    excluded = np.asarray(excluded_pixels)
    if depth.ndim != 2 or min(depth.shape, default=0) < 2:
        raise ValueError("depth must be at least 2 by 2")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or
            not np.allclose(k[2], [0, 0, 1], atol=1e-8, rtol=0) or
            np.linalg.cond(k) > 1e12):
        raise ValueError("invalid camera intrinsics")
    if floor.shape != depth.shape or floor.dtype != bool or excluded.shape != depth.shape or excluded.dtype != bool:
        raise ValueError("floor and excluded masks must be boolean depth-sized arrays")
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(max_depth_jump_m) or max_depth_jump_m <= 0:
        raise ValueError("invalid scale or depth jump")
    height, width = depth.shape
    rows, cols = np.indices(depth.shape)
    rays = np.stack((cols, rows, np.ones_like(cols)), axis=-1) @ np.linalg.inv(k).T
    points = rays * depth[..., None] * scale
    points[..., 1] *= -1
    usable = np.isfinite(depth) & (depth > 0) & ~excluded
    faces = {name: [] for name in CLASSES}
    coverage = np.zeros(depth.shape, dtype=np.uint8)
    for row in range(height - 1):
        for col in range(width - 1):
            corners = ((row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1))
            for triangle in ((0, 1, 2), (1, 3, 2)):
                pixels = [corners[i] for i in triangle]
                if any(not usable[y, x] for y, x in pixels):
                    continue
                optical = np.array([depth[y, x] for y, x in pixels]) * scale
                if optical.max() - optical.min() > max_depth_jump_m:
                    continue
                vertices = np.array([points[y, x] for y, x in pixels])
                normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
                length = np.linalg.norm(normal)
                if length < 1e-8:
                    continue
                vertical_component = abs(normal[1] / length)
                if all(floor[y, x] for y, x in pixels) and vertical_component >= 0.8:
                    label = "floor"
                elif vertical_component <= 0.35:
                    label = "wall"
                elif vertical_component >= 0.8 and vertices[:, 1].min() > 0.3:
                    label = "ceiling"
                else:
                    continue
                faces[label].append([y * width + x for y, x in pixels])
    accepted_faces = {}
    for label, triangles in faces.items():
        indexed = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        if label in ("wall", "ceiling") and len(indexed):
            supported = _supported_region(indexed, depth.shape, label)
            indexed = indexed[np.all(supported.ravel()[indexed], axis=1)]
        accepted_faces[label] = indexed
        if len(indexed):
            coverage.ravel()[indexed.reshape(-1)] = CLASS_CODE[label]
    return points.reshape(-1, 3), accepted_faces, coverage


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write only vertices used by a structural surface."""
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("surface mesh requires at least one triangle")
    used, remapped = np.unique(faces.reshape(-1), return_inverse=True)
    if used.min() < 0 or used.max() >= len(vertices):
        raise ValueError("surface face index out of bounds")
    lines = [f"v {x:.8g} {y:.8g} {z:.8g}" for x, y, z in vertices[used]]
    lines.extend(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in remapped.reshape(-1, 3))
    path.write_text("\n".join(lines) + "\n")


def write_surfaces(output: Path, vertices: np.ndarray,
                   faces: dict[str, np.ndarray], coverage: np.ndarray,
                   *, observation_sha256: str, lineage: dict | None = None) -> dict:
    """Save observed-only meshes and an explicit unknown-pixel map."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("surface output must be empty")
    if not len(faces["floor"]):
        raise ValueError("structural output requires observed floor")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp)
        records = {}
        for label in CLASSES:
            triangles = faces[label]
            if len(triangles):
                name = "floor_observed.obj" if label == "floor" else f"{label}_candidate.obj"
                write_obj(staging / name, vertices, triangles)
                records[label] = {"mesh": name, "triangles": int(len(triangles)),
                                  "geometry_evidence": "observed",
                                  "classification_status": "supported" if label == "floor" else "candidate",
                                  "collision_eligible": label == "floor"}
        np.save(staging / "coverage.npy", coverage, allow_pickle=False)
        hashes = {path.name: sha256(path) for path in staging.iterdir() if path.is_file()}
        result = {"schema": "pwm.structural-surfaces.v1", "status": "complete",
                  "observation_sha256": observation_sha256,
                  "lineage": lineage or {},
                  "surfaces": records,
                  "files": hashes,
                  "coverage": {"file": "coverage.npy", "unknown_pixels": int(np.count_nonzero(coverage == 0)),
                               "shape_hw": list(coverage.shape)},
                  "limitations": ["wall labels are geometric hypotheses",
                                  "unobserved regions remain unknown and non-traversable",
                                  "missing ceiling is not completed"]}
        (staging / "surfaces.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        staging.replace(output)
    return result


def _build_checked_completion(da3_dir: Path, completion_dir: Path, output: Path) -> tuple[dict, dict]:
    """Use checked DA3 and automatic object exclusions to build observed surfaces.

    The completion stage supplies selected SAM indices. This function never
    chooses or edits a mask for a particular scene.
    """
    from PIL import Image

    from experiments.indoor_objects import da3_mask_proxy
    from experiments.indoor_static import da3_observation, da3_single_completion
    from experiments.indoor_static.da3_floor_support import fit_floor_support
    from experiments.indoor_static.da3_geometry import load_prediction

    da3_dir = Path(da3_dir).resolve()
    completion_dir = Path(completion_dir).resolve()
    started = time.perf_counter()
    da3_record = da3_observation.check(da3_dir)
    da3_single_completion.check(completion_dir)
    completion = json.loads((completion_dir / "run.json").read_text())
    if Path(completion["inputs"]["da3_dir"]).resolve() != da3_dir:
        raise ValueError("completion belongs to a different DA3 observation")
    frames = da3_record["input"]["frames"]
    if len(frames) != 1:
        raise ValueError("structural surface stage requires one image")
    prediction_path = da3_dir / "prediction.npz"
    prediction = load_prediction(prediction_path)
    scene = json.loads((completion_dir / "scene.json").read_text())
    exclusion_info = scene.get("object_mask_exclusion")
    excluded = np.zeros_like(prediction.depth[0], dtype=bool)
    selected_indices = []
    if exclusion_info:
        proposals_path = Path(completion["inputs"]["sam_proposals_path"])
        if sha256(proposals_path) != completion["inputs"]["sam_proposals_sha256"]:
            raise ValueError("object proposals changed after completion")
        rgb_path = da3_dir / "inputs" / frames[0]["file"]
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        _, first, final = da3_mask_proxy.preprocess_rgb(rgb, da3_record["parameters"]["process_res"])
        with np.load(proposals_path, allow_pickle=False) as archive:
            masks = np.asarray(archive["masks"], dtype=bool)
        selected_indices = exclusion_info["sam_indices"]
        if not selected_indices or len(set(selected_indices)) != len(selected_indices):
            raise ValueError("invalid automatic object exclusions")
        for index in selected_indices:
            if type(index) is not int or not 0 <= index < len(masks):
                raise ValueError("selected SAM proposal index out of bounds")
            excluded |= da3_mask_proxy.align_mask(masks[index], first, final)
        if excluded.shape != prediction.depth[0].shape:
            raise ValueError("aligned object mask does not match DA3 depth")
    validation_s = time.perf_counter() - started
    support = fit_floor_support(prediction.depth, prediction.intrinsics,
                                prediction.extrinsics, exclude_masks=excluded[None])
    floor_pixels = np.zeros_like(excluded)
    for x, y in support.frames[0]["observed_pixel_xy"]:
        floor_pixels[y, x] = True
    vertices, faces, coverage = visible_surfaces(
        prediction.depth[0], prediction.intrinsics[0], floor_pixels, excluded,
        scale=support.scale)
    if not len(faces["floor"]):
        raise ValueError("no observed floor triangles remain")
    geometry_s = time.perf_counter() - started - validation_s
    result = write_surfaces(output, vertices, faces, coverage,
                            observation_sha256=frames[0]["sha256"],
                            lineage={"da3_run_sha256": sha256(da3_dir / "run.json"),
                                     "prediction_sha256": sha256(prediction_path),
                                     "completion_run_sha256": sha256(completion_dir / "run.json"),
                                     "selected_sam_indices": selected_indices,
                                     "depth_to_scene_scale": support.scale})
    check_surfaces(output)
    return result, {"validation_s": validation_s, "geometry_s": geometry_s,
                    "write_and_check_s": time.perf_counter() - started - validation_s - geometry_s}


def run_checked_completion(da3_dir: Path, completion_dir: Path, output: Path) -> dict:
    """Produce a versioned stage record, retaining failures for later audit."""
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("surface output must be empty")
    started = time.perf_counter()
    try:
        result, timing = _build_checked_completion(da3_dir, completion_dir, output)
        source = {"da3_run_sha256": sha256(Path(da3_dir) / "run.json"),
                  "completion_run_sha256": sha256(Path(completion_dir) / "run.json"),
                  "prediction_sha256": sha256(Path(da3_dir) / "prediction.npz")}
        (output / "source.json").write_text(json.dumps(source, indent=2, sort_keys=True) + "\n")
        timing["total_s"] = time.perf_counter() - started
        record_stage(output, "reconstruction", ["source.json"],
                     ["surfaces.json", *result["files"]],
                     implementation="metric_da3_visible_structural_surfaces",
                     version="1", parameters={"surface_classes": list(CLASSES)},
                     timing_s=timing)
        check_run(output)
        return result
    except Exception as exc:
        if output.exists():
            shutil.rmtree(output)
        output.mkdir(parents=True, exist_ok=True)
        available_sources = {}
        for name, path in (("da3_run_sha256", Path(da3_dir) / "run.json"),
                           ("prediction_sha256", Path(da3_dir) / "prediction.npz"),
                           ("completion_run_sha256", Path(completion_dir) / "run.json")):
            if path.is_file():
                available_sources[name] = sha256(path)
        (output / "source.json").write_text(json.dumps(available_sources, indent=2, sort_keys=True) + "\n")
        (output / "failure.json").write_text(json.dumps({
            "schema": "pwm.structural-surfaces-failure.v1", "status": "failed",
            "stage": "reconstruction", "reason": str(exc),
            "source": available_sources,
            "elapsed_s": time.perf_counter() - started}, indent=2, sort_keys=True) + "\n")
        record_stage(output, "reconstruction", ["source.json"], ["failure.json"],
                     implementation="metric_da3_visible_structural_surfaces", version="1",
                     parameters={"surface_classes": list(CLASSES)},
                     timing_s={"total_s": time.perf_counter() - started},
                     status="failed", failure=str(exc))
        raise


def check_surfaces(output: Path) -> dict:
    """Verify the complete saved output without changing or rebuilding it."""
    output = Path(output)
    result = json.loads((output / "surfaces.json").read_text())
    if result.get("schema") != "pwm.structural-surfaces.v1" or result.get("status") != "complete":
        raise ValueError("unsupported structural surface artifact")
    records = result.get("surfaces")
    if not isinstance(records, dict) or set(records) - set(CLASSES) or "floor" not in records:
        raise ValueError("structural output requires observed floor")
    files = result.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("missing structural file hashes")
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("structural output contains a symlink")
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    expected = {"surfaces.json", *files}
    if (output / "source.json").exists() or (output / "stages/reconstruction.json").exists():
        expected |= {"source.json", "stages/reconstruction.json"}
    if actual != expected:
        raise ValueError("unexpected structural output files")
    for name, expected in files.items():
        if name != Path(name).name or sha256(output / name) != expected:
            raise ValueError(f"structural output hash mismatch: {name}")
    for label, record in records.items():
        expected_mesh = "floor_observed.obj" if label == "floor" else f"{label}_candidate.obj"
        expected_status = "supported" if label == "floor" else "candidate"
        if (record.get("mesh") != expected_mesh or record["mesh"] not in files or
                record.get("classification_status") != expected_status or
                record.get("collision_eligible") is not (label == "floor")):
            raise ValueError("structural surface mesh reference is invalid")
    coverage = np.load(output / "coverage.npy", allow_pickle=False)
    if (coverage.ndim != 2 or coverage.dtype != np.uint8 or
            not np.isin(coverage, [0, *CLASS_CODE.values()]).all() or
            list(coverage.shape) != result["coverage"]["shape_hw"]):
        raise ValueError("structural coverage shape mismatch")
    if int(np.count_nonzero(coverage == 0)) != result["coverage"]["unknown_pixels"]:
        raise ValueError("structural unknown coverage mismatch")
    return result


def check_run(output: Path, da3_dir: Path | None = None,
              completion_dir: Path | None = None) -> dict:
    """Check stage lineage; optionally recompute geometry from checked sources."""
    output = Path(output).resolve()
    if (output / "failure.json").exists():
        failure = json.loads((output / "failure.json").read_text())
        if (failure.get("schema") != "pwm.structural-surfaces-failure.v1" or
                failure.get("status") != "failed" or not failure.get("reason")):
            raise ValueError("invalid structural failure record")
        if any(p.is_symlink() for p in output.rglob("*")):
            raise ValueError("failed structural output contains a symlink")
        actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
        if actual != {"source.json", "failure.json", "stages/reconstruction.json"}:
            raise ValueError("failed structural output has unexpected files")
        source = json.loads((output / "source.json").read_text())
        if source != failure.get("source") or check_stage(output, "reconstruction")["status"] != "failed":
            raise ValueError("failed structural output has invalid lineage")
        if (da3_dir is None) != (completion_dir is None):
            raise ValueError("both upstream directories are required for source verification")
        if da3_dir is not None:
            for name, path in (("da3_run_sha256", Path(da3_dir) / "run.json"),
                               ("prediction_sha256", Path(da3_dir) / "prediction.npz"),
                               ("completion_run_sha256", Path(completion_dir) / "run.json")):
                if name in source and sha256(path) != source[name]:
                    raise ValueError(f"failed structural upstream source changed: {name}")
        return failure
    result = check_surfaces(output)
    stage = check_stage(output, "reconstruction")
    source = json.loads((output / "source.json").read_text())
    lineage = result.get("lineage")
    if not isinstance(lineage, dict) or any(source.get(name) != lineage.get(name)
                                            for name in ("da3_run_sha256", "completion_run_sha256",
                                                         "prediction_sha256")):
        raise ValueError("structural source lineage mismatch")
    if stage["status"] != "complete" or stage["implementation"] != "metric_da3_visible_structural_surfaces":
        raise ValueError("invalid structural stage implementation")
    if (da3_dir is None) != (completion_dir is None):
        raise ValueError("both upstream directories are required for source verification")
    if da3_dir is not None:
        da3_dir, completion_dir = Path(da3_dir), Path(completion_dir)
        for name, path in (("da3_run_sha256", da3_dir / "run.json"),
                           ("prediction_sha256", da3_dir / "prediction.npz"),
                           ("completion_run_sha256", completion_dir / "run.json")):
            if sha256(path) != source[name]:
                raise ValueError(f"structural upstream source changed: {name}")
        with tempfile.TemporaryDirectory(prefix="pwm-structural-check-", dir=output.parent) as temp:
            rebuilt, _ = _build_checked_completion(da3_dir, completion_dir, Path(temp) / "rebuilt")
            rebuilt_root = Path(temp) / "rebuilt"
            if rebuilt["files"] != result["files"] or sha256(rebuilt_root / "surfaces.json") != sha256(output / "surfaces.json"):
                raise ValueError("structural geometry differs from checked upstream sources")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("run")
    build.add_argument("da3_dir", type=Path)
    build.add_argument("completion_dir", type=Path)
    build.add_argument("output", type=Path)
    check = commands.add_parser("check")
    check.add_argument("output", type=Path)
    check.add_argument("--da3-dir", type=Path)
    check.add_argument("--completion-dir", type=Path)
    args = parser.parse_args()
    try:
        result = (run_checked_completion(args.da3_dir, args.completion_dir, args.output)
                  if args.command == "run" else check_run(args.output, args.da3_dir, args.completion_dir))
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
