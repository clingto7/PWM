"""Read-only measurements for one checked single-RGB pipeline case.

These measurements aid a human Spec #42 review; they are not acceptance claims.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contracts import load_scene_package
from .package_physics import PyBulletWorld
from .single_rgb_pipeline import check as check_pipeline

SCHEMA = "pwm.single-rgb-case-audit.v1"


def _pixel_bbox(coverage: np.ndarray, code: int) -> list[int] | None:
    ys, xs = np.nonzero(coverage == code)
    return ([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if len(xs) else None)


def _object_details(root: Path) -> dict:
    stage_path = root / "stage.json"
    if not stage_path.is_file():
        return {"status": "unavailable"}
    stage = json.loads(stage_path.read_text())
    objects = []
    for item in stage["objects"]:
        report = json.loads((root / item["report"]).read_text())
        evaluation = report.get("evaluation", {})
        fit = evaluation.get("fit", {})
        lowpoly = evaluation.get("lowpoly") or {}
        objects.append({
            "id": item["object_id"], "status": report["status"],
            "stage_status": report["stage_status"],
            "failure_phase": report.get("failure_phase"),
            "failure_reason": report.get("failure_reason"),
            "model": report.get("model"),
            "original_view_fit": {"status": fit.get("status"),
                                  "best": fit.get("best"),
                                  "yaw_score_margin": fit.get("yaw_score_margin")},
            "support": report.get("placement"),
            "decimation_tiers": report.get("tiers", []),
            "lowpoly_selection": {"status": lowpoly.get("status"),
                                  "selected_index": lowpoly.get("selected_index"),
                                  "thresholds": lowpoly.get("thresholds"),
                                  "trials": lowpoly.get("trials", [])},
            "selected_tier": report.get("selected_tier"),
            "collision_geometry": report.get("geometry")})
    return {"status": "available", "model_implementation": stage["model_implementation"],
            "profile_sha256": stage["source"]["profile_sha256"], "objects": objects}


def inspect(output: Path, *, build_check=None, replay: bool = True,
            physics_factory=None) -> dict:
    checked = check_pipeline(output, build_check=build_check, replay=replay,
                             physics_factory=physics_factory)
    output = Path(output).resolve()
    pipeline = json.loads((output / "pipeline.json").read_text())
    result = {"schema": SCHEMA, "pipeline_status": checked["status"],
              "checked_stages": checked["completed_stages"],
              "replay_checked": replay and "physics" in checked["completed_stages"],
              "source_rgb_sha256": pipeline["inputs"].get("rgb_sha256"),
              "original_rgb_source_sha256": pipeline["inputs"].get("rgb_source_sha256"),
              "build_revision": None, "observation_implementation": None,
              "proposal_implementation": None,
              "failure": checked["failure"], "evidence": {}, "evidence_gaps": [],
              "pending_review": ["human scene and motion quality review"]}
    done = set(checked["completed_stages"])
    if "build" in done:
        chain = json.loads((output / "build/chain.json").read_text())
        result["build_revision"] = chain.get("revision")
        result["observation_implementation"] = chain.get("observation_implementation")
        result["proposal_implementation"] = chain.get("proposal_implementation")
        scene = load_scene_package(output / "build/scene_package/package")
        interaction = scene["interaction"]
        result["evidence"]["package"] = {
            "observation_sha256": scene["observation_sha256"],
            "trusted_cell_count": len(interaction.get("trusted_cells_xz", [])),
            "observed_floor_cells": interaction.get("observed_cell_count"),
            "near_camera_inferred_floor_cells": interaction.get("near_camera_inferred_cell_count"),
            "object_only_inferred_floor_cells": interaction.get("object_only_inferred_cell_count"),
            "surfaces": [{"id": row["id"], "class": row["class"],
                          "visual_mesh": row["visual_mesh"],
                          "collision_mesh": row["collision_mesh"],
                          "evidence": [item["kind"] for item in row["evidence"]]}
                         for row in scene["surfaces"]],
            "wall_ceiling_candidates": [{"id": row["id"], "class": row["class_guess"]}
                                        for row in scene.get("surface_candidates", [])],
            "objects": [{"id": row["id"], "state": row["state"],
                         "visual_mesh": row.get("visual_mesh"),
                         "collision_mesh": row.get("collision_mesh"),
                         "fit": row.get("fit"), "failure_reason": row.get("failure_reason")}
                        for row in scene["objects"]]}
        result["evidence"]["object_mesh_stage"] = _object_details(output / "build/objects")
        if result["evidence"]["object_mesh_stage"].get("model_implementation") == "injected_provider_fixture":
            result["evidence_gaps"].append("object shape used a fixture provider")
        candidate_classes = {row["class_guess"] for row in scene.get("surface_candidates", [])}
        for label in ("wall", "ceiling"):
            if label not in candidate_classes:
                result["evidence_gaps"].append(f"no observed {label} candidate")
        if not any(row["state"] == "verified_movable" for row in scene["objects"]):
            result["evidence_gaps"].append("no verified movable object")
        structural = output / "build/structure"
        if (structural / "surfaces.json").is_file():
            record = json.loads((structural / "surfaces.json").read_text())
            coverage = np.load(structural / "coverage.npy", allow_pickle=False)
            counts = {label: int(np.count_nonzero(coverage == code))
                      for code, label in enumerate(("unknown", "floor", "wall", "ceiling"))}
            result["evidence"]["structure"] = {
                "status": "available", "pixel_counts": counts,
                "bounds_convention": "[x_min, y_min, x_max_exclusive, y_max_exclusive]",
                "observed_pixel_bounds_xyxy": {
                    label: _pixel_bbox(coverage, code)
                    for code, label in enumerate(("unknown", "floor", "wall", "ceiling"))},
                "shape_hw": list(coverage.shape),
                "surface_triangles": {key: value["triangles"]
                                      for key, value in record["surfaces"].items()}}
        else:
            result["evidence"]["structure"] = {"status": "unavailable"}
    if "physics" in done:
        trajectory = json.loads((output / "physics/trajectory.json").read_text())
        result["evidence"]["physics"] = {
            "backend": trajectory["backend"], "steps": len(trajectory["steps"]),
            "measurements": trajectory["measurements"],
            "fixed_displacement_m": trajectory["fixed_displacement_m"]}
        if trajectory["backend"] != PyBulletWorld.name:
            result["evidence_gaps"].append("physics backend is not PyBullet")
        if trajectory["measurements"]["contact_step_count"] == 0:
            result["evidence_gaps"].append("no player-object contact recorded")
        if not any(distance > 0 for distance in
                   trajectory["measurements"]["object_displacement_m"].values()):
            result["evidence_gaps"].append("no movable object displacement recorded")
    for stage in ("proxy24", "proxy30"):
        if stage in done:
            ledger = json.loads((output / stage / "ledger.json").read_text())
            result["evidence"][stage] = {
                "backend": ledger["backend"], "fps": ledger["fps"],
                "size_wh": [ledger["width"], ledger["height"]],
                "frame_count": len(ledger["frames"]),
                "first_time_s": ledger["frames"][0]["time_s"],
                "last_time_s": ledger["frames"][-1]["time_s"],
                "rgb_video": str(output / stage / "rgb.mp4")}
    if "v2v" in done:
        ledger = json.loads((output / "v2v/ledger.json").read_text())
        result["evidence"]["v2v"] = {
            "frame_count": ledger["frame_count"], "fps": ledger["fps"],
            "model_video": str(output / "v2v" / ledger["video"]),
            "timing_s": ledger["timing_s"]}
    if result["evidence"].get("structure", {}).get("status") != "available":
        result["pending_review"].append("structural coverage artifact unavailable")
    if result["evidence"].get("object_mesh_stage", {}).get("status") != "available":
        result["pending_review"].append("object mesh selection records unavailable")
    if "v2v" not in done:
        result["pending_review"].append("EdenLive output unavailable")
    if not result["replay_checked"]:
        result["pending_review"].append("physics replay not checked")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(inspect(args.output, replay=not args.integrity_only),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
