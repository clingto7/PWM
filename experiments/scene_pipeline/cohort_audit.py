"""Read-only cross-case evidence inventory for Spec #42.

Every named input remains in the denominator, including failed or unreadable runs.
The result describes available evidence; human quality and cross-machine trials
are separate acceptance work.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .case_audit import inspect as inspect_case
from .contracts import sha256
from .package_physics import PyBulletWorld

SCHEMA = "pwm.single-rgb-cohort-audit.v1"


def inspect(indoor: dict[str, Path], vehicle: Path | None = None, *,
            build_check=None, replay: bool = True, physics_factory=None) -> dict:
    if not indoor or any(not name for name in indoor):
        raise ValueError("name at least one indoor input")
    if "vehicle" in indoor:
        raise ValueError("vehicle is reserved for the original vehicle case")
    if len({Path(path).resolve() for path in indoor.values()}) != len(indoor):
        raise ValueError("each indoor input needs a distinct output directory")
    if vehicle is not None and Path(vehicle).resolve() in {
            Path(path).resolve() for path in indoor.values()}:
        raise ValueError("vehicle output must differ from indoor outputs")
    cases = {}
    entries = list(indoor.items())
    if vehicle is not None:
        entries.append(("vehicle", vehicle))
    for name, path in entries:
        try:
            cases[name] = inspect_case(path, build_check=build_check, replay=replay,
                                       physics_factory=physics_factory)
        except Exception as exc:
            cases[name] = {"pipeline_status": "unverifiable", "checked_stages": [],
                           "source_rgb_sha256": None, "evidence": {},
                           "integrity_error": f"{type(exc).__name__}: {exc}"}
    room_cases = [cases[name] for name in indoor]
    complete = [case for case in room_cases if case["pipeline_status"] == "complete"]
    hashes = [case["source_rgb_sha256"] for case in complete]
    revisions = [case.get("build_revision") for case in complete]
    real_models = all(case.get("observation_implementation") == "da3_nested_local" and
        case.get("proposal_implementation") == "sam2_1_large_uniform_grid" and
        case["evidence"].get("object_mesh_stage", {}).get("model_implementation") ==
            "hunyuan3d-2.1-shape-only" for case in room_cases)
    proxy24 = all("proxy24" in case["checked_stages"] for case in room_cases)
    proxy30 = any("proxy30" in case["checked_stages"] for case in room_cases)
    live_v2v = any("v2v" in case["checked_stages"] and
                   case["evidence"].get("proxy24", {}).get("backend") == "cuda"
                   for case in room_cases)
    pushed = any(case.get("replay_checked") and
                 case["evidence"].get("physics", {}).get("backend") == PyBulletWorld.name and
                 case["evidence"]["physics"]["measurements"]["contact_step_count"] > 0 and
                 any(distance > 0 for distance in case["evidence"]["physics"]
                     ["measurements"]["object_displacement_m"].values()) and
                 case["evidence"]["physics"]["fixed_displacement_m"] <= 1e-6
                 for case in room_cases)
    vehicle_source = Path(__file__).resolve().parents[1] / "first_image/input.jpg"
    vehicle_evidence = cases.get("vehicle", {}).get("evidence", {})
    vehicle_package = (vehicle is not None and vehicle_source.is_file() and
        cases["vehicle"]["pipeline_status"] == "complete" and
        cases["vehicle"].get("original_rgb_source_sha256") == sha256(vehicle_source) and
        any(row["class"] == "floor" for row in
            vehicle_evidence.get("package", {}).get("surfaces", [])) and
        any(row.get("state") == "verified_movable" and row.get("visual_mesh") for row in
            vehicle_evidence.get("package", {}).get("objects", [])) and
        vehicle_evidence.get("object_mesh_stage", {}).get("model_implementation") ==
            "hunyuan3d-2.1-shape-only" and
        any(row.get("model") for row in vehicle_evidence["object_mesh_stage"]["objects"]) and
        "proxy24" in vehicle_evidence)
    return {"schema": SCHEMA, "indoor_input_count": len(indoor),
            "indoor_complete_count": len(complete),
            "indoor_failed_or_unverifiable_count": len(indoor) - len(complete),
            "cases": cases,
            "automatic_evidence": {
                "two_distinct_indoor_rgb_complete": len({value for value in hashes if value}) >= 2,
                "same_build_revision": len(revisions) >= 2 and all(revisions) and
                    len(set(revisions)) == 1,
                "real_da3_sam_and_hunyuan_providers": real_models,
                "all_indoor_proxy24": proxy24,
                "any_indoor_proxy30": proxy30,
                "any_indoor_pybullet_push_fixed_still": pushed,
                "any_indoor_cuda_proxy_to_v2v": live_v2v,
                "vehicle_package_and_proxy": vehicle_package},
            "external_evidence_required": [
                "all eligible inputs enumerated in the cohort",
                "indoor images are genuinely distinct first-person rooms",
                "no manual editing of intermediate geometry or attributes",
                "same package transferred to Mac for CPU actions and GPU host for rendering",
                "human review of scene geometry, proxy and V2V motion and appearance",
                "development thresholds frozen before held-out evaluation"]}


def _named_path(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path or name == "vehicle":
        raise argparse.ArgumentTypeError("expected NAME=OUTPUT (name cannot be vehicle)")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indoor", action="append", type=_named_path, required=True,
                        metavar="NAME=OUTPUT")
    parser.add_argument("--vehicle", type=Path)
    parser.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args()
    indoor = dict(args.indoor)
    if len(indoor) != len(args.indoor):
        parser.error("indoor names must be distinct")
    print(json.dumps(inspect(indoor, args.vehicle, replay=not args.integrity_only),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
