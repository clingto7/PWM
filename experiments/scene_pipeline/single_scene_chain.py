"""One RGB entrypoint for checked indoor observation through portable scene package.

This is the construction half of Spec #42. Physics, proxy, and V2V consume the
package through later shared stages; a completed build is not end-to-end acceptance.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.indoor_objects import object_physics
from experiments.indoor_static import da3_observation, da3_single_completion

from . import object_mesh_stage, scene_package_builder, structural_surfaces
from .contracts import sha256

SCHEMA = "pwm.single-scene-build-chain.v1"
STAGES = ("observation", "proposals", "completion", "structure", "objects", "scene_package")
RECORDS = {"observation": "run.json", "proposals": "masks.npz",
           "completion": "run.json", "structure": "surfaces.json",
           "objects": "stage.json",
           "scene_package": "package/manifest.json"}


def _revision() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
        text=True, stderr=subprocess.DEVNULL).strip()


def _write(root: Path, document: dict) -> None:
    (root / "chain.json").write_text(json.dumps(document, indent=2, sort_keys=True,
                                                 allow_nan=False) + "\n")


def _inventory(root: Path) -> dict[str, str]:
    if root.is_symlink():
        raise ValueError("chain directory cannot be a symlink")
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("chain contains a symlink")
        if path.is_file() and path != root / "chain.json":
            files[path.relative_to(root).as_posix()] = sha256(path)
    return files


def _single_frame(rgb_dir: Path) -> tuple[Path, str]:
    _, frames, manifest_hash = da3_observation._read_inputs(rgb_dir)
    if len(frames) != 1:
        raise ValueError("single-scene build requires exactly one RGB frame")
    return frames[0][1], manifest_hash


def _check_proposals(path: Path, image_path: Path) -> None:
    from PIL import Image

    with Image.open(image_path) as image:
        shape = image.size[1], image.size[0]
    with np.load(path, allow_pickle=False) as archive:
        if not {"masks", "scores"} <= set(archive.files):
            raise ValueError("SAM proposal archive needs masks and scores")
        masks, scores = archive["masks"], archive["scores"]
        if (masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[1:] != shape or
                scores.shape != (len(masks),) or not np.isfinite(scores).all() or
                np.any((scores < 0) | (scores > 1))):
            raise ValueError("SAM proposals differ from RGB or contain invalid scores")


def _stage_check(name: str, output: Path, rgb_dir: Path) -> None:
    obs, proposals, completion, structure, objects, package = (output / stage for stage in STAGES)
    if name == "observation":
        da3_observation.check(obs)
    elif name == "proposals":
        frame, _ = _single_frame(rgb_dir)
        _check_proposals(proposals / "masks.npz", frame)
    elif name == "completion":
        da3_single_completion.check(completion)
    elif name == "structure":
        structural_surfaces.check_run(structure, obs, completion)
    elif name == "objects":
        object_mesh_stage.check(objects)
    elif name == "scene_package":
        scene_package_builder.check(package, obs, completion, structure, objects)
    else:
        raise ValueError(f"unknown chain stage: {name}")


def run(rgb_dir: Path, da3_weights: Path, sam_weights: Path, hunyuan_weights: Path,
        output: Path,
        device: str, *, profile_path: Path | None = None,
        observation_provider=None, proposal_provider=None) -> dict:
    rgb_dir, da3_weights, sam_weights, hunyuan_weights, output = (Path(value).resolve() for value in
        (rgb_dir, da3_weights, sam_weights, hunyuan_weights, output))
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if output.exists() and any(output.iterdir()):
        raise ValueError("chain output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    chain = {"schema": SCHEMA, "status": "running", "current_stage": "input",
             "revision": _revision(), "python": platform.python_version(),
             "device": device,
             "observation_implementation": ("da3_nested_local" if observation_provider is None
                                            else "injected_provider"),
             "inputs": {"rgb_dir": str(rgb_dir), "da3_weights": str(da3_weights),
                        "sam_weights": str(sam_weights),
                        "hunyuan_weights": str(hunyuan_weights),
                        "fit_profile": str(Path(profile_path).resolve()) if profile_path else None},
             "proposal_implementation": ("sam2_1_large_uniform_grid" if proposal_provider is None
                                         else "injected_provider"),
             "stages": {}, "timing_s": {}, "failure": None}
    _write(output, chain)
    current = "input"
    try:
        frame, manifest_hash = _single_frame(rgb_dir)
        sam_checkpoint = sam_weights / "model.safetensors"
        if not sam_checkpoint.is_file() or sam_checkpoint.is_symlink():
            raise ValueError("SAM 2.1 local weight file required")
        chain["inputs"].update({"rgb_manifest_sha256": manifest_hash,
                                "rgb_sha256": sha256(frame),
                                "sam_weight_sha256": sha256(sam_checkpoint)})
        destinations = {stage: output / stage for stage in STAGES}
        calls = {
            "observation": lambda: da3_observation.run(
                rgb_dir, destinations["observation"], da3_weights, device, observation_provider),
            "proposals": lambda: (proposal_provider or object_physics.sam2_proposals)(
                frame, sam_weights, destinations["proposals"] / "masks.npz", device),
            "completion": lambda: da3_single_completion.run(
                destinations["observation"], destinations["proposals"] / "masks.npz",
                destinations["completion"], sam_weights),
            "structure": lambda: structural_surfaces.run_checked_completion(
                destinations["observation"], destinations["completion"],
                destinations["structure"]),
            "objects": lambda: object_mesh_stage.run(
                destinations["observation"], destinations["completion"],
                destinations["proposals"] / "masks.npz", hunyuan_weights,
                destinations["objects"], profile_path=profile_path),
            "scene_package": lambda: scene_package_builder.run(
                destinations["observation"], destinations["completion"],
                destinations["structure"], destinations["scene_package"],
                object_mesh_dir=destinations["objects"]),
        }
        for name in STAGES:
            current = name
            chain["current_stage"] = name
            _write(output, chain)
            tick = time.perf_counter()
            calls[name]()
            run_s = time.perf_counter() - tick
            _stage_check(name, output, rgb_dir)
            check_s = time.perf_counter() - tick - run_s
            record = destinations[name] / RECORDS[name]
            elapsed = time.perf_counter() - tick
            chain["stages"][name] = {"status": "complete", "record": RECORDS[name],
                                      "sha256": sha256(record),
                                      "timing_s": {"run": run_s, "check": check_s,
                                                   "total": elapsed}}
            if name == "objects":
                result = json.loads(record.read_text())
                chain["object_outcomes"] = {
                    "total": len(result["objects"]),
                    "fit_and_hull_verified": sum(item["status"] == "fit_and_hull_verified"
                                                 for item in result["objects"]),
                    "failed": result["failed_object_count"],
                }
            chain["timing_s"][name] = elapsed
        chain["status"] = "complete"
        chain["current_stage"] = "complete"
    except Exception as exc:
        chain["status"] = "failed"
        chain["current_stage"] = current
        chain["stages"][current] = {"status": "failed"}
        chain["failure"] = {"type": type(exc).__name__, "reason": str(exc)}
    finally:
        chain["timing_s"]["total"] = time.perf_counter() - started
        try:
            chain["inventory"] = _inventory(output)
        except Exception as exc:
            chain["status"] = "failed"
            chain["current_stage"] = "inventory"
            chain["failure"] = {"type": type(exc).__name__, "reason": str(exc)}
            chain["inventory"] = {}
        _write(output, chain)
    return chain


def check(output: Path) -> dict:
    """Read-only audit of every completed stage, linkage, inventory and failure."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("chain directory cannot be a symlink")
    output = output.resolve()
    chain = json.loads((output / "chain.json").read_text())
    if chain.get("schema") != SCHEMA or chain.get("status") not in ("complete", "failed"):
        raise ValueError("invalid chain status or schema")
    if _inventory(output) != chain.get("inventory"):
        raise ValueError("chain inventory differs")
    rgb_dir = Path(chain["inputs"]["rgb_dir"])
    sam_checkpoint = Path(chain["inputs"]["sam_weights"]) / "model.safetensors"
    if "sam_weight_sha256" in chain["inputs"] and sha256(sam_checkpoint) != chain["inputs"]["sam_weight_sha256"]:
        raise ValueError("SAM weight file changed")
    if chain.get("proposal_implementation") not in ("sam2_1_large_uniform_grid", "injected_provider"):
        raise ValueError("unknown proposal implementation")
    if chain.get("observation_implementation") not in ("da3_nested_local", "injected_provider"):
        raise ValueError("unknown observation implementation")
    if not isinstance(chain.get("stages"), dict) or set(chain["stages"]) - set(STAGES) - {"input"}:
        raise ValueError("chain contains unknown stages")
    completed = []
    for name in STAGES:
        record = chain["stages"].get(name)
        if record is None or record.get("status") != "complete":
            break
        path = output / name / RECORDS[name]
        if record.get("record") != RECORDS[name] or sha256(path) != record.get("sha256"):
            raise ValueError(f"{name} record changed")
        timing = record.get("timing_s")
        if (not isinstance(timing, dict) or set(timing) != {"run", "check", "total"} or
                any(not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0
                    for value in timing.values()) or
                timing["total"] < timing["run"] or timing["total"] < timing["check"]):
            raise ValueError(f"{name} timing invalid")
        _stage_check(name, output, rgb_dir)
        completed.append(name)
    if set(completed) != {name for name, record in chain["stages"].items()
                          if record.get("status") == "complete"}:
        raise ValueError("chain stages are not a completed prefix")
    if chain["status"] == "complete":
        if completed != list(STAGES) or chain["current_stage"] != "complete" or chain["failure"] is not None:
            raise ValueError("completed chain has missing stages or failure")
        frame, manifest_hash = _single_frame(rgb_dir)
        if (manifest_hash != chain["inputs"].get("rgb_manifest_sha256") or
                sha256(frame) != chain["inputs"].get("rgb_sha256")):
            raise ValueError("chain RGB input changed")
        scene = scene_package_builder.check(output / "scene_package",
                                            output / "observation", output / "completion",
                                            output / "structure", output / "objects")
        if scene["observation_sha256"] != chain["inputs"]["rgb_sha256"]:
            raise ValueError("scene package refers to another RGB image")
        object_stage = json.loads((output / "objects/stage.json").read_text())
        expected_outcomes = {
            "total": len(object_stage["objects"]),
            "fit_and_hull_verified": sum(item["status"] == "fit_and_hull_verified"
                                         for item in object_stage["objects"]),
            "failed": object_stage["failed_object_count"],
        }
        if chain.get("object_outcomes") != expected_outcomes:
            raise ValueError("object failure or verification count differs")
    else:
        failed = chain["current_stage"]
        failure = chain.get("failure")
        if (failed not in ("input", *STAGES, "inventory") or
                not isinstance(failure, dict) or not failure.get("reason") or
                (failed in STAGES and chain["stages"].get(failed) != {"status": "failed"})):
            raise ValueError("failed chain lacks a valid failure stage")
        if failed == "structure" and (output / "structure/failure.json").exists():
            result = structural_surfaces.check_run(output / "structure",
                                                   output / "observation", output / "completion")
            if result["status"] != "failed":
                raise ValueError("structural failure stage differs")
        if failed == "scene_package" and (output / "scene_package/failure.json").exists():
            result = scene_package_builder.check(output / "scene_package",
                                                 output / "observation", output / "completion",
                                                 output / "structure")
            if result["status"] != "failed":
                raise ValueError("scene package failure stage differs")
    return {"schema": SCHEMA, "status": chain["status"],
            "completed_stages": completed, "passed": True,
            "failure": chain["failure"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("run")
    for name in ("rgb_dir", "da3_weights", "sam_weights", "hunyuan_weights", "output"):
        builder.add_argument(name, type=Path)
    builder.add_argument("--device", choices=("cpu", "cuda"), required=True)
    builder.add_argument("--fit-profile", type=Path)
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    args = parser.parse_args()
    result = (run(args.rgb_dir, args.da3_weights, args.sam_weights, args.hunyuan_weights,
                  args.output, args.device, profile_path=args.fit_profile)
              if args.command == "run" else check(args.output))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["status"] == "failed":
        parser.exit(2, "single-scene build failed; see chain.json\n")


if __name__ == "__main__":
    main()
