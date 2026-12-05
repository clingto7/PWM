"""Opt-in single-image DA3 -> grid replay -> RGB proxy chain.

This composes existing checked stages.  It does not claim V2V acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

try:
    from . import da3_first_person, da3_observation, da3_proxy_renderer, da3_scene_builder
except ImportError:  # direct script execution
    import da3_first_person
    import da3_observation
    import da3_proxy_renderer
    import da3_scene_builder

SCHEMA = "pwm.da3-single-image-chain.v1"
STAGES = ("observation", "scene", "replay", "proxy")
MULTI_SCHEMA = "pwm.da3-sparse-multiview-chain.v1"
MULTI_CHECK_SCHEMA = "pwm.da3-sparse-multiview-chain-check.v1"
MIN_MULTI_FRAMES = 2
MAX_MULTI_FRAMES = 12


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _inventory(root: Path) -> dict:
    files = {}
    directories = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"chain output must not contain symlinks: {path.relative_to(root)}")
        if path.is_file() and path != root / "chain.json":
            files[path.relative_to(root).as_posix()] = sha(path)
        elif path.is_dir():
            directories.append(path.relative_to(root).as_posix())
    return {"files": files, "directories": directories}


def run(rgb_dir: Path, actions_path: Path, weights: Path, output: Path,
        device: str, *, observation_provider=None, multi_image=False,
        scene_builder_provider=None) -> dict:
    """Run the shared DA3 stages for one image or sparse multi-image input."""
    rgb_dir, actions_path, weights = map(lambda p: Path(p).resolve(),
                                         (rgb_dir, actions_path, weights))
    output = Path(output).resolve()
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("output directory must be empty")
    started = time.perf_counter()
    schema = MULTI_SCHEMA if multi_image else SCHEMA
    chain = {"schema": schema, "status": "running", "stage": "input",
             "revision": _revision(), "python": platform.python_version(),
             "device": device, "inputs": {"rgb_directory": str(rgb_dir),
                "actions_path": str(actions_path), "actions_sha256": None,
                "weights_path": str(weights)},
             "stages": {}, "timing_s": {},
             "limitations": ["neutral geometry proxy; appearance is not reconstructed",
                             "no video-to-video model was run or accepted"]}
    if multi_image:
        chain["mode"] = "sparse-multiview"
    _json(output / "chain.json", chain)
    current_stage = "input"
    try:
        if not actions_path.is_file() or actions_path.is_symlink():
            raise ValueError("semantic action JSON must be a regular non-symlink file")
        actions_doc = json.loads(actions_path.read_text())
        if not isinstance(actions_doc, dict) or not isinstance(actions_doc.get("actions"), list):
            raise ValueError("semantic action JSON must contain an actions list")
        chain["inputs"]["actions_sha256"] = sha(actions_path)
        input_manifest, input_frames, input_manifest_sha = da3_observation._read_inputs(rgb_dir)
        if multi_image and not MIN_MULTI_FRAMES <= len(input_frames) <= MAX_MULTI_FRAMES:
            raise ValueError(f"sparse multi-image DA3 chain requires {MIN_MULTI_FRAMES}..{MAX_MULTI_FRAMES} RGB frames")
        if not multi_image and len(input_frames) != 1:
            raise ValueError("single-image DA3 chain requires exactly one RGB frame")
        if multi_image and input_manifest.get("mode") != "sparse-multiview":
            raise ValueError("multi-image RGB manifest must declare mode=sparse-multiview")
        if multi_image:
            chain["inputs"]["frame_count"] = len(input_frames)
            chain["inputs"]["frames"] = [{"order": i, "file": name, "sha256": digest}
                                           for i, (name, _, digest) in enumerate(input_frames)]
            chain["inputs"]["rgb_manifest_sha256"] = input_manifest_sha
            chain["inputs"]["observation_mode"] = "sparse-multiview"
            chain["inputs"]["manifest_mode"] = input_manifest.get("mode")

        destinations = {"observation": output / "observation",
                        "scene": output / "scene", "replay": output / "replay",
                        "proxy": output / "proxy"}
        calls = {
            "observation": lambda: da3_observation.run(
                rgb_dir, destinations["observation"], weights, device, observation_provider),
            "scene": lambda: (scene_builder_provider(destinations["observation"], destinations["scene"])
                              if scene_builder_provider is not None else
                              da3_scene_builder.run(destinations["observation"], destinations["scene"])),
            "replay": lambda: da3_first_person.run(
                destinations["scene"] / "scene.json", actions_path, destinations["replay"]),
            "proxy": lambda: da3_proxy_renderer.run(
                destinations["scene"], destinations["replay"], destinations["proxy"]),
        }
        checks = {
            "observation": lambda: da3_observation.check(destinations["observation"]),
            "scene": lambda: da3_scene_builder.check(destinations["scene"]),
            "replay": lambda: da3_first_person.check(destinations["replay"]),
            "proxy": lambda: da3_proxy_renderer.check(destinations["proxy"]),
        }
        for name in STAGES:
            current_stage = name
            chain["stage"] = name
            _json(output / "chain.json", chain)
            tick = time.perf_counter()
            calls[name]()
            report = checks[name]()
            passed = report.get("passed") if name in ("replay", "proxy") else True
            if passed is not True:
                raise ValueError(f"{name} read-only checker did not pass: {report}")
            run_file = {"observation": "run.json", "scene": "run.json",
                        "replay": "replay.json", "proxy": "render.json"}[name]
            run_path = destinations[name] / run_file
            stage_record = {"status": "complete", "directory": name,
                            "record_file": run_file, "record_sha256": sha(run_path),
                            "checker": report, "timing_s": time.perf_counter() - tick}
            chain["stages"][name] = stage_record
            chain["timing_s"][name] = stage_record["timing_s"]
            if name == "observation":
                observation = json.loads(run_path.read_text())
                chain["inputs"]["rgb_manifest_sha256"] = observation["input"]["manifest_sha256"]
                if multi_image:
                    chain["inputs"]["frames"] = [{"order": i, **frame}
                                                   for i, frame in enumerate(observation["input"]["frames"])]
                chain["model"] = observation["model"]
            elif name == "scene":
                scene_run = json.loads(run_path.read_text())
                chain["stages"][name]["input_observation_run_sha256"] = scene_run["observation_run_sha256"]
            elif name == "replay":
                replay = json.loads(run_path.read_text())
                chain["stages"][name]["input_scene_sha256"] = replay["scene_sha256"]
                chain["stages"][name]["input_actions_sha256"] = replay["actions_sha256"]
            elif name == "proxy":
                proxy = json.loads(run_path.read_text())
                chain["stages"][name]["input_scene_sha256"] = proxy["scene_sha256"]
                chain["stages"][name]["input_replay_sha256"] = proxy["replay_sha256"]
        chain["status"], chain["stage"] = "complete", "complete"
    except Exception as exc:
        chain["status"], chain["stage"] = "failed", current_stage
        chain["failure"] = {"stage": current_stage, "type": type(exc).__name__,
                            "reason": str(exc)}
        stage_record = chain["stages"].get(current_stage)
        if stage_record is None:
            chain["stages"][current_stage] = {"status": "failed"}
    finally:
        chain["timing_s"]["total"] = time.perf_counter() - started
        try:
            chain["outputs"] = _inventory(output)
        except Exception as exc:
            chain["status"], chain["stage"] = "failed", "inventory"
            chain["failure"] = {"stage": "inventory", "type": type(exc).__name__,
                                "reason": str(exc)}
            chain["outputs"] = {}
        _json(output / "chain.json", chain)
    if chain["status"] == "complete":
        report = check(output)
        if not report["passed"]:
            failed_checks = [name for name, passed in report["checks"].items() if not passed]
            chain["status"], chain["stage"] = "failed", "chain_check"
            chain["failure"] = {"stage": "chain_check", "type": "ValueError",
                                "reason": "final chain check failed: " + ", ".join(failed_checks)}
            _json(output / "chain.json", chain)
    return chain


def check(output: Path) -> dict:
    """Read-only verification of chain manifest, stage checks and inventory."""
    output = Path(output).resolve()
    try:
        chain_path = output / "chain.json"
        if output.is_symlink() or chain_path.is_symlink() or not chain_path.is_file():
            raise ValueError("chain output and chain.json must be regular files/directories")
        chain = json.loads(chain_path.read_text())
        files = _inventory(output)
        multi = chain.get("schema") == MULTI_SCHEMA
        expected_schema = MULTI_SCHEMA if multi else SCHEMA
        checks = {"schema": chain.get("schema") == expected_schema and
                            (chain.get("mode") == "sparse-multiview" if multi else "mode" not in chain),
                  "output_inventory": chain.get("outputs") == files,
                  "status_consistent": chain.get("status") in ("complete", "failed") and
                    ((chain.get("status") == "complete" and chain.get("stage") == "complete"
                      and "failure" not in chain) or
                     (chain.get("status") == "failed" and chain.get("stage") != "complete"
                      and isinstance(chain.get("failure"), dict))),
                  "stage_names": set(chain.get("stages", {})) <= set(STAGES) | {"input"}}
        for name in STAGES:
            record = chain.get("stages", {}).get(name)
            if not isinstance(record, dict):
                failed_stage = chain.get("stage")
                failed_index = STAGES.index(failed_stage) if failed_stage in STAGES else -1
                checks[f"{name}_stage"] = (chain.get("status") == "failed" and
                                             (failed_stage == "input" or STAGES.index(name) > failed_index))
                continue
            if record.get("status") != "complete":
                checks[f"{name}_stage"] = (chain.get("status") == "failed" and chain.get("stage") == name)
                continue
            stage_dir = output / name
            record_names = {"observation": "run.json", "scene": "run.json",
                            "replay": "replay.json", "proxy": "render.json"}
            checks[f"{name}_metadata"] = (
                record.get("directory") == name and
                record.get("record_file") == record_names[name] and
                isinstance(record.get("timing_s"), (int, float)) and
                record.get("timing_s", -1) >= 0 and
                isinstance(record.get("checker"), dict))
            record_path = stage_dir / record_names[name]
            checks[f"{name}_record_hash"] = (record_path.is_file() and not record_path.is_symlink()
                                               and sha(record_path) == record.get("record_sha256"))
            try:
                report = {"observation": da3_observation.check,
                          "scene": da3_scene_builder.check,
                          "replay": da3_first_person.check,
                          "proxy": da3_proxy_renderer.check}[name](stage_dir)
                checks[f"{name}_checker"] = (
                    (report.get("passed") is True if name in ("replay", "proxy") else True)
                    and report == record.get("checker"))
            except Exception:
                checks[f"{name}_checker"] = False
        if chain.get("status") == "complete":
            checks["all_stages_complete"] = all(chain.get("stages", {}).get(n, {}).get("status") == "complete" for n in STAGES)
            if all(checks.get(f"{n}_checker") for n in STAGES):
                obs = json.loads((output / "observation/run.json").read_text())
                scene = json.loads((output / "scene/run.json").read_text())
                replay = json.loads((output / "replay/replay.json").read_text())
                proxy = json.loads((output / "proxy/render.json").read_text())
                checks["chain_linkage"] = (
                    obs["input"]["manifest_sha256"] == chain["inputs"].get("rgb_manifest_sha256")
                    and (not multi or (chain["inputs"].get("frame_count") == len(obs["input"]["frames"])
                        and chain["inputs"].get("frames") == [{"order": i, **frame}
                            for i, frame in enumerate(obs["input"]["frames"])]
                        and 2 <= len(obs["input"]["frames"]) <= MAX_MULTI_FRAMES
                        and chain["inputs"].get("observation_mode") == "sparse-multiview"
                        and chain["inputs"].get("manifest_mode") == "sparse-multiview"
                        and json.loads((output / "observation/inputs/manifest.json").read_text()).get("mode") == "sparse-multiview"))
                    and (multi or len(obs["input"]["frames"]) == 1)
                    and Path(obs["input"]["source_dir"]).resolve() == Path(chain["inputs"]["rgb_directory"]).resolve()
                    and scene["observation_run_sha256"] == sha(output / "observation/run.json")
                    and Path(scene["observation_dir"]).resolve() == (output / "observation").resolve()
                    and replay["scene_sha256"] == sha(output / "scene/scene.json")
                    and replay["actions_sha256"] == chain["inputs"].get("actions_sha256")
                    and Path(replay["scene_path"]).resolve() == (output / "scene/scene.json").resolve()
                    and Path(replay["actions_path"]).resolve() == Path(chain["inputs"]["actions_path"]).resolve()
                    and proxy["scene_sha256"] == replay["scene_sha256"]
                    and proxy["replay_sha256"] == sha(output / "replay/replay.json")
                    and Path(proxy["scene_run_dir"]).resolve() == (output / "scene").resolve()
                    and Path(proxy["replay_run_dir"]).resolve() == (output / "replay").resolve()
                    and chain["model"] == obs["model"]
                    and Path(chain["model"]["weights_path"]).resolve() == Path(chain["inputs"]["weights_path"]).resolve()
                    and chain["stages"]["scene"].get("input_observation_run_sha256") == sha(output / "observation/run.json")
                    and chain["stages"]["replay"].get("input_scene_sha256") == replay["scene_sha256"]
                    and chain["stages"]["replay"].get("input_actions_sha256") == replay["actions_sha256"]
                    and chain["stages"]["proxy"].get("input_scene_sha256") == proxy["scene_sha256"]
                    and chain["stages"]["proxy"].get("input_replay_sha256") == proxy["replay_sha256"])
            else:
                checks["chain_linkage"] = False
        elif chain.get("status") == "failed":
            failure = chain.get("failure")
            checks["failure_record"] = (isinstance(failure, dict) and
                failure.get("stage") == chain.get("stage") and
                isinstance(failure.get("reason"), str) and bool(failure["reason"]))
            checks["no_false_completion"] = all(
                record.get("status") != "complete"
                for name, record in chain.get("stages", {}).items()
                if name == chain.get("stage"))
        passed = all(value is True for value in checks.values())
        return {"schema": MULTI_CHECK_SCHEMA if multi else "pwm.da3-single-image-chain-check.v1", "passed": passed,
                "status": chain.get("status"), "checks": checks,
                "failure": chain.get("failure")}
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return {"schema": "pwm.da3-single-image-chain-check.v1", "passed": False,
                "checks": {"chain_manifest": False}, "failure": {"reason": str(exc)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("rgb_observation_dir", type=Path)
    run_parser.add_argument("actions_json", type=Path)
    run_parser.add_argument("weights_dir", type=Path)
    run_parser.add_argument("output_dir", type=Path)
    run_parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    check_parser = sub.add_parser("check")
    check_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        result = run(args.rgb_observation_dir, args.actions_json, args.weights_dir,
                     args.output_dir, args.device)
        print(json.dumps(result, sort_keys=True))
        if result["status"] != "complete":
            parser.exit(2, "DA3 chain failed; see chain.json\n")
    else:
        result = check(args.output_dir)
        print(json.dumps(result, sort_keys=True))
        if not result["passed"]:
            parser.exit(2, "DA3 chain check failed\n")


if __name__ == "__main__":
    main()
