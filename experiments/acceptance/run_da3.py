#!/usr/bin/env python3
"""Unattended local DA3 route runner and evidence manifest for issue #40.

Optional multiview object replay/frames are externally prepared development
evidence. This runner does not generate them; they must bind to the exact scene
produced by this run, which generally requires preparing them against that
scene separately. They do not form an unattended object-generation route.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from experiments.acceptance import da3
from experiments.indoor_static import da3_single_chain, da3_multiview_chain, da3_scene_builder
from experiments.first_person import video_da3_chain
from experiments.indoor_objects import multiview_proposals, da3_multiview_association, da3_multiview_object_proxy
from experiments.indoor_static import da3_multiview_object_replay, da3_multiview_object_proxy_renderer

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "pwm.da3-unattended-run.v1"
ROUTES = {"single": da3_single_chain, "multi": da3_multiview_chain,
          "video": video_da3_chain}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _inventory(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"output contains symlink: {path.relative_to(root)}")
        if path.is_file() and path != root / "manifest.json":
            result[path.relative_to(root).as_posix()] = sha(path)
    return result


def run(route: str, rgb: Path, actions: Path, weights: Path, output: Path,
        device: str = "cuda", *, object_replay: Path | None = None,
        object_frames: Path | None = None, sam2_weights: Path | None = None,
        observation_provider=None) -> dict:
    if route not in ROUTES:
        raise ValueError(f"route must be one of {', '.join(ROUTES)}")
    rgb, actions, weights, output = (Path(p).expanduser().resolve()
                                     for p in (rgb, actions, weights, output))
    object_replay = Path(object_replay).expanduser().resolve() if object_replay else None
    object_frames = Path(object_frames).expanduser().resolve() if object_frames else None
    sam2_weights = Path(sam2_weights).expanduser().resolve() if sam2_weights else None
    if (object_replay is None) != (object_frames is None):
        raise ValueError("multiview object replay and frames must be supplied together")
    if object_replay is not None and route != "multi":
        raise ValueError("multiview object evidence is supported only for the multi route")
    if route == "multi" and sam2_weights is None:
        raise ValueError("the multi route requires --sam2-weights to generate checked object stages")
    if object_replay is not None:
        raise ValueError("external multiview object artifacts are not accepted by the unattended runner")
    if sam2_weights is not None and route != "multi":
        raise ValueError("--sam2-weights is supported only for the multi route")
    if not rgb.is_dir() or not actions.is_file() or not weights.is_dir() or (sam2_weights is not None and not sam2_weights.is_dir()):
        raise ValueError("RGB input, actions file, and model weights directories must exist")
    if output.exists() and (output.is_symlink() or any(output.iterdir())):
        raise ValueError("output must be an empty directory")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest = {
        "schema": SCHEMA, "status": "running", "route": route,
        "revision": _revision(), "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(), "device": device,
        "inputs": {"rgb_directory": str(rgb), "actions": {"path": str(actions), "sha256": sha(actions)},
                   "weights_directory": str(weights)},
        "stages": {}, "outputs": {},
    }
    manifest_path = output / "manifest.json"
    _write(manifest_path, manifest)
    current_stage = "da3_chain"
    try:
        chain_dir = output / "chain"
        scene_builder_provider = None
        if route == "multi" and sam2_weights is not None:
            manifest["inputs"]["sam2_weights_directory"] = str(sam2_weights)
            proposals_dir, association_dir = output / "object_proposals", output / "object_association"
            def scene_builder_provider(observation_dir, scene_dir):
                nonlocal current_stage
                current_stage = "object_proposals"
                tick_stage = time.perf_counter()
                proposal_result = multiview_proposals.run(rgb, sam2_weights, proposals_dir, device)
                proposal_check = multiview_proposals.check(proposals_dir, rgb)
                manifest["stages"]["object_proposals"] = {"status": "complete", "elapsed_s": round(time.perf_counter()-tick_stage, 6),
                    "record": "object_proposals/manifest.json", "record_sha256": sha(proposals_dir / "manifest.json"), "checker": proposal_check}
                current_stage = "object_association"
                tick_stage = time.perf_counter()
                association_result = da3_multiview_association.run(proposals_dir, observation_dir, rgb, association_dir)
                association_check = da3_multiview_association.check(association_dir, proposals_dir, observation_dir, rgb)
                manifest["stages"]["object_association"] = {"status": "complete", "elapsed_s": round(time.perf_counter()-tick_stage, 6),
                    "record": "object_association/association.json", "record_sha256": sha(association_dir / "association.json"), "checker": association_check}
                if association_result.get("status") != "associated" or association_check.get("passed") is not True:
                    raise RuntimeError("SAM2 proposals did not produce a checked multiview object association")
                da3_scene_builder.run(observation_dir, scene_dir, association_run=association_dir,
                    proposal_run=proposals_dir, rgb_source=rgb)
        tick = time.perf_counter()
        if route == "multi":
            result = ROUTES[route].run(rgb, actions, weights, chain_dir, device,
                observation_provider=observation_provider, scene_builder_provider=scene_builder_provider)
        else:
            result = ROUTES[route].run(rgb, actions, weights, chain_dir, device,
                                       observation_provider=observation_provider)
        manifest["stages"]["da3_chain"] = {
            "status": result.get("status", "failed"),
            "elapsed_s": round(time.perf_counter() - tick, 6),
            "record": (chain_dir / ("lineage.json" if route == "video" else "chain.json")).relative_to(output).as_posix(),
            "record_sha256": None,
        }
        record_path = output / manifest["stages"]["da3_chain"]["record"]
        if record_path.is_file():
            manifest["stages"]["da3_chain"]["record_sha256"] = sha(record_path)
            try:
                chain_record = json.loads(record_path.read_text())
                manifest["model"] = chain_record.get("model")
                manifest["inputs"]["chain_evidence"] = chain_record.get("inputs", chain_record.get("source"))
                manifest["stages"]["da3_chain"]["output_paths"] = chain_record.get("outputs", {})
            except (OSError, ValueError):
                pass
        if result.get("status") != "complete":
            raise RuntimeError(f"{route} DA3 chain failed: {result.get('failure', result.get('status'))}")

        current_stage = "chain_check"
        tick = time.perf_counter()
        chain_check = ROUTES[route].check(chain_dir)
        manifest["stages"]["chain_check"] = {
            "status": "complete" if chain_check.get("passed") is True else "failed",
            "elapsed_s": round(time.perf_counter() - tick, 6),
            "passed": chain_check.get("passed") is True,
            "result": chain_check,
        }
        if chain_check.get("passed") is not True:
            raise RuntimeError(f"{route} DA3 route checker rejected output: {chain_check}")

        if route == "multi" and sam2_weights is not None:
            scene_run, observation_dir = chain_dir / "scene", chain_dir / "observation"
            proxy_json = output / "object_proxy.json"
            current_stage = "object_proxy"
            tick = time.perf_counter()
            da3_multiview_object_proxy.build(output / "object_association", output / "object_proposals", rgb,
                observation_dir, scene_run, proxy_json)
            proxy_check = da3_multiview_object_proxy.check(proxy_json, output / "object_association",
                output / "object_proposals", rgb, observation_dir, scene_run)
            manifest["stages"]["object_proxy"] = {"status": "complete" if proxy_check.get("checks", {}).get("recomputed") else "failed",
                "elapsed_s": round(time.perf_counter()-tick, 6), "record": "object_proxy.json",
                "record_sha256": sha(proxy_json), "checker": proxy_check}
            if proxy_check.get("checks", {}).get("recomputed") is not True:
                raise RuntimeError(f"multiview object proxy check failed: {proxy_check}")
            object_replay = output / "object_replay"
            current_stage = "object_replay"
            tick = time.perf_counter()
            da3_multiview_object_replay.run(scene_run / "scene.json", actions, observation_dir,
                                             proxy_json, object_replay)
            replay_check = da3_multiview_object_replay.check(object_replay)
            manifest["stages"]["object_replay"] = {"status": "complete" if replay_check.get("passed") else "failed",
                "elapsed_s": round(time.perf_counter()-tick, 6), "record": "object_replay/replay.json",
                "record_sha256": sha(object_replay / "replay.json"), "checker": replay_check}
            if replay_check.get("passed") is not True:
                raise RuntimeError(f"multiview object replay check failed: {replay_check}")
            object_frames = output / "object_frames"
            current_stage = "object_frames"
            tick = time.perf_counter()
            da3_multiview_object_proxy_renderer.run(scene_run / "scene.json", object_replay, object_frames)
            frame_check = da3_multiview_object_proxy_renderer.check(object_frames)
            manifest["stages"]["object_frames"] = {"status": "complete" if frame_check.get("passed") else "failed",
                "elapsed_s": round(time.perf_counter()-tick, 6), "record": "object_frames/render.json",
                "record_sha256": sha(object_frames / "render.json"), "checker": frame_check}
            if frame_check.get("passed") is not True:
                raise RuntimeError(f"multiview object frame check failed: {frame_check}")

        current_stage = "acceptance"
        if route == "video":
            scene_run, replay_run, proxy_run = chain_dir / "da3_chain" / "scene", chain_dir / "da3_chain" / "replay", chain_dir / "da3_chain" / "proxy"
        else:
            scene_run, replay_run, proxy_run = chain_dir / "scene", chain_dir / "replay", chain_dir / "proxy"
        acceptance_inputs = {"scene_run": scene_run.relative_to(output).as_posix(),
                            "replay_run": replay_run.relative_to(output).as_posix(),
                            "proxy_run": proxy_run.relative_to(output).as_posix()}
        if object_replay is not None:
            acceptance_inputs["multiview_object_replay_run"] = object_replay.resolve().relative_to(output).as_posix()
            acceptance_inputs["multiview_object_frames_run"] = object_frames.resolve().relative_to(output).as_posix()
        tick = time.perf_counter()
        acceptance = da3.evaluate(scene_run, replay_run, proxy_run,
            multiview_object_replay_run=object_replay,
            multiview_object_frames_run=object_frames)
        _write(output / "acceptance.json", acceptance)
        manifest["stages"]["acceptance"] = {
            "status": "complete" if acceptance.get("valid") else "failed",
            "elapsed_s": round(time.perf_counter() - tick, 6),
            "record": "acceptance.json", "record_sha256": sha(output / "acceptance.json"),
            "inputs": acceptance_inputs,
        }
        if not acceptance.get("valid"):
            raise RuntimeError("DA3 read-only acceptance adapter rejected produced artifacts")
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = {"stage": current_stage,
                                "type": type(exc).__name__, "reason": str(exc)}
        manifest["stages"].setdefault(current_stage, {"status": "failed", "reason": str(exc)})
        if "da3_chain" not in manifest["stages"]:
            manifest["stages"]["da3_chain"] = {"status": "failed"}
    finally:
        manifest["elapsed_s"] = round(time.perf_counter() - started, 6)
        try:
            manifest["outputs"] = _inventory(output)
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["failure"] = {"stage": "inventory", "type": type(exc).__name__, "reason": str(exc)}
            manifest["outputs"] = {}
        _write(manifest_path, manifest)
    return manifest


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _inside_output(root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        raise ValueError(f"manifest path must be relative to run output: {value}")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"manifest path escapes run output: {value}")
    return resolved


def check(output: Path) -> dict:
    """Read-only validation of runner manifest, artifacts, and acceptance."""
    output = Path(output).expanduser().resolve()
    checks = {"manifest": False, "output_inventory": False, "input_paths": False, "input_actions": False,
              "revision": False, "chain_record": False, "input_binding": False, "route_checker": False,
              "acceptance_record": False, "acceptance_recomputed": False}
    errors = []
    try:
        if output.is_symlink() or not output.is_dir():
            raise ValueError("run output must be a regular directory")
        manifest_path = output / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("runner manifest missing or symlinked")
        manifest = json.loads(manifest_path.read_text())
        checks["manifest"] = manifest.get("schema") == SCHEMA and manifest.get("status") == "complete"
        if not checks["manifest"]:
            errors.append("runner manifest schema or status is invalid")

        try:
            checks["output_inventory"] = manifest.get("outputs") == _inventory(output)
        except (OSError, ValueError) as exc:
            errors.append(f"output inventory: {exc}")
        if not checks["output_inventory"]:
            errors.append("output inventory differs from recorded hashes")

        route = manifest.get("route")
        actions = Path(manifest.get("inputs", {}).get("actions", {}).get("path", ""))
        rgb_directory = Path(manifest.get("inputs", {}).get("rgb_directory", ""))
        weights_directory = Path(manifest.get("inputs", {}).get("weights_directory", ""))
        checks["input_paths"] = (rgb_directory.is_dir() and weights_directory.is_dir())
        if route == "multi" and manifest.get("inputs", {}).get("sam2_weights_directory"):
            checks["input_paths"] = checks["input_paths"] and Path(manifest["inputs"]["sam2_weights_directory"]).is_dir()
        if not checks["input_paths"]:
            errors.append("RGB or weights input directory is missing")
        expected_actions_sha = manifest.get("inputs", {}).get("actions", {}).get("sha256")
        checks["input_actions"] = (actions.is_file() and isinstance(expected_actions_sha, str)
                                    and sha(actions) == expected_actions_sha)
        if not checks["input_actions"]:
            errors.append("semantic actions are missing or their hash changed")

        route_module = ROUTES.get(route)
        revision = manifest.get("revision")
        checks["revision"] = isinstance(revision, str) and bool(revision) and revision != "unknown"
        if not checks["revision"]:
            errors.append("run revision is missing")

        if route_module is None:
            errors.append("unsupported route in runner manifest")
        else:
            chain_stage = manifest.get("stages", {}).get("da3_chain", {})
            chain_record = _inside_output(output, chain_stage.get("record", ""))
            expected_record_hash = chain_stage.get("record_sha256")
            checks["chain_record"] = (chain_stage.get("status") == "complete"
                and chain_record.is_file() and isinstance(expected_record_hash, str)
                and sha(chain_record) == expected_record_hash)
            if not checks["chain_record"]:
                errors.append("DA3 route record is missing or its hash changed")
            if checks["chain_record"]:
                record_doc = json.loads(chain_record.read_text())
                chain_revision = record_doc.get("revision")
                if chain_revision is not None and chain_revision != revision:
                    checks["revision"] = False
                    errors.append("runner and DA3 chain revisions differ")
                action_evidence = manifest["inputs"]["actions"]
                if route == "video":
                    semantic = record_doc.get("semantic_actions", {})
                    source = record_doc.get("source", {})
                    checks["input_binding"] = (
                        semantic.get("file") == action_evidence.get("path")
                        and semantic.get("sha256") == action_evidence.get("sha256")
                        and source.get("observation_directory") == manifest["inputs"].get("rgb_directory"))
                else:
                    chain_inputs = record_doc.get("inputs", {})
                    checks["input_binding"] = (
                        chain_inputs.get("actions_path") == action_evidence.get("path")
                        and chain_inputs.get("actions_sha256") == action_evidence.get("sha256")
                        and chain_inputs.get("rgb_directory") == manifest["inputs"].get("rgb_directory")
                        and chain_inputs.get("weights_path") == manifest["inputs"].get("weights_directory"))
                if not checks["input_binding"]:
                    errors.append("runner inputs do not match DA3 route input lineage")
                chain_dir = _inside_output(output, "chain")
                try:
                    route_result = route_module.check(chain_dir)
                    checks["route_checker"] = (route_result.get("passed") is True
                        and manifest.get("stages", {}).get("chain_check", {}).get("passed") is True
                        and route_result == manifest["stages"]["chain_check"].get("result"))
                except Exception as exc:
                    errors.append(f"route checker raised {type(exc).__name__}: {exc}")
                if not checks["route_checker"]:
                    errors.append("DA3 route checker no longer passes or its result changed")

                acceptance_stage = manifest.get("stages", {}).get("acceptance", {})
                acceptance_path = _inside_output(output, acceptance_stage.get("record", ""))
                inputs = acceptance_stage.get("inputs", {})
                checks["acceptance_record"] = (acceptance_stage.get("status") == "complete"
                    and acceptance_path.is_file()
                    and acceptance_stage.get("record_sha256") == sha(acceptance_path))
                if not checks["acceptance_record"]:
                    errors.append("acceptance record is missing or its hash changed")
                if checks["acceptance_record"] and checks["route_checker"]:
                    try:
                        scene = _inside_output(output, inputs["scene_run"])
                        replay = _inside_output(output, inputs["replay_run"])
                        proxy = _inside_output(output, inputs["proxy_run"])
                        object_replay_value = inputs.get("multiview_object_replay_run")
                        object_frames_value = inputs.get("multiview_object_frames_run")
                        if object_replay_value is not None:
                            if object_replay_value != "object_replay" or object_frames_value != "object_frames":
                                raise ValueError("acceptance object paths do not match generated object stages")
                            object_replay_value = _inside_output(output, object_replay_value)
                            object_frames_value = _inside_output(output, object_frames_value)
                        elif object_frames_value is not None:
                            raise ValueError("object frames path requires an object replay path")
                        recomputed = da3.evaluate(
                            scene, replay, proxy,
                            multiview_object_replay_run=object_replay_value,
                            multiview_object_frames_run=object_frames_value)
                        recorded = json.loads(acceptance_path.read_text())
                        checks["acceptance_recomputed"] = recomputed == recorded and recomputed.get("valid") is True
                    except Exception as exc:
                        errors.append(f"acceptance reevaluation raised {type(exc).__name__}: {exc}")
                if not checks["acceptance_recomputed"]:
                    errors.append("recomputed DA3 acceptance differs from recorded result")
                if route == "multi" and manifest.get("inputs", {}).get("sam2_weights_directory"):
                    object_stages = manifest.get("stages", {})
                    for stage, record_name in (("object_proposals", "object_proposals/manifest.json"),
                            ("object_association", "object_association/association.json"),
                            ("object_proxy", "object_proxy.json"), ("object_replay", "object_replay/replay.json"),
                            ("object_frames", "object_frames/render.json")):
                        stage_record = object_stages.get(stage, {})
                        artifact = _inside_output(output, record_name)
                        if stage_record.get("status") != "complete" or not artifact.is_file() or sha(artifact) != stage_record.get("record_sha256"):
                            errors.append(f"{stage} stage record is absent or hash-invalid")
                    try:
                        proposals = multiview_proposals.check(output / "object_proposals", rgb_directory)
                        association = da3_multiview_association.check(output / "object_association", output / "object_proposals", chain_dir / "observation", rgb_directory)
                        proxy = da3_multiview_object_proxy.check(output / "object_proxy.json", output / "object_association", output / "object_proposals", rgb_directory, chain_dir / "observation", chain_dir / "scene")
                        object_replay_check = da3_multiview_object_replay.check(output / "object_replay")
                        object_frames_check = da3_multiview_object_proxy_renderer.check(output / "object_frames")
                        checks["object_route"] = (proposals.get("passed") is True and association.get("passed") is True
                            and proxy.get("checks", {}).get("recomputed") is True
                            and object_replay_check.get("passed") is True and object_frames_check.get("passed") is True)
                    except Exception as exc:
                        errors.append(f"object-route checker raised {type(exc).__name__}: {exc}")
                        checks["object_route"] = False
                    if not checks["object_route"]:
                        errors.append("multiview object stage lineage or checker failed")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return {"schema": "pwm.da3-unattended-check.v1", "passed": all(checks.values()),
            "checks": checks, "errors": errors}


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        parser = argparse.ArgumentParser(description="Read-only check of an unattended DA3 run")
        parser.add_argument("check")
        parser.add_argument("output", type=Path)
        args = parser.parse_args()
        result = check(args.output)
        print(json.dumps(result, sort_keys=True))
        raise SystemExit(0 if result["passed"] else 2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("actions", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--multiview-object-replay", type=Path,
                        help="external development replay bound to this run's multiview scene (not generated here)")
    parser.add_argument("--multiview-object-frames", type=Path,
                        help="external development frames bound to the supplied replay and this run's scene")
    parser.add_argument("--sam2-weights", type=Path,
                        help="SAM2.1 Hiera Large weights required to automatically generate multi-route object stages")
    args = parser.parse_args()
    result = run(args.route, args.rgb, args.actions, args.weights, args.output, args.device,
                 object_replay=args.multiview_object_replay,
                 object_frames=args.multiview_object_frames,
                 sam2_weights=args.sam2_weights)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] == "complete" else 2)


if __name__ == "__main__":
    main()
