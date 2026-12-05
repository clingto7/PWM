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
import time
from datetime import datetime, timezone
from pathlib import Path

from experiments.acceptance import da3
from experiments.indoor_static import da3_single_chain, da3_multiview_chain
from experiments.first_person import video_da3_chain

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
        if path.is_file() and path.name != "manifest.json":
            result[path.relative_to(root).as_posix()] = sha(path)
    return result


def run(route: str, rgb: Path, actions: Path, weights: Path, output: Path,
        device: str = "cuda", *, object_replay: Path | None = None,
        object_frames: Path | None = None, observation_provider=None) -> dict:
    if route not in ROUTES:
        raise ValueError(f"route must be one of {', '.join(ROUTES)}")
    rgb, actions, weights, output = (Path(p).expanduser().resolve()
                                     for p in (rgb, actions, weights, output))
    object_replay = Path(object_replay).expanduser().resolve() if object_replay else None
    object_frames = Path(object_frames).expanduser().resolve() if object_frames else None
    if (object_replay is None) != (object_frames is None):
        raise ValueError("multiview object replay and frames must be supplied together")
    if object_replay is not None and route != "multi":
        raise ValueError("multiview object evidence is supported only for the multi route")
    if not rgb.is_dir() or not actions.is_file() or not weights.is_dir():
        raise ValueError("RGB input, actions file, and weights directory must exist")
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
        tick = time.perf_counter()
        result = ROUTES[route].run(rgb, actions, weights, chain_dir, device,
                                   observation_provider=observation_provider)
        manifest["stages"]["da3_chain"] = {
            "status": result.get("status", "failed"),
            "elapsed_s": round(time.perf_counter() - tick, 6),
            "record": str(chain_dir / ("manifest.json" if route == "video" else "chain.json")),
            "record_sha256": None,
        }
        record_path = Path(manifest["stages"]["da3_chain"]["record"])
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

        current_stage = "acceptance"
        if route == "video":
            scene_run, replay_run, proxy_run = chain_dir / "da3_chain" / "scene", chain_dir / "da3_chain" / "replay", chain_dir / "da3_chain" / "proxy"
        else:
            scene_run, replay_run, proxy_run = chain_dir / "scene", chain_dir / "replay", chain_dir / "proxy"
        tick = time.perf_counter()
        acceptance = da3.evaluate(scene_run, replay_run, proxy_run,
            multiview_object_replay_run=object_replay,
            multiview_object_frames_run=object_frames)
        _write(output / "acceptance.json", acceptance)
        manifest["stages"]["acceptance"] = {
            "status": "complete" if acceptance.get("valid") else "failed",
            "elapsed_s": round(time.perf_counter() - tick, 6),
            "record": "acceptance.json", "record_sha256": sha(output / "acceptance.json"),
        }
        if not acceptance.get("valid"):
            raise RuntimeError("DA3 read-only acceptance adapter rejected produced artifacts")
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = {"stage": current_stage,
                                "type": type(exc).__name__, "reason": str(exc)}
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


def main() -> None:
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
    args = parser.parse_args()
    result = run(args.route, args.rgb, args.actions, args.weights, args.output, args.device,
                 object_replay=args.multiview_object_replay,
                 object_frames=args.multiview_object_frames)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] == "complete" else 2)


if __name__ == "__main__":
    main()
