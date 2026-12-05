"""Adapt the verified #31 Doom multi RGB package into the DA3 multiview chain."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MULTIVIEW = REPO / "experiments" / "indoor_static" / "da3_multiview_chain.py"
ADAPTER_SCHEMA = "pwm.doom-multi-da3-chain.v1"
CHECK_SCHEMA = "pwm.doom-multi-da3-chain-check.v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_chain():
    if str(MULTIVIEW.parent) not in sys.path:
        sys.path.insert(0, str(MULTIVIEW.parent))
    spec = importlib.util.spec_from_file_location("pwm_doom_multi_da3_multiview", MULTIVIEW)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_source(source: Path) -> tuple[dict, list[dict], dict[str, bytes]]:
    source = Path(source).absolute()
    if source.is_symlink() or not source.is_dir():
        raise ValueError("source multi observation must be a regular directory")
    if any(path.is_symlink() for path in source.iterdir()):
        raise ValueError("source multi package cannot contain symlinks")
    manifest_path = source / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("source multi manifest is missing")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != "pwm.rgb-observation.v1":
        raise ValueError("unsupported RGB observation schema")
    if "mode" in manifest:
        raise ValueError("source package must be the original #31 multi package without mode")
    camera = manifest.get("camera")
    if (not isinstance(camera, dict) or camera.get("format") != "RGB24"
            or camera.get("width") != 320 or camera.get("height") != 240
            or camera.get("fov_degrees") != 90):
        raise ValueError("source camera does not match the #31 Doom multi contract")
    frames = manifest.get("frames")
    if not isinstance(frames, list) or len(frames) != 8:
        raise ValueError("#31 Doom multi input must contain exactly eight ordered frames")
    names, tics, times, files = [], [], [], {}
    for row in frames:
        if not isinstance(row, dict):
            raise ValueError("invalid source frame entry")
        name = row.get("file")
        if (not isinstance(name, str) or Path(name).name != name or not name.endswith(".ppm")
                or name in names):
            raise ValueError("source frame filenames must be unique PPM basenames")
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"source frame is missing or not a regular file: {name}")
        payload = path.read_bytes()
        if _sha(path) != row.get("sha256"):
            raise ValueError(f"source frame SHA-256 mismatch: {name}")
        expected_header = b"P6\n320 240\n255\n"
        if not payload.startswith(expected_header) or len(payload) != len(expected_header) + 320 * 240 * 3:
            raise ValueError(f"source PPM dimensions or RGB24 payload are invalid: {name}")
        tic, timestamp = row.get("tic"), row.get("time_seconds")
        if isinstance(tic, bool) or not isinstance(tic, int):
            raise ValueError("source frame tics must be integers")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)):
            raise ValueError("source frame times must be numeric")
        if abs(timestamp - tic / 35) > 1e-6:
            raise ValueError("source frame time_seconds must agree with tic / 35 fps")
        names.append(name); tics.append(tic); times.append(timestamp)
        files[name] = payload
    if any(b <= a for a, b in zip(tics, tics[1:])) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("source frame order must have increasing tics and times")
    expected_names = set(names) | {"manifest.json"}
    if {path.name for path in source.iterdir()} != expected_names:
        raise ValueError("source multi package contains missing or unexpected files")
    return manifest, frames, files


def _tree(root: Path) -> tuple[dict[str, str], list[str]]:
    hashes, directories = {}, []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"adapter output cannot contain symlinks: {path.relative_to(root)}")
        if path.is_dir():
            directories.append(path.relative_to(root).as_posix())
        elif path.is_file() and path != root / "manifest.json":
            hashes[path.relative_to(root).as_posix()] = _sha(path)
    return hashes, directories


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def run(source: Path, actions: Path, weights: Path, output: Path, device: str,
        *, observation_provider=None) -> dict:
    source, actions, weights, output = map(lambda p: Path(p).absolute(),
                                            (source, actions, weights, output))
    if source.is_symlink() or actions.is_symlink() or output.is_symlink():
        raise ValueError("source, actions, and output paths cannot be symlinks")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output directory must be empty")
    source_manifest, frames, source_files = _read_source(source)
    source_manifest_path = source / "manifest.json"
    source_manifest_sha = _sha(source_manifest_path)
    if not actions.is_file() or actions.is_symlink():
        raise ValueError("semantic action JSON must be a regular file")
    action_doc = json.loads(actions.read_text())
    if not isinstance(action_doc, dict) or not isinstance(action_doc.get("actions"), list) or not action_doc["actions"]:
        raise ValueError("semantic action JSON must contain a nonempty actions list")
    output.mkdir(parents=True, exist_ok=True)
    adapted_dir = output / "adapted_rgb"
    adapted_dir.mkdir()
    for name, payload in source_files.items():
        (adapted_dir / name).write_bytes(payload)
    adapted_manifest = dict(source_manifest)
    adapted_manifest["mode"] = "sparse-multiview"
    _write_json(adapted_dir / "manifest.json", adapted_manifest)

    chain = _load_chain()
    chain_result = chain.run(adapted_dir, actions, weights, output / "da3_chain", device,
                             observation_provider=observation_provider)
    lineage = {
        "schema": ADAPTER_SCHEMA,
        "status": chain_result.get("status"),
        "source": {"directory": str(source), "manifest_sha256": source_manifest_sha,
                   "camera": source_manifest["camera"], "frames": frames},
        "adapted_manifest_sha256": _sha(adapted_dir / "manifest.json"),
        "semantic_actions": {"file": str(actions), "sha256": _sha(actions)},
        "chain": {"directory": "da3_chain", "schema": chain.SCHEMA,
                  "mode": "sparse-multiview", "status": chain_result.get("status")},
        "claim": "DA3 sparse-multiview scene, semantic replay, and neutral RGB proxy; no V2V claim",
    }
    _write_json(output / "lineage.json", lineage)
    hashes, directories = _tree(output)
    manifest = {"schema": ADAPTER_SCHEMA, "status": chain_result.get("status"),
        "outputs_sha256": hashes, "output_directories": directories}
    _write_json(output / "manifest.json", manifest)
    if chain_result.get("status") == "complete":
        report = check(output)
        if not report["passed"]:
            lineage["status"] = "failed"
            lineage["failure"] = {"stage": "adapter_check", "checks": report.get("checks", {})}
            _write_json(output / "lineage.json", lineage)
            hashes, directories = _tree(output)
            manifest.update(status="failed", outputs_sha256=hashes,
                            output_directories=directories)
            _write_json(output / "manifest.json", manifest)
    return lineage


def check(output: Path) -> dict:
    output = Path(output).absolute()
    checks = {"adapter_status": False, "output_inventory_hashes": False,
              "source_manifest_and_frames": False, "adapted_package_exact": False,
              "da3_multiview_chain": False, "semantic_actions": False}
    try:
        if output.is_symlink() or not output.is_dir():
            raise ValueError("adapter output must be a regular directory")
        record = json.loads((output / "manifest.json").read_text())
        lineage = json.loads((output / "lineage.json").read_text())
        checks["adapter_status"] = (record.get("schema") == lineage.get("schema") == ADAPTER_SCHEMA
            and record.get("status") == lineage.get("status") == "complete"
            and lineage.get("chain", {}).get("status") == "complete")
        hashes, directories = _tree(output)
        checks["output_inventory_hashes"] = (record.get("outputs_sha256") == hashes
            and record.get("output_directories") == directories)
        source = Path(lineage["source"]["directory"])
        source_manifest, frames, source_files = _read_source(source)
        source_manifest_sha = _sha(source / "manifest.json")
        checks["source_manifest_and_frames"] = (
            source_manifest_sha == lineage["source"]["manifest_sha256"]
            and source_manifest["camera"] == lineage["source"]["camera"]
            and frames == lineage["source"]["frames"])
        adapted = dict(source_manifest); adapted["mode"] = "sparse-multiview"
        adapted_dir = output / "adapted_rgb"
        expected = dict(source_files)
        expected["manifest.json"] = (json.dumps(adapted, sort_keys=True, indent=2) + "\n").encode()
        actual = {p.name: p.read_bytes() for p in adapted_dir.iterdir() if p.is_file()}
        checks["adapted_package_exact"] = (actual == expected
            and _sha(adapted_dir / "manifest.json") == lineage["adapted_manifest_sha256"])
        chain = _load_chain()
        chain_report = chain.check(output / "da3_chain")
        chain_doc = json.loads((output / "da3_chain" / "chain.json").read_text())
        obs_manifest = json.loads((output / "da3_chain" / "observation" / "inputs" / "manifest.json").read_text())
        checks["da3_multiview_chain"] = (chain_report.get("passed") is True
            and chain_doc.get("schema") == chain.SCHEMA
            and chain_doc.get("mode") == "sparse-multiview"
            and chain_doc.get("inputs", {}).get("rgb_manifest_sha256") == _sha(adapted_dir / "manifest.json")
            and obs_manifest == adapted and chain_doc.get("inputs", {}).get("frame_count") == 8)
        action_info = lineage["semantic_actions"]
        action_path = Path(action_info["file"])
        replay = json.loads((output / "da3_chain" / "replay" / "replay.json").read_text())
        checks["semantic_actions"] = (_sha(action_path) == action_info["sha256"]
            and replay.get("actions_sha256") == action_info["sha256"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        pass
    passed = all(checks.values())
    return {"schema": CHECK_SCHEMA, "passed": passed,
            "status": "complete" if passed else "failed", "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("multi_observation_dir", type=Path)
    run_parser.add_argument("actions_json", type=Path)
    run_parser.add_argument("weights_dir", type=Path)
    run_parser.add_argument("output_dir", type=Path)
    run_parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    check_parser = sub.add_parser("check"); check_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        result = run(args.multi_observation_dir, args.actions_json, args.weights_dir,
                     args.output_dir, args.device)
        print(json.dumps(result, sort_keys=True))
        if result.get("status") != "complete":
            parser.exit(2, "Doom multi DA3 chain failed; see lineage.json and da3_chain/chain.json\n")
    else:
        result = check(args.output_dir)
        print(json.dumps(result, sort_keys=True))
        if not result["passed"]:
            parser.exit(2, "Doom multi DA3 chain check failed\n")


if __name__ == "__main__":
    main()
