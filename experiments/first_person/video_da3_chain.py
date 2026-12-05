"""Opt-in FFV1 video to sparse-multiview DA3 scene/replay/proxy chain.

Video order and timestamps remain source observation evidence. Semantic replay
actions are read from a separate controller JSON file.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VIDEO = HERE / "video.py"
MULTIVIEW = REPO / "experiments" / "indoor_static" / "da3_multiview_chain.py"
ADAPTER_SCHEMA = "pwm.ffv1-video-da3-chain.v1"
CHECK_SCHEMA = "pwm.ffv1-video-da3-chain-check.v1"


def _load(name: str, path: Path):
    if path == MULTIVIEW and str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_lineage(manifest: dict, rows: list[dict]) -> list[dict]:
    """Add the packaged PPM hash beside the decoded RGB hash for every frame."""
    return [dict(row, packaged_frame_sha256=manifest["frames"][index]["sha256"])
            for index, row in enumerate(rows)]


def _selected_manifest(source_manifest: dict, video_name: str, video_sha: str,
                      source_manifest_sha: str, source_rows: list[dict], indices: list[int]) -> dict:
    frames = []
    for output_index, source_index in enumerate(indices):
        source = source_rows[source_index]
        frames.append({
            "file": f"{output_index:05d}.ppm",
            "sha256": source["adapted_ppm_sha256"],
            "tic": source["tic"],
            "time_seconds": source["time_seconds"],
            "source_index": source_index,
            "source_file": source["file"],
            "source_package_sha256": source["packaged_frame_sha256"],
            "source_rgb_sha256": source["rgb_sha256"],
        })
    return {
        "schema": "pwm.rgb-observation.v1",
        "mode": "sparse-multiview",
        "camera": source_manifest["camera"],
        "scene_version": source_manifest.get("scene_version"),
        "route": "decoded-video-sparse-multiview",
        "frames": frames,
        "actions": [],
        "video_lineage": {
            "file": video_name,
            "codec": "ffv1",
            "fps": source_manifest["video"]["fps"],
            "sha256": video_sha,
            "source_manifest_sha256": source_manifest_sha,
            "frame_selection_rule": "six evenly spaced temporal anchors plus immediate successor; cap 12",
        },
    }


def _expected_package(source_manifest: dict, video_name: str, video_sha: str,
                      manifest_sha: str, images: list[bytes], rows: list[dict], indices: list[int]):
    width, height = source_manifest["camera"]["width"], source_manifest["camera"]["height"]
    selected_rows = []
    files = {}
    for output_index, source_index in enumerate(indices):
        raw = images[source_index]
        name = f"{output_index:05d}.ppm"
        payload = f"P6\n{width} {height}\n255\n".encode() + raw
        files[name] = payload
        row = dict(rows[source_index])
        row["adapted_ppm_sha256"] = hashlib.sha256(payload).hexdigest()
        selected_rows.append(row)
    manifest = _selected_manifest(source_manifest, video_name, video_sha,
                                  manifest_sha, selected_rows, list(range(len(selected_rows))))
    # Restore the original index mapping after assembling rows in selected order.
    for out_row, source_index in zip(manifest["frames"], indices):
        out_row["source_index"] = source_index
    files["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return files, manifest


def _write_expected(folder: Path, files: dict[str, bytes]) -> None:
    folder.mkdir(parents=True)
    for name, payload in files.items():
        (folder / name).write_bytes(payload)


def _tree_hashes(root: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"adapter output cannot contain symlinks: {path.relative_to(root)}")
        if path.is_file() and path != root / "manifest.json":
            hashes[path.relative_to(root).as_posix()] = _sha(path)
    return hashes


def _tree_directories(root: Path) -> list[str]:
    directories = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"adapter output cannot contain symlinks: {path.relative_to(root)}")
        if path.is_dir():
            directories.append(path.relative_to(root).as_posix())
    return directories


def run(observations: Path, actions_path: Path, weights: Path, output: Path,
        device: str, *, observation_provider=None) -> dict:
    video = _load("pwm_video_source", VIDEO)
    chain = _load("pwm_da3_multiview_chain", MULTIVIEW)
    observations, actions_path, weights, output = map(
        lambda value: Path(value).resolve(), (observations, actions_path, weights, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    source_dir, source_manifest, source_video, images, decoded_rows = video.read_source(observations)
    rows = _frame_lineage(source_manifest, decoded_rows)
    indices, _, _ = video.select_frames(images, rows, limit=12)
    if len(indices) < 2:
        raise ValueError("DA3 sparse multiview requires at least two selected video frames")
    if not actions_path.is_file() or actions_path.is_symlink():
        raise ValueError("semantic action JSON must be a regular file")
    action_doc = json.loads(actions_path.read_text())
    if not isinstance(action_doc, dict) or not isinstance(action_doc.get("actions"), list) or not action_doc["actions"]:
        raise ValueError("semantic action JSON must contain a nonempty actions list")
    output.mkdir(parents=True, exist_ok=True)
    selected_dir = output / "selected_rgb"
    expected, adapted_manifest = _expected_package(source_manifest, source_video.name,
        video.sha(source_video), video.sha(source_dir / "manifest.json"), images, rows, indices)
    _write_expected(selected_dir, expected)
    chain_dir = output / "da3_chain"
    result = chain.run(selected_dir, actions_path, weights, chain_dir, device,
                       observation_provider=observation_provider)
    lineage = {
        "schema": ADAPTER_SCHEMA,
        "status": result.get("status"),
        "source": {
            "observation_directory": str(source_dir),
            "manifest_sha256": video.sha(source_dir / "manifest.json"),
            "video_file": source_video.name,
            "video_sha256": video.sha(source_video),
            "codec": "ffv1",
            "fps": source_manifest["video"]["fps"],
            "frames": rows,
        },
        "selection": {
            "rule": "six evenly spaced temporal anchors plus immediate successor; cap 12",
            "source_indices": indices,
            "frames": [adapted_manifest["frames"][i] for i in range(len(indices))],
        },
        "selected_manifest_sha256": _sha(selected_dir / "manifest.json"),
        "semantic_actions": {"file": str(actions_path), "sha256": video.sha(actions_path)},
        "chain": {"directory": "da3_chain", "schema": chain.SCHEMA,
                  "mode": "sparse-multiview", "status": result.get("status")},
        "chronology_contract": "source video frame chronology is independent of semantic replay actions",
        "claim": "DA3 sparse-multiview scene, semantic replay, and neutral RGB proxy; no V2V claim",
    }
    (output / "lineage.json").write_text(json.dumps(lineage, sort_keys=True, indent=2) + "\n")
    manifest = {"schema": ADAPTER_SCHEMA, "status": result.get("status"),
                "outputs_sha256": _tree_hashes(output),
                "output_directories": _tree_directories(output)}
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    if result.get("status") == "complete":
        report = check(output)
        if not report["passed"]:
            lineage["status"] = "failed"
            lineage["failure"] = {"stage": "adapter_check", "checks": report["checks"]}
            (output / "lineage.json").write_text(json.dumps(lineage, sort_keys=True, indent=2) + "\n")
            manifest["status"] = "failed"
            manifest["outputs_sha256"] = _tree_hashes(output)
            (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return lineage


def check(output: Path) -> dict:
    output = Path(output).resolve()
    checks = {"adapter_schema": False, "output_hashes": False, "source_video_package": False,
              "selected_decoded_rgb": False, "chain_multiview_lineage": False,
              "semantic_action_separation": False, "no_v2v_claim": False}
    try:
        manifest = json.loads((output / "manifest.json").read_text())
        lineage = json.loads((output / "lineage.json").read_text())
        checks["adapter_schema"] = (manifest.get("schema") == ADAPTER_SCHEMA == lineage.get("schema")
            and manifest.get("status") == lineage.get("status") == "complete"
            and lineage.get("chain", {}).get("status") == "complete")
        checks["output_hashes"] = (manifest.get("outputs_sha256") == _tree_hashes(output)
            and manifest.get("output_directories") == _tree_directories(output))
        video = _load("pwm_video_check", VIDEO)
        chain = _load("pwm_da3_multiview_check", MULTIVIEW)
        source = lineage["source"]
        source_dir = Path(source["observation_directory"])
        _, source_manifest, source_video, images, decoded_rows = video.read_source(source_dir)
        rows = _frame_lineage(source_manifest, decoded_rows)
        indices, _, _ = video.select_frames(images, rows, limit=12)
        checks["source_video_package"] = (
            source_video.name == source["video_file"] and video.sha(source_video) == source["video_sha256"]
            and video.sha(source_dir / "manifest.json") == source["manifest_sha256"]
            and rows == source["frames"] and indices == lineage["selection"]["source_indices"])
        expected, expected_manifest = _expected_package(source_manifest, source_video.name,
            video.sha(source_video), video.sha(source_dir / "manifest.json"), images, rows, indices)
        selected = output / "selected_rgb"
        actual = {p.name: p.read_bytes() for p in selected.iterdir() if p.is_file()}
        checks["selected_decoded_rgb"] = (actual == expected and
            json.loads((selected / "manifest.json").read_text()) == expected_manifest and
            _sha(selected / "manifest.json") == lineage["selected_manifest_sha256"])
        chain_report = chain.check(output / "da3_chain")
        chain_doc = json.loads((output / "da3_chain" / "chain.json").read_text())
        obs_doc = json.loads((output / "da3_chain" / "observation" / "inputs" / "manifest.json").read_text())
        checks["chain_multiview_lineage"] = (
            chain_report.get("passed") is True and chain_doc.get("schema") == chain.SCHEMA
            and chain_doc.get("mode") == "sparse-multiview"
            and chain_doc.get("inputs", {}).get("rgb_manifest_sha256") == _sha(selected / "manifest.json")
            and obs_doc == expected_manifest
            and chain_doc.get("inputs", {}).get("frame_count") == len(indices))
        actions = lineage["semantic_actions"]
        actions_path = Path(actions["file"])
        action_data = json.loads(actions_path.read_text())
        replay = json.loads((output / "da3_chain" / "replay" / "replay.json").read_text())
        checks["semantic_action_separation"] = (
            isinstance(action_data.get("actions"), list) and bool(action_data["actions"])
            and video.sha(actions_path) == actions["sha256"]
            and replay.get("actions_sha256") == actions["sha256"]
            and lineage.get("chronology_contract") == "source video frame chronology is independent of semantic replay actions")
        checks["no_v2v_claim"] = ("no V2V claim" in lineage.get("claim", "")
            and "no video-to-video model was run or accepted" in chain_doc.get("limitations", []))
    except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError):
        pass
    passed = all(checks.values())
    return {"schema": CHECK_SCHEMA, "passed": passed, "status": "complete" if passed else "failed",
            "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("observations", type=Path)
    run_parser.add_argument("actions_json", type=Path)
    run_parser.add_argument("weights_dir", type=Path)
    run_parser.add_argument("output_dir", type=Path)
    run_parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    check_parser = sub.add_parser("check")
    check_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        result = run(args.observations, args.actions_json, args.weights_dir,
                     args.output_dir, args.device)
        print(json.dumps(result, sort_keys=True))
        if result["status"] != "complete":
            parser.exit(2, "video DA3 chain failed; see manifest.json\n")
    else:
        result = check(args.output_dir)
        print(json.dumps(result, sort_keys=True))
        if not result["passed"]:
            parser.exit(2, "video DA3 chain check failed\n")


if __name__ == "__main__":
    main()
