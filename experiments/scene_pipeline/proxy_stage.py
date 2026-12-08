"""Render portable scene-package proxy frames from a checked physics trajectory."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .contracts import check_stage, record_stage, sha256
from .package_physics import check as check_physics
from .proxy_geometry import CpuProxyScene, CudaProxyScene, ProxyScene

SCHEMA = "pwm.package-proxy.v1"
FPS = (24, 30)
PHYSICS_HZ = 120


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sample_steps(ticks: int, fps: int) -> list[int]:
    """Frame zero is initial; later frames are exact post-step physics states."""
    if type(ticks) is not int or ticks < 0 or fps not in FPS:
        raise ValueError("invalid proxy clock")
    stride = PHYSICS_HZ // fps
    return list(range(0, ticks + 1, stride))


def _source(package_root: Path, physics_root: Path) -> dict:
    return {"schema": SCHEMA, "package_root": str(package_root),
            "physics_root": str(physics_root),
            "package_manifest_sha256": sha256(package_root / "manifest.json"),
            "physics_trajectory_sha256": sha256(physics_root / "trajectory.json")}


def _arrays(frame: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = []
    for item in frame:
        if hasattr(item, "detach"):
            item = item.detach().cpu().numpy()
        arrays.append(np.asarray(item))
    rgb, depth, ids = arrays
    if (rgb.dtype != np.uint8 or ids.dtype not in (np.int32, np.int64, np.uint16) or
            not np.issubdtype(depth.dtype, np.floating) or
            rgb.shape != (*ids.shape, 3) or depth.shape != ids.shape or
            not np.isfinite(depth).all() or np.any(depth < 0) or
            np.any(depth > 65.535) or np.any(ids < 0) or np.any(ids > 65535)):
        raise ValueError("proxy backend returned invalid RGB, metric depth or IDs")
    return rgb, np.rint(depth * 1000).astype(np.uint16), ids.astype(np.uint16)


def _encode(frames: Path, fps: int, target: Path) -> float:
    started = time.perf_counter()
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-framerate", str(fps), "-i", str(frames / "%06d.png"),
               "-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24", str(target)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode or not target.is_file():
        raise RuntimeError(f"RGB video encode failed: {result.stderr.strip()}")
    return time.perf_counter() - started


def _check_video(path: Path, fps: int, width: int, height: int, frames: int) -> None:
    result = subprocess.run([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of", "json", str(path)], capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"proxy RGB video is unreadable: {result.stderr.strip()}")
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("proxy RGB video lacks one video stream")
    stream = streams[0]
    if (stream.get("width") != width or stream.get("height") != height or
            stream.get("avg_frame_rate") != f"{fps}/1" or
            int(stream.get("nb_read_frames", -1)) != frames):
        raise ValueError("proxy RGB video dimensions, rate or frame count differs")


def _check_video_pixels(video: Path, rgb_directory: Path, width: int,
                        height: int, frames: int) -> None:
    process = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(video), "-fps_mode", "passthrough", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "pipe:1"], stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL)
    frame_bytes = width * height * 3
    try:
        for index in range(frames):
            raw = process.stdout.read(frame_bytes)
            expected = np.asarray(Image.open(rgb_directory / f"{index:06d}.png").convert("RGB"))
            if len(raw) != frame_bytes or not np.array_equal(
                    np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3), expected):
                raise ValueError(f"proxy RGB video pixel mismatch at frame {index}")
        if process.stdout.read(1) or process.wait() != 0:
            raise ValueError("proxy RGB video has extra or unreadable frames")
    finally:
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()


def run(package_root: Path, physics_root: Path, output: Path, *, fps: int = 24,
        width: int = 640, backend: str = "cuda") -> dict:
    package_root, physics_root, output = (Path(value).resolve()
                                          for value in (package_root, physics_root, output))
    if (output == package_root or package_root in output.parents or
            output == physics_root or physics_root in output.parents):
        raise ValueError("proxy output must be outside its source directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("proxy output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source = None
    try:
        if fps not in FPS or backend not in ("cuda", "cpu"):
            raise ValueError("unsupported proxy frame rate or backend")
        if check_physics(physics_root, package_root, replay=False)["status"] != "complete":
            raise ValueError("proxy requires a completed physics trajectory")
        trajectory = json.loads((physics_root / "trajectory.json").read_text())
        source = _source(package_root, physics_root)
        _write(output / "source.json", source)
        setup_started = time.perf_counter()
        renderer = (CudaProxyScene if backend == "cuda" else CpuProxyScene)(
            package_root, width=width)
        setup_s = time.perf_counter() - setup_started
        geometry = renderer.geometry
        for name in ("rgb", "depth_mm", "instance_id"):
            (output / name).mkdir()
        rows, render_s, readback_s, write_s = [], 0.0, 0.0, 0.0
        for index, step in enumerate(sample_steps(len(trajectory["steps"]), fps)):
            state = (trajectory["initial"] if step == 0 else
                     trajectory["steps"][step - 1]["state"])
            render_started = time.perf_counter()
            frame = renderer.frame(state)
            if backend == "cuda":
                import torch
                torch.cuda.synchronize()
            rendered = time.perf_counter() - render_started
            readback_started = time.perf_counter()
            rgb, depth_mm, ids = _arrays(frame)
            readback = time.perf_counter() - readback_started
            if not np.array_equal(rgb, geometry.palette[ids]):
                raise ValueError("proxy RGB does not match instance palette")
            if np.any((depth_mm == 0) != (ids == 0)):
                raise ValueError("proxy depth and ID coverage differ")
            write_started = time.perf_counter()
            names = {"rgb": f"rgb/{index:06d}.png",
                     "depth_mm": f"depth_mm/{index:06d}.png",
                     "instance_id": f"instance_id/{index:06d}.png"}
            Image.fromarray(rgb).save(output / names["rgb"])
            Image.fromarray(depth_mm).save(output / names["depth_mm"])
            Image.fromarray(ids).save(output / names["instance_id"])
            written = time.perf_counter() - write_started
            render_s += rendered
            readback_s += readback
            write_s += written
            rows.append({"index": index, "time_s": step / PHYSICS_HZ,
                         "physics_step": step, "player_position_m": state["player_position_m"],
                         "player_yaw_deg": state["player_yaw_deg"],
                         "objects": state["objects"], "files": names,
                         "sha256": {kind: sha256(output / path) for kind, path in names.items()},
                         "timing_s": {"render": rendered, "readback": readback,
                                      "write": written}})
        encode_s = _encode(output / "rgb", fps, output / "rgb.mp4")
        _check_video(output / "rgb.mp4", fps, geometry.width, geometry.height, len(rows))
        _check_video_pixels(output / "rgb.mp4", output / "rgb", geometry.width,
                            geometry.height, len(rows))
        ledger = {"schema": SCHEMA, "status": "complete", "source": source,
                  "backend": backend, "fps": fps, "width": geometry.width,
                  "height": geometry.height, "depth_unit": "millimeter",
                  "unknown_color_rgb": list(geometry.unknown),
                  "entities": geometry.entities, "frames": rows,
                  "timing_s": {"setup": setup_s, "render": render_s,
                               "readback": readback_s, "write": write_s,
                               "encode": encode_s}}
        _write(output / "ledger.json", ledger)
        outputs = ["ledger.json", "rgb.mp4", *(
            path for row in rows for path in row["files"].values())]
        record_stage(output, "proxy", ["source.json"], outputs,
                     implementation=f"{backend}-package-raster", version="1",
                     parameters={"fps": fps, "width": width},
                     timing_s={**ledger["timing_s"], "total": time.perf_counter() - started})
        return ledger
    except Exception as exc:
        for name in ("rgb", "depth_mm", "instance_id"):
            shutil.rmtree(output / name, ignore_errors=True)
        for name in ("rgb.mp4", "ledger.json", "stages/proxy.json"):
            (output / name).unlink(missing_ok=True)
        failure = {"schema": SCHEMA, "status": "failed", "reason": str(exc),
                   "type": type(exc).__name__, "source": source}
        _write(output / "failure.json", failure)
        record_stage(output, "proxy", ["source.json"] if source else [],
                     ["failure.json"], implementation=f"{backend}-package-raster",
                     version="1", parameters={"fps": fps, "width": width},
                     timing_s={"total": time.perf_counter() - started},
                     status="failed", failure=str(exc))
        return failure


def check(output: Path, package_root: Path | None = None,
          physics_root: Path | None = None) -> dict:
    """Read-only lineage, frame ledger and pixel-content inspection."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("proxy output cannot be a symlink")
    output = output.resolve()
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("proxy output contains a symlink")
    stage = check_stage(output, "proxy")
    if stage["status"] == "failed":
        failure = json.loads((output / "failure.json").read_text())
        expected = {"failure.json", "stages/proxy.json"}
        if (output / "source.json").is_file():
            expected.add("source.json")
        files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        if files != expected or failure["status"] != "failed":
            raise ValueError("invalid failed proxy stage")
        if (output / "source.json").is_file():
            source = json.loads((output / "source.json").read_text())
            package_root = Path(package_root or source["package_root"]).resolve()
            physics_root = Path(physics_root or source["physics_root"]).resolve()
            actual_source = _source(package_root, physics_root)
            if (source.get("package_manifest_sha256") != actual_source["package_manifest_sha256"] or
                    source.get("physics_trajectory_sha256") != actual_source["physics_trajectory_sha256"]):
                raise ValueError("failed proxy input lineage differs")
        return failure
    source = json.loads((output / "source.json").read_text())
    package_root = Path(package_root or source["package_root"]).resolve()
    physics_root = Path(physics_root or source["physics_root"]).resolve()
    if check_physics(physics_root, package_root, replay=False)["status"] != "complete":
        raise ValueError("proxy requires a completed physics trajectory")
    actual_source = _source(package_root, physics_root)
    if (source.get("schema") != SCHEMA or
            source.get("package_manifest_sha256") != actual_source["package_manifest_sha256"] or
            source.get("physics_trajectory_sha256") != actual_source["physics_trajectory_sha256"]):
        raise ValueError("proxy input lineage differs")
    trajectory = json.loads((physics_root / "trajectory.json").read_text())
    ledger = json.loads((output / "ledger.json").read_text())
    if (ledger.get("schema") != SCHEMA or ledger.get("status") != "complete" or
            ledger.get("source") != source or ledger.get("fps") not in FPS or
            ledger.get("backend") not in ("cuda", "cpu")):
        raise ValueError("invalid proxy ledger")
    geometry = ProxyScene(package_root, width=ledger["width"])
    if (ledger["height"] != geometry.height or
            ledger["unknown_color_rgb"] != list(geometry.unknown) or
            ledger["entities"] != geometry.entities):
        raise ValueError("proxy geometry inventory differs")
    steps = sample_steps(len(trajectory["steps"]), ledger["fps"])
    if len(ledger["frames"]) != len(steps):
        raise ValueError("proxy frame count differs from physics clock")
    expected_files = {"source.json", "ledger.json", "rgb.mp4", "stages/proxy.json"}
    for index, (row, step) in enumerate(zip(ledger["frames"], steps)):
        state = trajectory["initial"] if step == 0 else trajectory["steps"][step - 1]["state"]
        names = {"rgb": f"rgb/{index:06d}.png", "depth_mm": f"depth_mm/{index:06d}.png",
                 "instance_id": f"instance_id/{index:06d}.png"}
        if (row["index"] != index or row["physics_step"] != step or
                not math.isclose(row["time_s"], step / PHYSICS_HZ, abs_tol=1e-10) or
                row["player_position_m"] != state["player_position_m"] or
                row["player_yaw_deg"] != state["player_yaw_deg"] or
                row["objects"] != state["objects"] or row["files"] != names or
                row["sha256"] != {kind: sha256(output / path) for kind, path in names.items()}):
            raise ValueError(f"proxy frame ledger differs: {index}")
        expected_files.update(names.values())
        rgb = np.asarray(Image.open(output / names["rgb"]).convert("RGB"))
        depth = np.asarray(Image.open(output / names["depth_mm"]))
        ids = np.asarray(Image.open(output / names["instance_id"]))
        if (rgb.shape != (geometry.height, geometry.width, 3) or
                depth.shape != (geometry.height, geometry.width) or
                ids.shape != (geometry.height, geometry.width) or
                np.any(ids >= len(geometry.palette)) or
                not np.array_equal(rgb, geometry.palette[ids]) or
                np.any((depth == 0) != (ids == 0))):
            raise ValueError(f"proxy frame pixels differ: {index}")
    files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if files != expected_files or set(stage["outputs"]) != expected_files - {"source.json", "stages/proxy.json"}:
        raise ValueError("unexpected proxy output files")
    _check_video(output / "rgb.mp4", ledger["fps"], geometry.width,
                 geometry.height, len(steps))
    _check_video_pixels(output / "rgb.mp4", output / "rgb", geometry.width,
                        geometry.height, len(steps))
    return {"schema": SCHEMA, "status": "complete", "passed": True,
            "frames": len(steps), "fps": ledger["fps"], "backend": ledger["backend"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    for name in ("package", "physics", "output"):
        runner.add_argument(name, type=Path)
    runner.add_argument("--fps", type=int, choices=FPS, default=24)
    runner.add_argument("--width", type=int, default=640)
    runner.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    checker.add_argument("--package", type=Path)
    checker.add_argument("--physics", type=Path)
    args = parser.parse_args()
    result = (run(args.package, args.physics, args.output, fps=args.fps,
                  width=args.width, backend=args.backend) if args.command == "run"
              else check(args.output, args.package, args.physics))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["status"] == "failed":
        parser.exit(2, "package proxy failed; see failure.json\n")


if __name__ == "__main__":
    main()
