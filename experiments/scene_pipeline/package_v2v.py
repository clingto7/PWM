"""Feed live CUDA package-proxy RGB tensors to EdenLive from a saved trajectory.

EdenLive requests sparse latent conditions. Every intervening 24 FPS proxy
frame is still rendered in trajectory order; none is read from a proxy video.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import yaml

from .contracts import check_stage, load_scene_package, record_stage, sha256
from .package_physics import check as check_physics
from .proxy_geometry import CudaProxyScene
from .proxy_stage import _check_video, check as check_proxy, sample_steps

SCHEMA = "pwm.package-v2v.v1"


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _model_runner():
    path = Path(__file__).resolve().parents[1] / "skeleton/edenlive_online.py"
    spec = importlib.util.spec_from_file_location("pwm_package_edenlive", path)
    if spec is None or spec.loader is None:
        raise ImportError("EdenLive online runner unavailable")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TorchCudaOps:
    @staticmethod
    def is_cuda(tensor) -> bool:
        import torch
        return torch.is_tensor(tensor) and tensor.is_cuda

    @staticmethod
    def synchronize() -> None:
        import torch
        torch.cuda.synchronize()

    @staticmethod
    def stack(tensors):
        import torch
        return torch.stack(tensors, dim=1).unsqueeze(0)


class PackageTrajectoryFeed:
    """Chunk-lazy CUDA renderer using the package and exact 120 Hz physics states."""

    def __init__(self, trajectory: dict, renderer, resize_rgb, *, ops=None):
        self.trajectory, self.renderer, self.resize_rgb = trajectory, renderer, resize_rgb
        self.ops = ops or TorchCudaOps()
        self.steps = sample_steps(len(trajectory["steps"]), 24)
        if len(self.steps) < 9 or (len(self.steps) - 1) % 4:
            raise ValueError("EdenLive requires at least 9 and exactly 4n+1 proxy frames")
        self.frame_count = len(self.steps)
        self.next_frame = 0
        self.next_latent = 0
        self.events = []
        self.spans = []

    def _render_next(self):
        index = self.next_frame
        physics_step = self.steps[index]
        state = (self.trajectory["initial"] if physics_step == 0 else
                 self.trajectory["steps"][physics_step - 1]["state"])
        started = time.perf_counter()
        rgb, depth, ids = self.renderer.frame(state)
        self.ops.synchronize()
        render_s = time.perf_counter() - started
        if (not all(self.ops.is_cuda(item) for item in (rgb, depth, ids)) or
                len(rgb.shape) != 3 or rgb.shape[-1] != 3 or
                depth.shape != ids.shape or depth.shape != rgb.shape[:2]):
            raise ValueError("package proxy frame must be live CUDA HWC RGB, depth and IDs")
        self.events.append({"index": index, "time_s": physics_step / 120,
                            "physics_step": physics_step,
                            "player_position_m": state["player_position_m"],
                            "player_yaw_deg": state["player_yaw_deg"],
                            "objects": state["objects"], "render_s": render_s})
        self.next_frame += 1
        return rgb

    def chunk(self, latent_start: int, latent_count: int):
        if (type(latent_start) is not int or type(latent_count) is not int or
                not 1 <= latent_count <= 3 or latent_start != self.next_latent):
            raise ValueError("EdenLive chunks must be contiguous and have 1..3 latent frames")
        samples = [4 * index for index in range(latent_start, latent_start + latent_count)]
        if samples[-1] >= self.frame_count:
            raise ValueError("EdenLive chunk exceeds trajectory")
        sampled = []
        handoff_started = time.perf_counter()
        while self.next_frame <= samples[-1]:
            index = self.next_frame
            rgb = self._render_next()
            if index in samples:
                sampled.append(self.resize_rgb(rgb))
        condition = self.ops.stack(sampled)
        self.ops.synchronize()
        handoff_s = time.perf_counter() - handoff_started - sum(
            self.events[index]["render_s"] for index in range(
                self.spans[-1]["physics_frames_through"] + 1 if self.spans else 0,
                self.next_frame))
        if not self.ops.is_cuda(condition) or tuple(condition.shape[:3]) != (
                1, 3, latent_count):
            raise ValueError("EdenLive condition must be a live CUDA [1,3,T,H,W] tensor")
        self.spans.append({"latent_start": latent_start, "latent_count": latent_count,
                           "source_frame_indices": samples,
                           "physics_frames_through": self.next_frame - 1,
                           "tensor_handoff_s": max(0.0, handoff_s)})
        self.next_latent += latent_count
        return condition

    def finish(self) -> None:
        while self.next_frame < self.frame_count:
            self._render_next()


def _source(package_root: Path, physics_root: Path, proxy_root: Path,
            first_frame: Path, config_path: Path) -> dict:
    return {"schema": SCHEMA, "package_root": str(package_root),
            "physics_root": str(physics_root), "proxy_root": str(proxy_root),
            "first_frame": str(first_frame),
            "config_path": str(config_path),
            "package_manifest_sha256": sha256(package_root / "manifest.json"),
            "trajectory_sha256": sha256(physics_root / "trajectory.json"),
            "proxy_ledger_sha256": sha256(proxy_root / "ledger.json"),
            "proxy_video_sha256": sha256(proxy_root / "rgb.mp4"),
            "first_frame_sha256": sha256(first_frame),
            "config_sha256": sha256(config_path)}


def _model_files(output: Path) -> dict[str, str]:
    root = output / "edenlive"
    if not root.is_dir():
        return {}
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("EdenLive output contains a symlink")
    return {path.relative_to(output).as_posix(): sha256(path)
            for path in root.rglob("*") if path.is_file()}


def _remove_output_symlinks(output: Path) -> list[str]:
    removed = []
    for path in output.rglob("*"):
        if path.is_symlink():
            removed.append(path.relative_to(output).as_posix())
            path.unlink()
    return removed


def run(package_root: Path, physics_root: Path, proxy_root: Path, first_frame: Path,
        config_path: Path, output: Path, *, width: int = 640, prompt: str = "",
        runner=None, renderer_factory=None, resize_rgb=None, ops=None) -> dict:
    package_root, physics_root, proxy_root, first_frame, config_path, output = (
        Path(path).resolve() for path in (
            package_root, physics_root, proxy_root, first_frame, config_path, output))
    if (output == package_root or package_root in output.parents or
            output == physics_root or physics_root in output.parents or
            output == proxy_root or proxy_root in output.parents):
        raise ValueError("V2V output must be outside its source directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("V2V output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    feed = None
    source = None
    stage = "inputs"
    try:
        if check_physics(physics_root, package_root, replay=False)["status"] != "complete":
            raise ValueError("V2V requires a completed physics trajectory")
        proxy_audit = check_proxy(proxy_root, package_root, physics_root)
        if proxy_audit["status"] != "complete" or proxy_audit["fps"] != 24:
            raise ValueError("V2V requires a checked 24 FPS package proxy")
        proxy_ledger = json.loads((proxy_root / "ledger.json").read_text())
        if renderer_factory is None and proxy_ledger["backend"] != "cuda":
            raise ValueError("online CUDA V2V requires a CUDA review proxy")
        if proxy_ledger["width"] != width:
            raise ValueError("V2V proxy width differs from saved review video")
        source = _source(package_root, physics_root, proxy_root, first_frame, config_path)
        _write(output / "source.json", source)
        if source["first_frame_sha256"] != load_scene_package(package_root)["observation_sha256"]:
            raise ValueError("EdenLive first RGB frame differs from package observation")
        trajectory = json.loads((physics_root / "trajectory.json").read_text())
        config = yaml.safe_load(config_path.read_text())
        if not isinstance(config, dict):
            raise ValueError("EdenLive config must be a mapping")
        config["_source"] = str(config_path)
        if runner is None:
            runner = _model_runner()
            runner.ensure_torchvision_compat()
        resize_rgb = resize_rgb or runner.resize_proxy_cuda
        stage = "proxy"
        renderer = (renderer_factory or CudaProxyScene)(package_root, width=width)
        feed = PackageTrajectoryFeed(trajectory, renderer, resize_rgb, ops=ops)
        if feed.frame_count != len(proxy_ledger["frames"]):
            raise ValueError("V2V proxy frame count differs from saved review video")
        stage = "model"
        model_started = time.perf_counter()
        video = runner.run_with_feed(first_frame, output / "edenlive", config, feed,
                                     frames=feed.frame_count, prompt=prompt)
        feed.finish()
        runner_s = time.perf_counter() - model_started
        proxy_render_s = sum(event["render_s"] for event in feed.events)
        tensor_handoff_s = sum(span["tensor_handoff_s"] for span in feed.spans)
        model_timeline = json.loads((output / "edenlive/timeline.json").read_text())
        model_write_s = model_timeline.get("video_write_s")
        if (isinstance(model_write_s, bool) or
                not isinstance(model_write_s, (int, float)) or
                not math.isfinite(model_write_s) or model_write_s < 0 or
                model_write_s > runner_s):
            raise ValueError("EdenLive video write timing is missing or invalid")
        model_generation_s = runner_s - proxy_render_s - tensor_handoff_s - model_write_s
        if model_generation_s < -1e-6:
            raise ValueError("EdenLive stage timing buckets overlap")
        model_generation_s = max(0.0, model_generation_s)
        video = Path(video).resolve()
        if video != output / "edenlive/model/final.mp4" or not video.is_file():
            raise ValueError("EdenLive runner did not produce model/final.mp4")
        _check_video(video, 24, 1280, 704, feed.frame_count)
        files = _model_files(output)
        ledger = {"schema": SCHEMA, "status": "complete", "source": source,
                  "fps": 24, "frame_count": feed.frame_count,
                  "proxy_size_wh": [renderer.geometry.width, renderer.geometry.height],
                  "events": feed.events, "spans": feed.spans, "model_files": files,
                  "video": "edenlive/model/final.mp4", "video_sha256": sha256(video),
                  "proxy_review_video": str(proxy_root / "rgb.mp4"),
                  "timing_s": {"proxy_render": proxy_render_s,
                               "tensor_handoff": tensor_handoff_s,
                               "model_generation": model_generation_s,
                               "model_video_write": model_write_s,
                               "total": time.perf_counter() - started}}
        _write(output / "ledger.json", ledger)
        record_stage(output, "v2v", ["source.json"], ["ledger.json", ledger["video"]],
                     implementation="package-cuda-to-edenlive", version="1",
                     parameters={"fps": 24, "width": width}, timing_s=ledger["timing_s"])
        return ledger
    except Exception as exc:
        removed_symlinks = _remove_output_symlinks(output)
        try:
            model_files = _model_files(output)
            inventory_error = None
        except Exception as inventory_exc:
            model_files = {}
            inventory_error = str(inventory_exc)
        failure = {"schema": SCHEMA, "status": "failed", "stage": stage,
                   "type": type(exc).__name__, "reason": str(exc), "source": source,
                   "events": feed.events if feed else [],
                   "spans": feed.spans if feed else [],
                   "model_files": model_files,
                   "inventory_error": inventory_error,
                   "removed_unsafe_symlinks": removed_symlinks,
                   "elapsed_s": time.perf_counter() - started}
        _write(output / "failure.json", failure)
        record_stage(output, "v2v", ["source.json"] if source else [],
                     ["failure.json"], implementation="package-cuda-to-edenlive",
                     version="1", parameters={"fps": 24, "width": width},
                     timing_s={"total": failure["elapsed_s"]}, status="failed",
                     failure=str(exc))
        return failure


def check(output: Path, package_root: Path | None = None,
          physics_root: Path | None = None, proxy_root: Path | None = None,
          first_frame: Path | None = None,
          config_path: Path | None = None) -> dict:
    """Read-only package, trajectory, model artifact and feed timeline check."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("V2V output cannot be a symlink")
    output = output.resolve()
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("V2V output contains a symlink")
    stage = check_stage(output, "v2v")
    document = json.loads((output / ("ledger.json" if stage["status"] == "complete"
                                    else "failure.json")).read_text())
    source = document["source"]
    if source is not None:
        package_root = Path(package_root or source["package_root"]).resolve()
        physics_root = Path(physics_root or source["physics_root"]).resolve()
        proxy_root = Path(proxy_root or source["proxy_root"]).resolve()
        first_frame = Path(first_frame or source["first_frame"]).resolve()
        config_path = Path(config_path or source["config_path"]).resolve()
        if check_physics(physics_root, package_root, replay=False)["status"] != "complete":
            raise ValueError("V2V requires a completed physics trajectory")
        if check_proxy(proxy_root, package_root, physics_root)["status"] != "complete":
            raise ValueError("V2V review proxy is incomplete")
        actual = _source(package_root, physics_root, proxy_root, first_frame, config_path)
        for field in ("package_manifest_sha256", "trajectory_sha256",
                      "proxy_ledger_sha256", "proxy_video_sha256",
                      "first_frame_sha256", "config_sha256"):
            if source[field] != actual[field]:
                raise ValueError(f"V2V source changed: {field}")
        if (stage["status"] == "complete" and
                source["first_frame_sha256"] != load_scene_package(package_root)["observation_sha256"]):
            raise ValueError("EdenLive first RGB frame differs from package observation")
    elif stage["status"] == "complete":
        raise ValueError("completed V2V has no source")
    if document["model_files"] != _model_files(output):
        raise ValueError("V2V model artifact inventory differs")
    files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    expected = {"stages/v2v.json", "source.json"} if source else {"stages/v2v.json"}
    expected.add("ledger.json" if stage["status"] == "complete" else "failure.json")
    expected.update(document["model_files"])
    if files != expected:
        raise ValueError("V2V output files differ")
    if stage["status"] == "failed":
        if document.get("schema") != SCHEMA or document.get("status") != "failed":
            raise ValueError("invalid V2V failure status")
        return document
    trajectory = json.loads((physics_root / "trajectory.json").read_text())
    steps = sample_steps(len(trajectory["steps"]), 24)
    proxy_ledger = json.loads((proxy_root / "ledger.json").read_text())
    model_timeline = json.loads((output / "edenlive/timeline.json").read_text())
    timing = document.get("timing_s")
    if (not isinstance(timing, dict) or set(timing) != {
            "proxy_render", "tensor_handoff", "model_generation", "model_video_write", "total"} or
            any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value < 0 for value in timing.values()) or
            timing["proxy_render"] + timing["tensor_handoff"] +
            timing["model_generation"] + timing["model_video_write"] > timing["total"] + 1e-6 or
            not math.isclose(timing["model_video_write"],
                             model_timeline.get("video_write_s", float("nan")),
                             rel_tol=0, abs_tol=1e-9)):
        raise ValueError("V2V timing buckets differ")
    if (document.get("schema") != SCHEMA or document.get("status") != "complete" or
            document.get("fps") != 24 or document.get("frame_count") != len(steps) or
            document.get("proxy_size_wh") != [proxy_ledger["width"], proxy_ledger["height"]] or
            document.get("proxy_review_video") != str(Path(source["proxy_root"]) / "rgb.mp4") or
            len(document.get("events", [])) != len(steps) or
            document.get("video") != "edenlive/model/final.mp4" or
            document.get("video_sha256") != sha256(output / document["video"])):
        raise ValueError("invalid V2V ledger or output")
    for index, (event, step) in enumerate(zip(document["events"], steps)):
        state = trajectory["initial"] if step == 0 else trajectory["steps"][step - 1]["state"]
        if (event["index"] != index or event["physics_step"] != step or
                not math.isclose(event["time_s"], step / 120, abs_tol=1e-10) or
                event["player_position_m"] != state["player_position_m"] or
                event["player_yaw_deg"] != state["player_yaw_deg"] or
                event["objects"] != state["objects"] or
                not math.isfinite(event["render_s"]) or event["render_s"] < 0):
            raise ValueError(f"V2V frame timeline differs: {index}")
    if not math.isclose(timing["proxy_render"], sum(
            event["render_s"] for event in document["events"]), rel_tol=0, abs_tol=1e-6):
        raise ValueError("V2V render timing differs")
    _check_video(output / document["video"], 24, 1280, 704, len(steps))
    samples = [4 * index for index in range((len(steps) - 1) // 4 + 1)]
    expected_latent = 0
    previous_through = -1
    for span in document["spans"]:
        count = span.get("latent_count")
        indices = span.get("source_frame_indices")
        if (type(count) is not int or not 1 <= count <= 3 or
                span.get("latent_start") != expected_latent or
                indices != [4 * i for i in range(expected_latent, expected_latent + count)] or
                span.get("physics_frames_through") != indices[-1] or
                span["physics_frames_through"] <= previous_through or
                not isinstance(span.get("tensor_handoff_s"), (int, float)) or
                not math.isfinite(span["tensor_handoff_s"]) or
                span["tensor_handoff_s"] < 0):
            raise ValueError("V2V latent span differs")
        previous_through = span["physics_frames_through"]
        expected_latent += count
    if [index for span in document["spans"] for index in span["source_frame_indices"]] != samples:
        raise ValueError("V2V latent sample mapping differs")
    if not math.isclose(timing["tensor_handoff"], sum(
            span["tensor_handoff_s"] for span in document["spans"]), rel_tol=0, abs_tol=1e-6):
        raise ValueError("V2V handoff timing differs")
    return {"schema": SCHEMA, "status": "complete", "passed": True,
            "frames": len(steps), "model_video": document["video"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    for name in ("package", "physics", "proxy", "first_frame", "config", "output"):
        runner.add_argument(name, type=Path)
    runner.add_argument("--width", type=int, default=640)
    runner.add_argument("--prompt", default="")
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    for name in ("package", "physics", "proxy", "first_frame", "config"):
        checker.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    result = (run(args.package, args.physics, args.proxy, args.first_frame, args.config,
                  args.output, width=args.width, prompt=args.prompt)
              if args.command == "run" else check(
                  args.output, args.package, args.physics, args.proxy,
                  args.first_frame, args.config))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["status"] == "failed":
        parser.exit(2, "package V2V failed; see failure.json\n")


if __name__ == "__main__":
    main()
