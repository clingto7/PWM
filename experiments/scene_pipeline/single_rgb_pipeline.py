"""One single-RGB entrypoint from observation to package, physics, proxy and V2V.

Every scene uses the same stage contracts. Model construction may run on a GPU
machine; a saved scene package can also be passed directly to downstream CLIs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import package_physics, package_v2v, proxy_stage, single_scene_chain
from .action_timeline import validate_actions
from .contracts import sha256

SCHEMA = "pwm.single-rgb-pipeline.v1"


def _write(output: Path, document: dict) -> None:
    (output / "pipeline.json").write_text(json.dumps(
        document, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _inventory(output: Path) -> dict[str, str]:
    if output.is_symlink():
        raise ValueError("pipeline directory cannot be a symlink")
    files = {}
    for path in output.rglob("*"):
        if path.is_symlink():
            raise ValueError("pipeline contains a symlink")
        if path.is_file() and path != output / "pipeline.json":
            files[path.relative_to(output).as_posix()] = sha256(path)
    return files


def _prepare_rgb_input(source: Path, output: Path,
                       manifest_fov_degrees: float) -> tuple[Path, str | None]:
    """Adapt a bare image to the same checked RGB manifest used by every scene."""
    if source.is_dir():
        return source, None
    if source.is_symlink() or not source.is_file():
        raise ValueError("RGB source must be a regular image or manifest directory")
    if (isinstance(manifest_fov_degrees, bool) or
            not isinstance(manifest_fov_degrees, (int, float)) or
            not math.isfinite(manifest_fov_degrees) or
            not 20 <= manifest_fov_degrees <= 140):
        raise ValueError("manifest horizontal FOV must be 20..140 degrees")
    from PIL import Image, ImageOps

    folder = output / "input_rgb"
    folder.mkdir()
    image_path = folder / "image.png"
    with Image.open(source) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("single-RGB input cannot contain multiple frames")
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            raise ValueError("single-RGB input cannot contain transparency")
        image = ImageOps.exif_transpose(image)
        width, height = image.size
        if width < 32 or height < 32:
            raise ValueError("RGB source is smaller than 32 by 32")
        image.convert("RGB").save(image_path)
    manifest = {"schema": "pwm.rgb-observation.v1",
                "camera": {"format": "RGB24", "width": width, "height": height,
                           "fov_degrees": manifest_fov_degrees, "pose": "unknown"},
                "frames": [{"file": image_path.name, "sha256": sha256(image_path)}]}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2,
                                                    sort_keys=True) + "\n")
    return folder, sha256(source)


def _same_rgb_pixels(source: Path, adapted: Path) -> bool:
    from PIL import Image, ImageOps

    with Image.open(source) as original, Image.open(adapted) as converted:
        original_rgb = ImageOps.exif_transpose(original).convert("RGB")
        converted_rgb = converted.convert("RGB")
        return (original_rgb.size == converted_rgb.size and
                original_rgb.tobytes() == converted_rgb.tobytes())


def _stage_check(name: str, output: Path, package: Path, *, build_check,
                 replay: bool, physics_factory=None) -> dict:
    if name == "build":
        return build_check(output / "build")
    if name == "physics":
        if replay and physics_factory is None:
            backend = json.loads((output / "physics/trajectory.json").read_text())["backend"]
            if backend not in (package_physics.KinematicWorld.name,
                               package_physics.PyBulletWorld.name):
                raise ValueError("custom physics backend replay requires its backend_factory")
        return package_physics.check(output / "physics", package,
                                     backend_factory=physics_factory, replay=replay)
    if name in ("proxy24", "proxy30"):
        return proxy_stage.check(output / name, package, output / "physics")
    if name == "v2v":
        return package_v2v.check(output / "v2v", package, output / "physics",
                                 output / "proxy24")
    raise ValueError(f"unknown pipeline stage: {name}")


def _verify_claim(name: str, result: dict, output: Path, parameters: dict) -> None:
    if name == "build":
        chain = json.loads((output / "build/chain.json").read_text())
        if chain.get("device") != parameters["device"]:
            raise ValueError("pipeline build device differs")
    elif name == "physics":
        backend = json.loads((output / "physics/trajectory.json").read_text())["backend"]
        requested = parameters["physics_backend"]
        expected = {"kinematic": package_physics.KinematicWorld.name,
                    "pybullet": package_physics.PyBulletWorld.name}.get(requested, requested)
        if backend != expected:
            raise ValueError("pipeline physics backend differs")
    elif name in ("proxy24", "proxy30"):
        ledger = json.loads((output / name / "ledger.json").read_text())
        expected_fps = 24 if name == "proxy24" else 30
        if (result.get("fps") != expected_fps or ledger["fps"] != expected_fps or
                result.get("backend") != parameters["proxy_backend"] or
                ledger["width"] != parameters["proxy_width"]):
            raise ValueError(f"pipeline {name} frame rate or backend differs")
    elif name == "v2v" and result.get("frames") is None:
        raise ValueError("pipeline V2V frame count is missing")


def run(rgb_dir: Path, da3_weights: Path, sam_weights: Path,
        hunyuan_weights: Path, actions_path: Path, output: Path, *,
        device: str = "cuda", physics_backend: str = "pybullet",
        proxy_backend: str = "cuda", proxy_width: int = 640,
        also_30_fps: bool = True, edenlive_config: Path | None = None,
        prompt: str = "", profile_path: Path | None = None,
        manifest_fov_degrees: float = 90,
        build_runner=None, build_check=None, physics_factory=None) -> dict:
    if Path(rgb_dir).is_symlink():
        raise ValueError("RGB source cannot be a symlink")
    rgb_dir, da3_weights, sam_weights, hunyuan_weights, actions_path, output = (
        Path(path).resolve() for path in (
            rgb_dir, da3_weights, sam_weights, hunyuan_weights, actions_path, output))
    edenlive_config = Path(edenlive_config).resolve() if edenlive_config else None
    if output.exists() and any(output.iterdir()):
        raise ValueError("pipeline output must be empty")
    if (output == rgb_dir or rgb_dir in output.parents or
            output == actions_path.parent or actions_path in output.parents or
            any(output == weights or weights in output.parents for weights in
                (da3_weights, sam_weights, hunyuan_weights))):
        raise ValueError("pipeline output must be outside input directories")
    output.mkdir(parents=True, exist_ok=True)
    build_runner = build_runner or single_scene_chain.run
    build_check = build_check or single_scene_chain.check
    started = time.perf_counter()
    plan = ["build", "physics", "proxy24", *(["proxy30"] if also_30_fps else []),
            *(["v2v"] if edenlive_config else [])]
    document = {"schema": SCHEMA, "status": "running", "current_stage": "input",
                "plan": plan, "inputs": {"rgb_source": str(rgb_dir),
                "rgb_dir": str(rgb_dir),
                "da3_weights": str(da3_weights), "sam_weights": str(sam_weights),
                "hunyuan_weights": str(hunyuan_weights),
                "actions_path": str(actions_path),
                "edenlive_config": str(edenlive_config) if edenlive_config else None},
                "parameters": {"device": device,
                    "physics_backend": (getattr(physics_factory, "name", physics_backend)
                                        if physics_factory is not None else physics_backend),
                    "proxy_backend": proxy_backend, "proxy_width": proxy_width,
                    "also_30_fps": also_30_fps, "prompt": prompt,
                    "manifest_fov_degrees": manifest_fov_degrees if rgb_dir.is_file() else None,
                    "fit_profile": str(Path(profile_path).resolve()) if profile_path else None},
                "stages": {}, "failure": None}
    current = "input"
    failure_kind = "input"
    package = output / "build/scene_package/package"
    try:
        if (device not in ("cpu", "cuda") or
                physics_backend not in ("pybullet", "kinematic") or
                proxy_backend not in ("cuda", "cpu")):
            raise ValueError("unsupported pipeline backend")
        if edenlive_config is not None and proxy_backend != "cuda":
            raise ValueError("EdenLive requires CUDA proxy rendering")
        validate_actions(json.loads(actions_path.read_text()))
        rgb_dir, source_sha = _prepare_rgb_input(rgb_dir, output,
                                                 manifest_fov_degrees)
        document["inputs"]["rgb_dir"] = str(rgb_dir)
        if source_sha is not None:
            document["inputs"]["rgb_source_sha256"] = source_sha
        frame, manifest_sha = single_scene_chain._single_frame(rgb_dir)
        document["inputs"].update({"actions_sha256": sha256(actions_path),
            "rgb_frame": str(frame), "rgb_sha256": sha256(frame),
            "rgb_manifest_sha256": manifest_sha})
        for name in plan:
            current = name
            failure_kind = "run"
            document["current_stage"] = name
            _write(output, document)
            tick = time.perf_counter()
            if name == "build":
                result = build_runner(rgb_dir, da3_weights, sam_weights,
                    hunyuan_weights, output / "build", device,
                    profile_path=profile_path)
            elif name == "physics":
                factory = (physics_factory or (package_physics.KinematicWorld
                    if physics_backend == "kinematic" else package_physics.PyBulletWorld))
                result = package_physics.run(package, actions_path,
                                             output / "physics", backend_factory=factory)
            elif name in ("proxy24", "proxy30"):
                result = proxy_stage.run(package, output / "physics", output / name,
                    fps=24 if name == "proxy24" else 30,
                    width=proxy_width, backend=proxy_backend)
            else:
                result = package_v2v.run(package, output / "physics", output / "proxy24",
                    frame, edenlive_config, output / "v2v", width=proxy_width,
                    prompt=prompt)
            run_s = time.perf_counter() - tick
            failure_kind = "audit"
            audited = _stage_check(name, output, package, build_check=build_check,
                                   replay=name == "physics", physics_factory=physics_factory)
            check_s = time.perf_counter() - tick - run_s
            if audited["status"] != result["status"]:
                raise ValueError(f"pipeline {name} stage status differs from checker")
            if result["status"] != "complete":
                failure_kind = "stage_failed"
                reason = result.get("reason") or (result.get("failure") or {}).get("reason")
                raise ValueError(reason or f"{name} stage failed")
            _verify_claim(name, audited, output, document["parameters"])
            document["stages"][name] = {"status": "complete", "timing_s": {
                "run": run_s, "check": check_s, "total": time.perf_counter() - tick}}
        document["status"] = "complete"
        document["current_stage"] = "complete"
    except Exception as exc:
        document["status"] = "failed"
        document["current_stage"] = current
        document["stages"][current] = {"status": "failed"}
        document["failure"] = {"type": type(exc).__name__,
                               "reason": str(exc), "kind": failure_kind}
    finally:
        document["timing_s"] = {"total": time.perf_counter() - started}
        try:
            document["inventory"] = _inventory(output)
        except Exception as exc:
            document["status"] = "failed"
            document["current_stage"] = "inventory"
            document["failure"] = {"type": type(exc).__name__,
                                   "reason": str(exc), "kind": "inventory"}
            document["inventory"] = {}
        _write(output, document)
    return document


def check(output: Path, *, build_check=None, replay: bool = True,
          physics_factory=None) -> dict:
    """Audit the full completed prefix and all files without writing."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("pipeline directory cannot be a symlink")
    output = output.resolve()
    document = json.loads((output / "pipeline.json").read_text())
    if document.get("schema") != SCHEMA or document.get("status") not in ("complete", "failed"):
        raise ValueError("invalid pipeline schema or status")
    if _inventory(output) != document.get("inventory"):
        raise ValueError("pipeline file inventory differs")
    total = document.get("timing_s", {}).get("total")
    if (isinstance(total, bool) or not isinstance(total, (int, float)) or
            not math.isfinite(total) or total < 0):
        raise ValueError("pipeline total timing differs")
    plan = document.get("plan")
    if (not isinstance(plan, list) or not plan or
            plan != ["build", "physics", "proxy24",
                     *(["proxy30"] if document["parameters"]["also_30_fps"] else []),
                     *(["v2v"] if document["inputs"]["edenlive_config"] else [])]):
        raise ValueError("pipeline stage plan differs")
    inputs = document["inputs"]
    if "rgb_source_sha256" in inputs:
        source = Path(inputs["rgb_source"])
        if (sha256(source) != inputs["rgb_source_sha256"] or
                not _same_rgb_pixels(source, Path(inputs["rgb_frame"]))):
            raise ValueError("pipeline original RGB source differs")
        manifest = json.loads((Path(inputs["rgb_dir"]) / "manifest.json").read_text())
        if (Path(inputs["rgb_dir"]) != output / "input_rgb" or
                manifest["camera"]["fov_degrees"] != document["parameters"]["manifest_fov_degrees"]):
            raise ValueError("pipeline RGB input adaptation differs")
    if "actions_sha256" in inputs and sha256(Path(inputs["actions_path"])) != inputs["actions_sha256"]:
        raise ValueError("pipeline action input changed")
    if "rgb_sha256" in inputs and sha256(Path(inputs["rgb_frame"])) != inputs["rgb_sha256"]:
        raise ValueError("pipeline RGB input changed")
    if "rgb_manifest_sha256" in inputs:
        _, manifest_hash = single_scene_chain._single_frame(Path(inputs["rgb_dir"]))
        if manifest_hash != inputs["rgb_manifest_sha256"]:
            raise ValueError("pipeline RGB manifest changed")
    package = output / "build/scene_package/package"
    build_check = build_check or single_scene_chain.check
    completed = []
    for name in plan:
        row = document["stages"].get(name)
        if row is None or row.get("status") != "complete":
            break
        result = _stage_check(name, output, package, build_check=build_check,
                              replay=replay, physics_factory=physics_factory)
        if result["status"] != "complete":
            raise ValueError(f"pipeline completed stage is failed: {name}")
        _verify_claim(name, result, output, document["parameters"])
        timing = row.get("timing_s")
        if (not isinstance(timing, dict) or set(timing) != {"run", "check", "total"} or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) or v < 0
                    for v in timing.values()) or
                timing["total"] < max(timing["run"], timing["check"])):
            raise ValueError(f"pipeline {name} timing differs")
        completed.append(name)
    if set(completed) != {name for name, row in document["stages"].items()
                          if row.get("status") == "complete"}:
        raise ValueError("pipeline stages are not a completed prefix")
    if document["status"] == "complete":
        if completed != plan or document["current_stage"] != "complete" or document["failure"] is not None:
            raise ValueError("completed pipeline lacks stages")
    else:
        failed = document["current_stage"]
        failure_kind = document.get("failure", {}).get("kind")
        if (failed not in ("input", *plan, "inventory") or
                not document.get("failure", {}).get("reason") or
                failure_kind not in ("input", "run", "audit", "stage_failed", "inventory") or
                (failed in plan and document["stages"].get(failed) != {"status": "failed"})):
            raise ValueError("pipeline failure state differs")
        if failure_kind == "stage_failed":
            result = _stage_check(failed, output, package, build_check=build_check,
                                  replay=False, physics_factory=physics_factory)
            if result["status"] != "failed":
                raise ValueError("pipeline failed stage differs")
        elif failure_kind == "audit":
            try:
                result = _stage_check(failed, output, package,
                                      build_check=build_check, replay=False,
                                      physics_factory=physics_factory)
            except Exception:
                pass
            else:
                if result["status"] == "complete":
                    raise ValueError("pipeline audit failure no longer reproduces")
    return {"schema": SCHEMA, "status": document["status"],
            "completed_stages": completed, "passed": True,
            "failure": document["failure"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    for name in ("rgb_input", "da3_weights", "sam_weights", "hunyuan_weights",
                 "actions", "output"):
        runner.add_argument(name, type=Path)
    runner.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    runner.add_argument("--physics-backend", choices=("pybullet", "kinematic"), default="pybullet")
    runner.add_argument("--proxy-backend", choices=("cuda", "cpu"), default="cuda")
    runner.add_argument("--proxy-width", type=int, default=640)
    runner.add_argument("--without-30-fps", action="store_true")
    runner.add_argument("--edenlive-config", type=Path)
    runner.add_argument("--prompt", default="")
    runner.add_argument("--fit-profile", type=Path)
    runner.add_argument("--manifest-fov-degrees", type=float, default=90,
                        help="declared input FOV; DA3 estimates reconstruction intrinsics separately")
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    checker.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args()
    result = (run(args.rgb_input, args.da3_weights, args.sam_weights,
                  args.hunyuan_weights, args.actions, args.output, device=args.device,
                  physics_backend=args.physics_backend, proxy_backend=args.proxy_backend,
                  proxy_width=args.proxy_width, also_30_fps=not args.without_30_fps,
                  edenlive_config=args.edenlive_config, prompt=args.prompt,
                  profile_path=args.fit_profile,
                  manifest_fov_degrees=args.manifest_fov_degrees) if args.command == "run"
              else check(args.output, replay=not args.integrity_only))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["status"] == "failed":
        parser.exit(2, "single-RGB pipeline failed; see pipeline.json\n")


if __name__ == "__main__":
    main()
