"""Engine-neutral, versioned artifacts shared by reconstruction, physics and proxy stages.

All paths in a scene package are relative to its root. The package can be
loaded without model weights, source observations, or a PyBullet state file.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path, PurePosixPath

SCENE_SCHEMA = "pwm.scene-package.v1"
STAGE_SCHEMA = "pwm.stage-record.v1"
STAGES = ("observation", "reconstruction", "scene_package", "actions_physics", "proxy", "v2v")
EVIDENCE = {"observed", "inferred"}
SURFACE_CLASSES = {"floor", "wall", "ceiling", "other_structure"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"invalid artifact path: {name!r}")
    pure = PurePosixPath(name)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"artifact path escapes package: {name!r}")
    return Path(*pure.parts)


def _file(root: Path, name: str) -> Path:
    relative = _relative(name)
    path = root / relative
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink in artifact path: {name}")
    if not path.is_file():
        raise ValueError(f"missing artifact: {name}")
    return path


def _finite(values: object, size: int, label: str) -> None:
    if (not isinstance(values, list) or len(values) != size or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)):
        raise ValueError(f"invalid {label}")


def _mesh_ref(value: object, assets: set[str], label: str) -> None:
    if not isinstance(value, str) or value not in assets:
        raise ValueError(f"{label} must reference a packaged asset")


def validate_scene(scene: dict, assets: set[str]) -> None:
    if not isinstance(scene, dict) or scene.get("schema") != SCENE_SCHEMA:
        raise ValueError("unsupported scene package schema")
    if scene.get("coordinates") != {"x": "right", "y": "up", "z": "forward", "unit": "meter"}:
        raise ValueError("unsupported coordinate convention")
    camera = scene.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("missing camera")
    _finite(camera.get("position_m"), 3, "camera position")
    _finite(camera.get("orientation_xyzw"), 4, "camera orientation")
    if abs(sum(v * v for v in camera["orientation_xyzw"]) - 1) > 1e-3:
        raise ValueError("camera orientation must be unit length")
    _finite(camera.get("intrinsics_fx_fy_cx_cy"), 4, "camera intrinsics")
    if min(camera["intrinsics_fx_fy_cx_cy"][:2]) <= 0:
        raise ValueError("camera focal length must be positive")
    size = camera.get("image_size_wh")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("invalid camera image size")
    player = scene.get("initial_player")
    if not isinstance(player, dict):
        raise ValueError("missing initial player state")
    _finite(player.get("position_m"), 3, "player position")
    _finite(player.get("orientation_xyzw"), 4, "player orientation")
    if abs(sum(v * v for v in player["orientation_xyzw"]) - 1) > 1e-3:
        raise ValueError("player orientation must be unit length")
    if not isinstance(scene.get("interaction"), dict):
        raise ValueError("missing interaction extent")
    _mesh_ref(scene["interaction"].get("boundary_mesh"), assets, "interaction boundary")
    unknown_mesh = scene["interaction"].get("unknown_region_mesh")
    if unknown_mesh is not None:
        _mesh_ref(unknown_mesh, assets, "unknown region")
    unknown_color = scene["interaction"].get("unknown_color_rgb")
    if (not isinstance(unknown_color, list) or len(unknown_color) != 3 or
            any(type(value) is not int or not 0 <= value <= 255 for value in unknown_color)):
        raise ValueError("unknown region needs a distinct background color")
    observation_hash = scene.get("observation_sha256")
    if not isinstance(observation_hash, str) or len(observation_hash) != 64 or any(
        digit not in "0123456789abcdef" for digit in observation_hash
    ):
        raise ValueError("missing observation lineage")
    surfaces = scene.get("surfaces")
    surface_candidates = scene.get("surface_candidates", [])
    objects = scene.get("objects")
    if not isinstance(surfaces, list) or not isinstance(surface_candidates, list) or not isinstance(objects, list):
        raise ValueError("scene requires surface, candidate, and object lists")
    seen = set()
    colors_by_class = {}
    object_colors = set()
    for surface in surfaces:
        if not isinstance(surface, dict) or surface.get("class") not in SURFACE_CLASSES:
            raise ValueError("invalid structural surface")
        _entity(surface, assets, seen, observation_hash)
        color = tuple(surface["category_color_rgb"])
        category = surface["class"]
        if category in colors_by_class and colors_by_class[category] != color:
            raise ValueError("one structural class must use one proxy color")
        colors_by_class[category] = color
        if surface.get("fixed") is not True:
            raise ValueError("structural surface must be fixed")
    for candidate in surface_candidates:
        if (not isinstance(candidate, dict) or candidate.get("class_guess") not in ("wall", "ceiling") or
                candidate.get("classification_status") != "candidate" or
                candidate.get("collision_mesh") is not None or candidate.get("fixed") is not False):
            raise ValueError("unverified structural patch cannot enter fixed collision")
        candidate_id = candidate.get("id")
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in seen:
            raise ValueError("surface candidate ID must be unique")
        seen.add(candidate_id)
        _mesh_ref(candidate.get("visual_mesh"), assets, "candidate visual mesh")
        evidence = candidate.get("evidence")
        if (not isinstance(evidence, list) or not evidence or
                any(not isinstance(item, dict) or item.get("kind") != "observed" or
                    item.get("mesh") != candidate["visual_mesh"] or
                    item.get("observation_sha256") != observation_hash for item in evidence)):
            raise ValueError("candidate requires source-bound observed geometry")
        candidate_color = candidate.get("category_color_rgb")
        if candidate_color is not None:
            if (not isinstance(candidate_color, list) or len(candidate_color) != 3 or
                    any(type(value) is not int or not 0 <= value <= 255
                        for value in candidate_color)):
                raise ValueError("invalid candidate category color")
            category = candidate["class_guess"]
            color = tuple(candidate_color)
            if category in colors_by_class and colors_by_class[category] != color:
                raise ValueError("one structural class must use one proxy color")
            colors_by_class[category] = color
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("class") != "object":
            raise ValueError("invalid independent object")
        _entity(obj, assets, seen, observation_hash, require_mesh=False)
        color = tuple(obj["category_color_rgb"])
        if color in object_colors:
            raise ValueError("proxy colors must distinguish objects")
        object_colors.add(color)
        if obj.get("state") not in ("candidate", "verified_movable", "fixed"):
            raise ValueError("invalid object state")
        if obj.get("visual_mesh") is not None and obj.get("mesh_space") != "entity_local":
            raise ValueError("object visual mesh must use entity-local coordinates")
        if obj["state"] == "fixed" and (not obj.get("visual_mesh") or not obj.get("collision_mesh") or not obj["evidence"]):
            raise ValueError("fixed object requires complete geometry evidence")
        if obj["state"] == "candidate" and (not obj.get("visual_mesh") or not obj.get("collision_mesh")):
            if not isinstance(obj.get("failure_reason"), str) or not obj["failure_reason"]:
                raise ValueError("incomplete candidate requires a failure reason")
        _finite(obj.get("position_m"), 3, "object position")
        _finite(obj.get("orientation_xyzw"), 4, "object orientation")
        if abs(sum(v * v for v in obj["orientation_xyzw"]) - 1) > 1e-3:
            raise ValueError("object orientation must be unit length")
        if obj["state"] == "verified_movable":
            if not obj.get("visual_mesh") or not obj.get("collision_mesh"):
                raise ValueError("movable object requires visual and collision geometry")
            fit = obj.get("fit")
            if not isinstance(fit, dict) or fit.get("passed") is not True or fit.get("orientation_checked") is not True:
                raise ValueError("movable object lacks verified fit")
            for key in ("silhouette_iou", "depth_mae_m", "support_gap_m"):
                value = fit.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"missing fit measurement: {key}")
            if not 0 <= fit["silhouette_iou"] <= 1 or fit["depth_mae_m"] < 0:
                raise ValueError("invalid fit measurement")
            _mesh_ref(fit.get("diagnostics"), assets, "fit diagnostics")
            mass = obj.get("mass_kg")
            if isinstance(mass, bool) or not isinstance(mass, (int, float)) or not math.isfinite(mass) or mass <= 0:
                raise ValueError("movable object requires positive mass")
    if not any(surface["class"] == "floor" for surface in surfaces):
        raise ValueError("scene requires a supported floor")
    if len(set(colors_by_class.values())) != len(colors_by_class) or object_colors & set(colors_by_class.values()):
        raise ValueError("proxy colors must distinguish classes and objects")
    if tuple(unknown_color) in object_colors or tuple(unknown_color) in colors_by_class.values():
        raise ValueError("unknown region color must differ from built geometry")


def _entity(entity: dict, assets: set[str], seen: set[str], observation_hash: str,
            *, require_mesh: bool = True) -> None:
    entity_id = entity.get("id")
    if not isinstance(entity_id, str) or not entity_id or entity_id in seen:
        raise ValueError("entity IDs must be unique nonempty strings")
    seen.add(entity_id)
    for key in ("visual_mesh", "collision_mesh"):
        if entity.get(key) is not None or require_mesh:
            _mesh_ref(entity.get(key), assets, key)
    if entity.get("visual_mesh") is not None and entity.get("visual_mesh") == entity.get("collision_mesh"):
        raise ValueError("visual and collision geometry must be separate assets")
    evidence = entity.get("evidence")
    if not isinstance(evidence, list) or (require_mesh and not evidence):
        raise ValueError("entity requires geometry evidence")
    for region in evidence:
        if not isinstance(region, dict) or region.get("kind") not in EVIDENCE:
            raise ValueError("invalid geometry evidence")
        _mesh_ref(region.get("mesh"), assets, "evidence mesh")
        if region.get("observation_sha256") != observation_hash:
            raise ValueError("geometry evidence has no source lineage")
        if region["kind"] == "inferred" and not region.get("method"):
            raise ValueError("inferred geometry requires a method")
    if not isinstance(entity.get("category_color_rgb"), list):
        raise ValueError("missing proxy category color")
    color = entity["category_color_rgb"]
    if len(color) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in color):
        raise ValueError("invalid proxy category color")


def create_scene_package(root: Path, scene: dict, sources: dict[str, Path]) -> Path:
    """Copy declared meshes and write a verified portable package manifest."""
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("scene package output must be empty")
    validate_scene(scene, set(sources))
    for name, source in sources.items():
        _relative(name)
        if name in ("scene.json", "manifest.json"):
            raise ValueError("asset name conflicts with package metadata")
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"missing or symlinked source asset: {name}")
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as staging_name:
        staging = Path(staging_name)
        copied = {}
        for name, source in sources.items():
            target = staging / _relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(source), target)
            copied[name] = sha256(target)
        (staging / "scene.json").write_text(json.dumps(scene, indent=2, sort_keys=True) + "\n")
        manifest = {"schema": SCENE_SCHEMA, "scene_sha256": sha256(staging / "scene.json"),
                    "assets": copied}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        load_scene_package(staging)
        staging.replace(root)
    load_scene_package(root)
    return root


def load_scene_package(root: Path) -> dict:
    """Validate file integrity and semantics without any model or engine import."""
    root = Path(root).resolve()
    manifest = json.loads(_file(root, "manifest.json").read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != SCENE_SCHEMA:
        raise ValueError("unsupported scene manifest")
    assets = manifest.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise ValueError("scene manifest has no assets")
    for name, expected in {"scene.json": manifest.get("scene_sha256"), **assets}.items():
        if not isinstance(expected, str) or len(expected) != 64 or sha256(_file(root, name)) != expected:
            raise ValueError(f"artifact hash mismatch: {name}")
    scene = json.loads(_file(root, "scene.json").read_text())
    validate_scene(scene, set(assets))
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("scene package contains a symlink")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != {"manifest.json", "scene.json", *assets}:
        raise ValueError("unexpected scene package files")
    return scene


def record_stage(root: Path, stage: str, inputs: list[str], outputs: list[str], *,
                 implementation: str, version: str, parameters: dict,
                 timing_s: dict[str, float], status: str = "complete", failure: str | None = None) -> dict:
    """Bind a stage's exact files, implementation, outcome and disjoint timing buckets."""
    root = Path(root).resolve()
    if stage not in STAGES or status not in ("complete", "failed"):
        raise ValueError("unsupported stage or status")
    if status == "complete" and (not outputs or failure is not None):
        raise ValueError("completed stage requires outputs and no failure")
    if status == "failed" and not failure:
        raise ValueError("failed stage requires a reason")
    if not implementation or not version or not isinstance(parameters, dict):
        raise ValueError("missing stage implementation identity")
    if not isinstance(timing_s, dict) or not timing_s or any(
        not isinstance(k, str) or not k or isinstance(v, bool) or
        not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
        for k, v in timing_s.items()
    ):
        raise ValueError("invalid stage timing")
    files = lambda names: {name: sha256(_file(root, name)) for name in names}
    record = {"schema": STAGE_SCHEMA, "stage": stage, "status": status,
              "implementation": implementation, "version": version,
              "parameters": parameters, "inputs": files(inputs), "outputs": files(outputs),
              "timing_s": timing_s, "failure": failure}
    target = root / "stages" / f"{stage}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def check_stage(root: Path, stage: str) -> dict:
    root = Path(root).resolve()
    if stage not in STAGES:
        raise ValueError("unsupported stage")
    record = json.loads(_file(root, f"stages/{stage}.json").read_text())
    if record.get("schema") != STAGE_SCHEMA or record.get("stage") != stage:
        raise ValueError("unsupported stage record")
    for field in ("inputs", "outputs"):
        if not isinstance(record.get(field), dict):
            raise ValueError(f"invalid stage {field}")
        for name, expected in record[field].items():
            if sha256(_file(root, name)) != expected:
                raise ValueError(f"{stage} {field} hash mismatch: {name}")
    if record.get("status") == "complete" and not record["outputs"]:
        raise ValueError("completed stage has no outputs")
    if record.get("status") == "failed" and not record.get("failure"):
        raise ValueError("failed stage has no reason")
    if record.get("status") not in ("complete", "failed"):
        raise ValueError("invalid stage status")
    if not record.get("implementation") or not record.get("version") or not isinstance(record.get("parameters"), dict):
        raise ValueError("missing stage implementation identity")
    timing = record.get("timing_s")
    if not isinstance(timing, dict) or not timing or any(
        not isinstance(k, str) or not k or isinstance(v, bool) or
        not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
        for k, v in timing.items()
    ):
        raise ValueError("invalid stage timing")
    return record
