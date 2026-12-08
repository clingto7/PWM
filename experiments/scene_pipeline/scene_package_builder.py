"""Build a portable, conservative scene package from checked single-image stages.

Only observed floor and bounded near-camera floor completion enter the fixed
interaction geometry. Wall and ceiling depth patches remain visual candidates.
Object extent boxes remain candidates until independent mesh fitting succeeds.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .contracts import (
    SCENE_SCHEMA, check_stage, create_scene_package, load_scene_package,
    record_stage, sha256,
)
from .structural_surfaces import check_run as check_structural_run, write_obj

SCHEMA = "pwm.structural-scene-build.v1"
FLOOR_COLOR = [75, 135, 80]
WALL_COLOR = [165, 105, 75]
CEILING_COLOR = [105, 125, 165]
UNKNOWN_COLOR = [10, 10, 18]


def _revision() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
        text=True, stderr=subprocess.DEVNULL).strip()


def _available_source_hashes(da3_dir: Path, completion_dir: Path,
                             structural_dir: Path,
                             object_mesh_dir: Path | None = None) -> dict[str, str]:
    values = {}
    paths = [("da3_run_sha256", da3_dir / "run.json"),
             ("da3_prediction_sha256", da3_dir / "prediction.npz"),
             ("completion_run_sha256", completion_dir / "run.json"),
             ("structural_surfaces_sha256", structural_dir / "surfaces.json")]
    if object_mesh_dir is not None:
        paths.append(("object_mesh_stage_sha256", object_mesh_dir / "stage.json"))
    for name, path in paths:
        if path.is_file():
            values[name] = sha256(path)
    return values


def _floor_basis(plane: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coefficients = np.asarray(plane, dtype=np.float64)
    if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
        raise ValueError("invalid completion floor plane")
    length = np.linalg.norm(coefficients[:3])
    if length <= 0 or coefficients[1] / length < 0.9:
        raise ValueError("interaction floor needs a measured upward plane")
    normal = coefficients[:3] / length
    origin = -coefficients[3] / length * normal
    axis_x = np.array([1.0, 0.0, 0.0])
    axis_x -= normal * float(axis_x @ normal)
    axis_x /= np.linalg.norm(axis_x)
    axis_z = np.cross(axis_x, normal)
    axis_z /= np.linalg.norm(axis_z)
    return origin, axis_x, axis_z


def _grid_mesh(cells: set[tuple[int, int]], plane: list[float], cell_m: float,
               *, merge_rows: bool) -> tuple[np.ndarray, np.ndarray]:
    if not cells or not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("floor collision needs finite occupied cells and cell size")
    origin, axis_x, axis_z = _floor_basis(plane)
    strips = []
    if merge_rows:
        for z in sorted({z for _, z in cells}):
            xs = sorted(x for x, row in cells if row == z)
            start = previous = xs[0]
            for x in xs[1:]:
                if x != previous + 1:
                    strips.append((start, previous + 1, z, z + 1))
                    start = x
                previous = x
            strips.append((start, previous + 1, z, z + 1))
    else:
        strips = [(x, x + 1, z, z + 1) for x, z in sorted(cells)]
    vertices = []
    faces = []
    for x0, x1, z0, z1 in strips:
        base = len(vertices)
        for x, z in ((x0, z0), (x0, z1), (x1, z0), (x1, z1)):
            vertices.append(origin + axis_x * (x * cell_m) + axis_z * (z * cell_m))
        faces.extend(((base, base + 1, base + 2),
                      (base + 2, base + 1, base + 3)))
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _boundary_mesh(cells: set[tuple[int, int]], plane: list[float], cell_m: float,
                   *, height_m: float = 2.2, thickness_m: float = 0.05
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Make closed, thin boxes on all exposed trusted-floor cell edges."""
    origin, axis_x, axis_z = _floor_basis(plane)
    normal = np.cross(axis_z, axis_x)
    vertices = []
    faces = []
    for x, z in sorted(cells):
        for dx, dz, center_x, center_z, length_x, length_z in (
            (-1, 0, x, z + .5, thickness_m, cell_m),
            (1, 0, x + 1, z + .5, thickness_m, cell_m),
            (0, -1, x + .5, z, cell_m, thickness_m),
            (0, 1, x + .5, z + 1, cell_m, thickness_m),
        ):
            if (x + dx, z + dz) in cells:
                continue
            center = origin + axis_x * (center_x * cell_m) + axis_z * (center_z * cell_m)
            half_x, half_z = length_x / 2, length_z / 2
            base = len(vertices)
            for height in (0.0, height_m):
                for sx, sz in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    vertices.append(center + axis_x * (sx * half_x) + axis_z * (sz * half_z)
                                    + normal * height)
            faces.extend(tuple(base + index for index in reversed(triangle)) for triangle in (
                (0, 1, 2), (2, 1, 3), (4, 6, 5), (6, 7, 5),
                (0, 4, 1), (1, 4, 5), (2, 3, 6), (3, 7, 6),
                (0, 2, 4), (2, 6, 4), (1, 5, 3), (3, 5, 7)))
    if not faces:
        raise ValueError("trusted interaction cells have no boundary")
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _localize_obj(source: Path, target: Path, center: list[float]) -> None:
    """Translate an authenticated world-space extent box into entity-local OBJ."""
    center_array = np.asarray(center, dtype=np.float64)
    if center_array.shape != (3,) or not np.isfinite(center_array).all():
        raise ValueError("invalid object candidate center")
    lines = []
    coordinates = []
    faces = 0
    for line in source.read_text().splitlines():
        if line.startswith("v "):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError("object candidate OBJ has unsupported vertices")
            world = np.asarray([float(value) for value in parts[1:]], dtype=np.float64)
            if not np.isfinite(world).all():
                raise ValueError("object candidate OBJ has non-finite vertices")
            local = world - center_array
            coordinates.append(local)
            lines.append(f"v {local[0]:.8g} {local[1]:.8g} {local[2]:.8g}")
        else:
            if line.startswith("f "):
                faces += 1
            lines.append(line)
    if not coordinates or not faces:
        raise ValueError("object candidate OBJ has no mesh")
    bounds = np.asarray(coordinates).min(axis=0), np.asarray(coordinates).max(axis=0)
    if np.max(np.abs((bounds[0] + bounds[1]) / 2)) > 1e-3:
        raise ValueError("object candidate mesh and recorded center disagree")
    target.write_text("\n".join(lines) + "\n")


def _cells(values: object, label: str) -> set[tuple[int, int]]:
    if not isinstance(values, list):
        raise ValueError(f"missing {label} cells")
    cells = set()
    for row in values:
        if not isinstance(row, list) or len(row) != 2 or any(type(value) is not int for value in row):
            raise ValueError(f"invalid {label} cell")
        cells.add(tuple(row))
    return cells


def _inputs(da3_dir: Path, completion_dir: Path, structural_dir: Path) -> tuple[dict, dict, dict, dict]:
    from experiments.indoor_static import da3_observation, da3_single_completion
    from experiments.indoor_static.da3_geometry import load_prediction

    structural = check_structural_run(structural_dir, da3_dir, completion_dir)
    if structural["status"] != "complete":
        raise ValueError("completed structural surface stage required")
    da3_record = da3_observation.check(da3_dir)
    da3_single_completion.check(completion_dir)
    completion = json.loads((completion_dir / "scene.json").read_text())
    prediction = load_prediction(da3_dir / "prediction.npz")
    if len(prediction.depth) != 1:
        raise ValueError("single-image package requires one DA3 frame")
    if structural["observation_sha256"] != da3_record["input"]["frames"][0]["sha256"]:
        raise ValueError("structure and observation refer to different images")
    return structural, completion, da3_record, prediction


def _build(da3_dir: Path, completion_dir: Path, structural_dir: Path,
           output: Path, *, object_mesh_dir: Path | None = None,
           check_inputs: bool = True) -> tuple[dict, dict]:
    started = time.perf_counter()
    if check_inputs:
        structural, completed, da3_record, prediction = _inputs(da3_dir, completion_dir, structural_dir)
        object_stage = None
        if object_mesh_dir is not None:
            from . import object_mesh_stage
            object_stage = object_mesh_stage.check(object_mesh_dir)
            if (object_stage["source"]["da3_run_sha256"] != sha256(da3_dir / "run.json") or
                    object_stage["source"]["completion_run_sha256"] != sha256(completion_dir / "run.json")):
                raise ValueError("object meshes refer to another observation or completion")
    else:
        raise ValueError("unchecked source artifacts are not supported")
    input_s = time.perf_counter() - started
    floor = completed["floor"]
    observed = _cells(floor["observed_cells_xz"], "observed floor")
    near = _cells(floor["near_camera_inferred_cells_xz"], "near-camera inferred floor")
    occluded = _cells(floor["object_occlusion_inferred_cells_xz"], "object-only inferred floor")
    if not observed or observed & near or (0, 0) not in observed | near:
        raise ValueError("player start needs bounded floor support without overlapping evidence")
    trusted = observed | near
    plane = floor["plane"]
    cell_m = float(floor["cell_size_m"])
    eye_floor_y = -float(plane[3]) / float(plane[1])
    object_index = json.loads((completion_dir / "objects.json").read_text())["objects"]
    mesh_reports = ({entry["object_id"]: json.loads((object_mesh_dir / entry["report"]).read_text())
                     for entry in object_stage["objects"]} if object_stage is not None else {})
    if object_stage is not None and set(mesh_reports) != {entry["object_id"] for entry in object_index}:
        raise ValueError("object mesh stage and completion objects differ")
    sources = {"meshes/floor_observed_visual.obj": structural_dir / structural["surfaces"]["floor"]["mesh"]}
    generated = output / "generated"
    generated.mkdir(parents=True)
    def save_grid(name: str, cells: set[tuple[int, int]], merge_rows: bool) -> str:
        path = generated / name
        write_obj(path, *_grid_mesh(cells, plane, cell_m, merge_rows=merge_rows))
        asset = f"meshes/{name}"
        sources[asset] = path
        return asset
    observed_collision = save_grid("floor_observed_collision.obj", observed, True)
    near_visual = near_collision = None
    if near:
        near_visual = save_grid("floor_inferred_visual.obj", near, False)
        near_collision = save_grid("floor_inferred_collision.obj", near, True)
    boundary_path = generated / "interaction_boundary.obj"
    write_obj(boundary_path, *_boundary_mesh(trusted, plane, cell_m))
    sources["meshes/interaction_boundary.obj"] = boundary_path
    observation_hash = structural["observation_sha256"]
    surfaces = [{"id": "floor-observed", "class": "floor", "fixed": True,
                 "visual_mesh": "meshes/floor_observed_visual.obj",
                 "collision_mesh": observed_collision, "category_color_rgb": FLOOR_COLOR,
                 "evidence": [{"kind": "observed", "mesh": "meshes/floor_observed_visual.obj",
                               "observation_sha256": observation_hash}]}]
    if near:
        surfaces.append({"id": "floor-inferred-near-camera", "class": "floor", "fixed": True,
                         "visual_mesh": near_visual, "collision_mesh": near_collision,
                         "category_color_rgb": FLOOR_COLOR,
                         "evidence": [{"kind": "inferred", "mesh": near_visual,
                                       "observation_sha256": observation_hash,
                                       "method": "bounded near-camera planar completion"}]})
    candidates = []
    for label in ("wall", "ceiling"):
        if label not in structural["surfaces"]:
            continue
        asset = f"meshes/{label}_candidate.obj"
        sources[asset] = structural_dir / structural["surfaces"][label]["mesh"]
        candidates.append({"id": f"{label}-candidate-0", "class_guess": label,
                           "classification_status": "candidate", "fixed": False,
                           "visual_mesh": asset, "collision_mesh": None,
                           "category_color_rgb": WALL_COLOR if label == "wall" else CEILING_COLOR,
                           "evidence": [{"kind": "observed", "mesh": asset,
                                         "observation_sha256": observation_hash}]})
    objects = []
    for index, entry in enumerate(object_index):
        record_path = completion_dir / entry["record"]
        record = json.loads(record_path.read_text())
        if record["object_id"] != entry["object_id"]:
            raise ValueError("object index and record disagree")
        diagnostic = f"diagnostics/{entry['object_id']}.json"
        mesh_report = mesh_reports.get(entry["object_id"])
        verified = (mesh_report is not None and mesh_report["status"] == "fit_and_hull_verified"
                    and object_stage["model_implementation"] == "hunyuan3d-2.1-shape-only")
        if verified:
            asset = f"meshes/{entry['object_id']}_visual.obj"
            collision = f"meshes/{entry['object_id']}_collision.obj"
            sources[asset] = object_mesh_dir / entry["object_id"] / "visual_local.obj"
            sources[collision] = object_mesh_dir / entry["object_id"] / "collision_local.obj"
            sources[diagnostic] = object_mesh_dir / entry["object_id"] / "report.json"
            measurement = mesh_report["evaluation"]["fit"]["best"]
            mass = max(.01, 180.0 * mesh_report["geometry"]["hull_volume_m3"])
            objects.append({"id": entry["object_id"], "class": "object",
                            "state": "verified_movable", "position_m": mesh_report["placement"]["center_world_m"],
                            "orientation_xyzw": [0, 0, 0, 1],
                            "visual_mesh": asset, "collision_mesh": collision,
                            "mesh_space": "entity_local", "mass_kg": mass,
                            "category_color_rgb": [220, (50 + 61 * index) % 180,
                                                   (30 + 97 * index) % 180],
                            "diagnostics": diagnostic,
                            "fit": {"passed": True, "orientation_checked": True,
                                    "silhouette_iou": measurement["silhouette_iou"],
                                    "depth_mae_m": measurement["depth_mae_m"],
                                    "support_gap_m": measurement["support_gap_m"],
                                    "diagnostics": diagnostic},
                            "evidence": [{"kind": "inferred", "mesh": asset,
                                          "observation_sha256": observation_hash,
                                          "method": "Hunyuan3D 2.1 shape-only, calibrated view fit and selected decimation"}]})
        else:
            asset = f"meshes/{entry['object_id']}_extent_candidate.obj"
            local_mesh = generated / f"{entry['object_id']}_local.obj"
            _localize_obj(completion_dir / entry["mesh"], local_mesh,
                          record["proxy"]["center_world_m"])
            sources[asset] = local_mesh
            sources[diagnostic] = (object_mesh_dir / entry["object_id"] / "report.json"
                                   if mesh_report is not None else record_path)
            reason = ((mesh_report.get("failure_reason") or "shape, pose, and collision hull unverified")
                      if mesh_report is not None else "shape, pose, and collision hull unverified")
            if mesh_report is not None and object_stage["model_implementation"] != "hunyuan3d-2.1-shape-only":
                reason = "injected model provider is fixture evidence only"
            objects.append({"id": entry["object_id"], "class": "object",
                            "state": "candidate", "failure_reason": reason,
                            "position_m": record["proxy"]["center_world_m"],
                            "orientation_xyzw": [0, 0, 0, 1],
                            "visual_mesh": asset, "collision_mesh": None,
                            "mesh_space": "entity_local",
                            "category_color_rgb": [220, (50 + 61 * index) % 180,
                                                   (30 + 97 * index) % 180],
                            "diagnostics": diagnostic,
                            "evidence": [{"kind": "inferred", "mesh": asset,
                                          "observation_sha256": observation_hash,
                                          "method": "SAM mask and DA3 depth extent prior"}]})
    image = prediction.depth[0]
    k = prediction.intrinsics[0]
    scene = {"schema": SCENE_SCHEMA, "observation_sha256": observation_hash,
             "coordinates": {"x": "right", "y": "up", "z": "forward", "unit": "meter"},
             "camera": {"position_m": [0, 0, 0], "orientation_xyzw": [0, 0, 0, 1],
                        "intrinsics_fx_fy_cx_cy": [float(k[0, 0]), float(k[1, 1]),
                                                   float(k[0, 2]), float(k[1, 2])],
                        "image_size_wh": [int(image.shape[1]), int(image.shape[0])]},
             "initial_player": {"position_m": [0, eye_floor_y + 0.9, 0],
                                "orientation_xyzw": [0, 0, 0, 1],
                                "height_m": 1.8, "radius_m": 0.25,
                                "eye_offset_m": 0.7,
                                "status": "nominal_proxy"},
             "interaction": {"boundary_mesh": "meshes/interaction_boundary.obj",
                             "unknown_color_rgb": UNKNOWN_COLOR,
                             "cell_size_m": cell_m,
                             "trusted_cells_xz": [list(cell) for cell in sorted(trusted)],
                             "observed_cell_count": len(observed),
                             "near_camera_inferred_cell_count": len(near),
                             "object_only_inferred_cell_count": len(occluded)},
             "surfaces": surfaces, "surface_candidates": candidates, "objects": objects,
             "source": {"code_revision": _revision(),
                        "da3_run_sha256": sha256(da3_dir / "run.json"),
                        "da3_prediction_sha256": sha256(da3_dir / "prediction.npz"),
                        "completion_run_sha256": sha256(completion_dir / "run.json"),
                        "structural_surfaces_sha256": sha256(structural_dir / "surfaces.json"),
                        "object_mesh_stage_sha256": (sha256(object_mesh_dir / "stage.json")
                                                     if object_mesh_dir is not None else None),
                        "python": platform.python_version(),
                        "numpy": np.__version__,
                        "da3_weight_sha256": da3_record["model"]["weight_sha256"],
                        "sam_weight_sha256": json.loads((completion_dir / "run.json").read_text())
                                               .get("inputs", {}).get("sam_weights_sha256")},
             "limitations": ["wall and ceiling patches are non-collision candidates",
                             "unverified objects retain extent candidate boxes",
                             "single-view hidden object geometry remains uncertain",
                             "object-only inferred support is outside player interaction extent"]}
    geometry_s = time.perf_counter() - started - input_s
    create_scene_package(output / "package", scene, sources)
    shutil.rmtree(generated)
    return scene, {"input_validation_s": input_s, "geometry_s": geometry_s,
                   "package_write_s": time.perf_counter() - started - input_s - geometry_s}


def run(da3_dir: Path, completion_dir: Path, structural_dir: Path, output: Path,
        *, object_mesh_dir: Path | None = None) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("scene package run output must be empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        try:
            scene, timing = _build(Path(da3_dir).resolve(), Path(completion_dir).resolve(),
                                   Path(structural_dir).resolve(), staging,
                                   object_mesh_dir=Path(object_mesh_dir).resolve() if object_mesh_dir else None)
            source = scene["source"]
            (staging / "source.json").write_text(json.dumps(source, indent=2, sort_keys=True) + "\n")
            timing["total_s"] = time.perf_counter() - started
            record_stage(staging, "scene_package", ["source.json"],
                         ["package/manifest.json", "package/scene.json"],
                         implementation="checked_single_image_scene_package", version="2",
                         parameters={"trusted_floor": "observed_plus_near_camera_inferred",
                                     "object_mesh_stage": object_mesh_dir is not None},
                         timing_s=timing)
            check(staging)
            staging.replace(output)
            return scene
        except Exception as exc:
            if output.exists():
                shutil.rmtree(output)
            output.mkdir(parents=True)
            source = _available_source_hashes(Path(da3_dir), Path(completion_dir),
                                              Path(structural_dir),
                                              Path(object_mesh_dir) if object_mesh_dir else None)
            failure = {"schema": SCHEMA, "status": "failed", "reason": str(exc),
                       "elapsed_s": time.perf_counter() - started,
                       "source": source,
                       "source_paths": {"da3": str(da3_dir), "completion": str(completion_dir),
                                        "structural": str(structural_dir),
                                        "objects": str(object_mesh_dir) if object_mesh_dir else None}}
            (output / "source.json").write_text(json.dumps(source, indent=2, sort_keys=True) + "\n")
            (output / "failure.json").write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n")
            record_stage(output, "scene_package", ["source.json"], ["failure.json"],
                         implementation="checked_single_image_scene_package", version="2",
                         parameters={}, timing_s={"total_s": failure["elapsed_s"]},
                         status="failed", failure=str(exc))
            raise


def check(output: Path, da3_dir: Path | None = None, completion_dir: Path | None = None,
          structural_dir: Path | None = None, object_mesh_dir: Path | None = None) -> dict:
    output = Path(output).resolve()
    stage = check_stage(output, "scene_package")
    if (output / "failure.json").exists():
        files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        if files != {"source.json", "failure.json", "stages/scene_package.json"} or stage["status"] != "failed":
            raise ValueError("invalid failed scene package run inventory")
        failure = json.loads((output / "failure.json").read_text())
        source = json.loads((output / "source.json").read_text())
        if failure.get("schema") != SCHEMA or failure.get("status") != "failed" or not failure.get("reason") or source != failure.get("source"):
            raise ValueError("invalid failed scene package source")
        supplied = (da3_dir, completion_dir, structural_dir)
        if any(value is not None for value in supplied):
            if any(value is None for value in supplied):
                raise ValueError("all upstream directories are required for source verification")
            if "object_mesh_stage_sha256" in source and object_mesh_dir is None:
                raise ValueError("object mesh upstream directory is required")
            current = _available_source_hashes(Path(da3_dir), Path(completion_dir), Path(structural_dir),
                                                Path(object_mesh_dir) if object_mesh_dir else None)
            if any(current.get(name) != digest for name, digest in source.items()):
                raise ValueError("failed scene package upstream source changed")
        return failure
    if stage["status"] != "complete":
        raise ValueError("scene package stage did not complete")
    scene = load_scene_package(output / "package")
    source = json.loads((output / "source.json").read_text())
    if source != scene["source"]:
        raise ValueError("scene package source lineage mismatch")
    files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    expected = {"source.json", "stages/scene_package.json"} | {
        f"package/{path.relative_to(output / 'package').as_posix()}"
        for path in (output / "package").rglob("*") if path.is_file()}
    if files != expected:
        raise ValueError("unexpected scene package run files")
    supplied = (da3_dir, completion_dir, structural_dir)
    if any(value is not None for value in supplied):
        if any(value is None for value in supplied):
            raise ValueError("all upstream directories are required for source verification")
        if (source.get("object_mesh_stage_sha256") is not None) != (object_mesh_dir is not None):
            raise ValueError("object mesh upstream directory differs")
        actual = {"da3_run_sha256": sha256(Path(da3_dir) / "run.json"),
                  "da3_prediction_sha256": sha256(Path(da3_dir) / "prediction.npz"),
                  "completion_run_sha256": sha256(Path(completion_dir) / "run.json"),
                  "structural_surfaces_sha256": sha256(Path(structural_dir) / "surfaces.json")}
        if object_mesh_dir is not None:
            actual["object_mesh_stage_sha256"] = sha256(Path(object_mesh_dir) / "stage.json")
        if any(source.get(name) != digest for name, digest in actual.items()):
            raise ValueError("upstream scene package source changed")
        with tempfile.TemporaryDirectory(prefix="pwm-scene-package-check-", dir=output.parent) as temp:
            rebuilt_root = Path(temp) / "run"
            rebuilt_root.mkdir()
            _build(Path(da3_dir).resolve(), Path(completion_dir).resolve(),
                   Path(structural_dir).resolve(), rebuilt_root,
                   object_mesh_dir=Path(object_mesh_dir).resolve() if object_mesh_dir else None)
            for name in ("manifest.json", "scene.json"):
                if sha256(rebuilt_root / "package" / name) != sha256(output / "package" / name):
                    raise ValueError("scene package differs from checked upstream sources")
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("run")
    for name in ("da3_dir", "completion_dir", "structural_dir", "output"):
        builder.add_argument(name, type=Path)
    builder.add_argument("--object-mesh-dir", type=Path)
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    for name in ("da3_dir", "completion_dir", "structural_dir"):
        checker.add_argument(f"--{name.replace('_', '-')}", type=Path)
    checker.add_argument("--object-mesh-dir", type=Path)
    args = parser.parse_args()
    try:
        result = (run(args.da3_dir, args.completion_dir, args.structural_dir, args.output,
                      object_mesh_dir=args.object_mesh_dir)
                  if args.command == "run" else check(args.output, args.da3_dir,
                                                        args.completion_dir, args.structural_dir,
                                                        args.object_mesh_dir))
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
