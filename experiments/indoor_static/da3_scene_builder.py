"""Conservative voxel scene from metric DA3 depth and observed floor support.

This module is deliberately opt-in and does not alter the RGB baseline. The
world frame is the shared DA3 frame (x right, y up, z forward). Only measured
floor cells are traversable; above-floor collision cells require repeated
depth samples. Unobserved space is omitted from the walkable surface.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

try:
    from .da3_geometry import backproject_depth, camera_to_shared_world, load_prediction
    from .da3_floor_support import fit_floor_support, _dot_points
except ImportError:  # unittest discovery with -s experiments/indoor_static
    from da3_geometry import backproject_depth, camera_to_shared_world, load_prediction
    from da3_floor_support import fit_floor_support, _dot_points


SCHEMA = "pwm.da3-indoor-static-scene.v1"
CELL_M = 0.10
FLOOR_TOLERANCE_M = 0.04
MIN_OBSTACLE_SAMPLES = 2
MAX_OBSTACLE_HEIGHT_M = 3.0


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([1.0, 0.0, 0.0])
    x -= normal * float(x @ normal)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 0.0, 1.0])
        x -= normal * float(x @ normal)
    x /= np.linalg.norm(x)
    z = np.cross(x, normal)
    z /= np.linalg.norm(z)
    return x, z


def _write_obj(path: Path, vertices: list[list[float]], faces: list[list[int]]) -> None:
    with path.open("w") as stream:
        stream.write("# observed DA3 voxel scene; coordinates are meters\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for face in faces:
            stream.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def build(prediction_npz: str | Path, output_dir: str | Path, *, cell_m: float = CELL_M) -> dict:
    """Write scene artifacts from validated DA3 arrays.

    Use :func:`run` for the public artifact workflow; it authenticates the DA3
    observation record and its input lineage before calling this geometry step.
    """
    if not np.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be finite and positive")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("output directory must be empty")

    prediction = load_prediction(prediction_npz)
    support = fit_floor_support(prediction.depth, prediction.intrinsics, prediction.extrinsics)
    # DA3 declares metric depth, but its estimated eye-to-floor distance can
    # differ from the scene-independent 1.6 m player prior. Apply the recorded
    # calibration to geometry and collision so the proxy camera agrees with
    # the input viewpoint. Keep both raw and calibrated scales in provenance.
    plane = support.plane.copy()
    normal = plane[:3] / np.linalg.norm(plane[:3])
    plane[3] /= np.linalg.norm(support.plane[:3])
    origin = -plane[3] * normal
    axis_x, axis_z = _basis(normal)

    camera_clouds = []
    floor_flags = []
    for frame_index, (depth, intrinsics) in enumerate(zip(prediction.depth, prediction.intrinsics)):
        camera, valid = backproject_depth(depth, intrinsics)
        camera_clouds.append(camera)
        supported = np.zeros(len(camera), dtype=bool)
        pixels = np.asarray(support.frames[frame_index]["observed_pixel_xy"], dtype=np.int64)
        if pixels.size:
            flat_pixels = pixels[:, 1] * depth.shape[1] + pixels[:, 0]
            valid_indices = np.flatnonzero(valid.ravel())
            positions = np.searchsorted(valid_indices, flat_pixels)
            if np.any(positions >= len(valid_indices)) or not np.array_equal(valid_indices[positions], flat_pixels):
                raise ValueError("floor evidence pixels do not map to DA3 depth samples")
            supported[positions] = True
        floor_flags.append(supported)
    # One batched transform is essential: camera_to_shared_world uses frame 0
    # as the common origin. Transforming each frame alone would reset every
    # camera to a local origin and misregister multi-view geometry.
    counts_by_frame = [len(camera) for camera in camera_clouds]
    max_count = max(counts_by_frame)
    padded = np.zeros((len(camera_clouds), max_count, 3), dtype=np.float64)
    for frame_index, camera in enumerate(camera_clouds):
        padded[frame_index, :len(camera)] = camera
    transformed = camera_to_shared_world(padded, prediction.extrinsics)
    points = np.concatenate([
        transformed[index, :count]
        for index, count in enumerate(counts_by_frame)
    ], axis=0) * support.scale
    floor_evidence = np.concatenate(floor_flags, axis=0)
    signed_height = _dot_points(points, normal) + plane[3]
    floor = floor_evidence & (np.abs(signed_height) <= FLOOR_TOLERANCE_M)
    if int(floor.sum()) < 30:
        raise ValueError("no trustworthy metric floor points")
    relative = points - origin
    gx = np.floor(_dot_points(relative, axis_x) / cell_m).astype(np.int64)
    gz = np.floor(_dot_points(relative, axis_z) / cell_m).astype(np.int64)
    floor_cells = sorted({(int(x), int(z)) for x, z in zip(gx[floor], gz[floor])})
    if len(floor_cells) < 4:
        raise ValueError("observed floor covers too few cells")

    # A coarse collision voxel must have repeated measured samples. This
    # suppresses isolated depth speckle while keeping all occupied voxels
    # anchored to observed points.
    voxel_h = cell_m
    height_bin = np.floor(np.maximum(signed_height, 0.0) / voxel_h).astype(np.int64)
    counts: dict[tuple[int, int, int], int] = {}
    for x, z, h, distance in zip(gx, gz, height_bin, signed_height):
        if FLOOR_TOLERANCE_M < distance <= MAX_OBSTACLE_HEIGHT_M:
            key = (int(x), int(z), int(h))
            counts[key] = counts.get(key, 0) + 1
    obstacle_cells = sorted(key for key, count in counts.items() if count >= MIN_OBSTACLE_SAMPLES)

    # Floor quads are emitted only for observed cells, with no gap filling.
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    def point_at(x: float, z: float, height: float = 0.0) -> list[float]:
        p = origin + axis_x * x + axis_z * z + normal * height
        return p.tolist()

    vertex_index: dict[tuple[int, int, int], int] = {}

    def vertex(key: tuple[int, int, int]) -> int:
        if key not in vertex_index:
            x, z, h = key
            vertex_index[key] = len(vertices)
            vertices.append(point_at(x * cell_m, z * cell_m, h * cell_m))
        return vertex_index[key]

    for x, z in floor_cells:
        # x cross z points opposite the floor normal, so reverse winding.
        faces.append([vertex((x, z, 0)), vertex((x, z + 1, 0)),
                      vertex((x + 1, z + 1, 0)), vertex((x + 1, z, 0))])
    floor_face_count = len(faces)

    # Emit six faces per observed occupancy voxel. Internal coplanar faces are
    # retained: this keeps the artifact deterministic and independently simple.
    collision_vertices: list[list[float]] = list(vertices)
    collision_faces: list[list[int]] = list(faces[:floor_face_count])
    obstacle_vertex_offset = len(collision_vertices)
    obstacle_vertices: list[list[float]] = []
    obstacle_faces: list[list[int]] = []
    for x, z, h in obstacle_cells:
        base = len(obstacle_vertices)
        for xx, zz, hh in ((x,z,h),(x+1,z,h),(x+1,z+1,h),(x,z+1,h),
                           (x,z,h+1),(x+1,z,h+1),(x+1,z+1,h+1),(x,z+1,h+1)):
            obstacle_vertices.append(point_at(xx * cell_m, zz * cell_m, hh * cell_m))
        obstacle_faces.extend([[base+a for a in face] for face in (
            (0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0))])
    collision_vertices.extend(obstacle_vertices)
    collision_faces.extend([[i + obstacle_vertex_offset for i in face] for face in obstacle_faces])
    # The visual mesh reuses collision geometry; no material or unobserved
    # wall/ceiling completion is implied.
    vertices = list(collision_vertices)
    faces = list(collision_faces)
    _write_obj(output / "visual.obj", vertices, faces)
    _write_obj(output / "collision.obj", collision_vertices, collision_faces)
    scene = {
        "schema": SCHEMA,
        "coordinate_convention": {"x": "right", "y": "up", "z": "forward", "units": "meters"},
        "source": {"kind": "verified_metric_da3_depth", "prediction_file": Path(prediction_npz).name,
                   "eye_height_calibration": {"target_eye_height_m": 1.6,
                                              "raw_model_eye_height_m": support.model_camera_height,
                                              "depth_to_scene_scale": support.scale}},
        "floor": {"plane": [*normal.tolist(), float(plane[3])],
                  "observed_cell_count": len(floor_cells), "cell_size_m": cell_m,
                  "cells_xz": [list(cell) for cell in floor_cells]},
        "static_geometry": {"observed_occupancy_voxel_count": len(obstacle_cells),
                            "minimum_samples_per_voxel": MIN_OBSTACLE_SAMPLES,
                            "voxel_size_m": cell_m,
                            "voxels_xzh": [list(cell) for cell in obstacle_cells]},
        "mesh": {"visual": "visual.obj", "collision": "collision.obj",
                 "floor_face_count": floor_face_count,
                 "collision_face_count": len(collision_faces)},
        "limitations": ["unobserved space is unknown and not traversable",
                        "no unseen walls, doors, columns, or ceiling are inferred",
                        "voxel surfaces are a conservative discretization of observed depth"],
    }
    (output / "scene.json").write_text(json.dumps(scene, indent=2, sort_keys=True) + "\n")
    return scene


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(observation_dir: str | Path, output_dir: str | Path, *, cell_m: float = CELL_M) -> dict:
    """Authenticate a DA3 observation, build a scene, and record its lineage."""
    try:
        from . import da3_observation
    except ImportError:
        import da3_observation
    source = Path(observation_dir).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("output directory must be empty")
    try:
        observation = da3_observation.check(source)
        prediction = source / "prediction.npz"
        scene = build(prediction, output, cell_m=cell_m)
        artifacts = {name: _sha256(output / name)
                     for name in ("scene.json", "visual.obj", "collision.obj")}
        record = {
            "schema": "pwm.da3-indoor-static-scene-run.v1", "status": "complete",
            "observation_dir": str(source),
            "observation_run_sha256": _sha256(source / "run.json"),
            "observation_manifest_sha256": observation["input"]["manifest_sha256"],
            "prediction_sha256": _sha256(prediction),
            "scene_schema": scene["schema"], "cell_size_m": cell_m,
            "outputs": artifacts,
        }
        (output / "run.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        check(output)
        return record
    except Exception:
        for child in list(output.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
        raise


def check(output_dir: str | Path) -> dict:
    """Re-authenticate source DA3 data and deterministically rebuild all geometry."""
    try:
        from . import da3_observation
    except ImportError:
        import da3_observation
    output = Path(output_dir).resolve()
    record = json.loads((output / "run.json").read_text())
    if record.get("schema") != "pwm.da3-indoor-static-scene-run.v1" or record.get("status") != "complete":
        raise ValueError("DA3 scene run is not complete")
    source = Path(record["observation_dir"])
    observation = da3_observation.check(source)
    if (_sha256(source / "run.json") != record.get("observation_run_sha256") or
            observation["input"]["manifest_sha256"] != record.get("observation_manifest_sha256") or
            _sha256(source / "prediction.npz") != record.get("prediction_sha256")):
        raise ValueError("DA3 observation lineage hash mismatch")
    expected_names = {"run.json", "scene.json", "visual.obj", "collision.obj"}
    actual_names = {p.name for p in output.iterdir() if p.is_file()}
    if (actual_names != expected_names or any(p.is_dir() or p.is_symlink()
                                               for p in output.iterdir())):
        raise ValueError("unexpected or missing DA3 scene outputs")
    if any((output / name).is_symlink() for name in expected_names):
        raise ValueError("DA3 scene outputs must not be symlinks")
    for name, digest in record["outputs"].items():
        if name not in expected_names or name == "run.json" or _sha256(output / name) != digest:
            raise ValueError("DA3 scene artifact hash mismatch")
    if set(record["outputs"]) != {"scene.json", "visual.obj", "collision.obj"}:
        raise ValueError("invalid DA3 scene output hash list")
    with tempfile.TemporaryDirectory(prefix="pwm-da3-scene-check-", dir=output.parent) as temp:
        rebuilt = Path(temp) / "rebuilt"
        rebuilt.mkdir()
        scene = build(source / "prediction.npz", rebuilt, cell_m=float(record["cell_size_m"]))
        if scene["schema"] != record.get("scene_schema"):
            raise ValueError("rebuilt DA3 scene schema mismatch")
        for name, digest in record["outputs"].items():
            if _sha256(rebuilt / name) != digest:
                raise ValueError("DA3 scene reconstruction is not deterministic")
    return record


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("da3_observation_dir", type=Path)
    run_parser.add_argument("output_dir", type=Path)
    run_parser.add_argument("--cell-m", type=float, default=CELL_M)
    check_parser = sub.add_parser("check")
    check_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.da3_observation_dir, args.output_dir, cell_m=args.cell_m) if args.command == "run" else check(args.output_dir)
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, KeyError, json.JSONDecodeError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
