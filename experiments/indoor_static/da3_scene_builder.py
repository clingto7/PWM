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
from PIL import Image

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


def build(prediction_npz: str | Path, output_dir: str | Path, *, cell_m: float = CELL_M,
          exclude_aligned_mask: np.ndarray | None = None,
          exclusion_provenance: dict | None = None) -> dict:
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
    if (exclude_aligned_mask is None) != (exclusion_provenance is None):
        raise ValueError("aligned object mask and exclusion provenance must be supplied together")
    if exclude_aligned_mask is not None:
        if (exclude_aligned_mask.dtype != bool or exclude_aligned_mask.shape != prediction.depth.shape):
            raise ValueError("aligned exclusion mask stack must match all DA3 processed images")
        mask_hash = exclusion_provenance.get("selected_mask_pixels_sha256") if isinstance(exclusion_provenance, dict) else None
        if (not isinstance(mask_hash, str) or len(mask_hash) != 64 or
                any(char not in "0123456789abcdef" for char in mask_hash)):
            raise ValueError("object mask exclusion requires authenticated provenance")
    support = fit_floor_support(
        prediction.depth, prediction.intrinsics, prediction.extrinsics,
        exclude_masks=exclude_aligned_mask)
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
    exclusion_flags = []
    for frame_index, (depth, intrinsics) in enumerate(zip(prediction.depth, prediction.intrinsics)):
        camera, valid = backproject_depth(depth, intrinsics)
        camera_clouds.append(camera)
        if exclude_aligned_mask is not None:
            exclusion_flags.append(exclude_aligned_mask[frame_index].ravel()[valid.ravel()])
        else:
            exclusion_flags.append(np.zeros(len(camera), dtype=bool))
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
    excluded = np.concatenate(exclusion_flags)
    if len(excluded) != len(points):
        raise ValueError("aligned mask and DA3 point count differ")
    signed_height = _dot_points(points, normal) + plane[3]
    floor = floor_evidence & ~excluded & (np.abs(signed_height) <= FLOOR_TOLERANCE_M)
    if int(floor.sum()) < 30:
        raise ValueError("no trustworthy metric floor points")
    relative = points - origin
    gx = np.floor(_dot_points(relative, axis_x) / cell_m).astype(np.int64)
    gz = np.floor(_dot_points(relative, axis_z) / cell_m).astype(np.int64)
    floor_cells = sorted({(int(x), int(z)) for x, z in zip(gx[floor], gz[floor])})
    if len(floor_cells) < 4:
        raise ValueError("observed floor covers too few cells")

    # A coarse collision voxel must have repeated measured samples. The
    # first height bin is within one cell of the floor and cannot be resolved
    # as a blocking obstacle under this grid's vertical precision.
    voxel_h = cell_m
    obstacle_floor_clearance_m = max(FLOOR_TOLERANCE_M, voxel_h)
    height_bin = np.floor(np.maximum(signed_height, 0.0) / voxel_h).astype(np.int64)
    counts: dict[tuple[int, int, int], int] = {}
    for x, z, h, distance, is_excluded in zip(gx, gz, height_bin, signed_height, excluded):
        if is_excluded:
            continue
        if obstacle_floor_clearance_m <= distance <= MAX_OBSTACLE_HEIGHT_M:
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
                            "minimum_obstacle_height_m": obstacle_floor_clearance_m,
                            "voxel_size_m": cell_m,
                            "voxels_xzh": [list(cell) for cell in obstacle_cells]},
        "mesh": {"visual": "visual.obj", "collision": "collision.obj",
                 "floor_face_count": floor_face_count,
                 "collision_face_count": len(collision_faces)},
        "limitations": ["unobserved space is unknown and not traversable",
                        "no unseen walls, doors, columns, or ceiling are inferred",
                        "obstacles below one voxel height are indistinguishable from floor depth noise",
                        "voxel surfaces are a conservative discretization of observed depth"],
    }
    if exclusion_provenance is not None:
        scene["object_mask_exclusion"] = dict(exclusion_provenance)
        scene["static_geometry"]["excluded_object_mask_sha256"] = exclusion_provenance["selected_mask_pixels_sha256"]
    (output / "scene.json").write_text(json.dumps(scene, indent=2, sort_keys=True) + "\n")
    return scene


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object_mask_binding(object_run: Path, source: Path, observation: dict) -> tuple[np.ndarray, dict]:
    """Authenticate #36 SAM2 pixels and align them to exact DA3 processed RGB."""
    try:
        from ..indoor_objects import object_physics, da3_mask_proxy
        from . import da3_observation
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "indoor_objects"))
        import object_physics, da3_mask_proxy, da3_observation
    audit = object_physics.check(object_run)
    if not audit.get("passed"):
        raise ValueError("#36 object run did not pass its checker")
    artifact = json.loads((object_run / "replay.json").read_text())
    inference = artifact.get("object", {}).get("inference", {})
    if artifact.get("schema") != object_physics.SCHEMA or inference.get("mask_backend") != "sam2_uniform_points":
        raise ValueError("a verified #36 SAM2 proposal mask is required")
    frames = observation.get("input", {}).get("frames", [])
    if len(frames) != 1:
        raise ValueError("object-mask exclusion requires single-frame DA3 observation")
    frame = frames[0]
    rgb_path = Path(artifact["rgb_path"]).resolve()
    mask_path = Path(artifact["mask_path"]).resolve()
    rgb_hash, mask_hash = artifact.get("rgb_sha256"), artifact.get("mask_sha256")
    if rgb_hash != frame.get("sha256") or _sha256(rgb_path) != rgb_hash or _sha256(mask_path) != mask_hash:
        raise ValueError("#36 object RGB/mask hashes do not match DA3 frame")
    stored_rgb = source / "inputs" / frame["file"]
    if not stored_rgb.is_file() or _sha256(stored_rgb) != rgb_hash:
        raise ValueError("DA3 checked source RGB is missing or changed")
    camera = observation.get("input", {}).get("camera", {})
    proposals, _, _ = object_physics.load_mask_proposals(mask_path, (int(camera["height"]), int(camera["width"])))
    index = inference.get("mask_proposal_index")
    if type(index) is not int or not 0 <= index < len(proposals):
        raise ValueError("authenticated #36 selected mask proposal index is invalid")
    selected = proposals[index]
    selected_hash = hashlib.sha256(np.packbits(selected).tobytes()).hexdigest()
    if selected_hash != inference.get("selected_mask_pixels_sha256"):
        raise ValueError("#36 selected proposal pixels differ from checked inference")
    process_res = da3_observation.check(source)["parameters"]["process_res"]
    with Image.open(stored_rgb) as image:
        source_pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    expected_rgb, first, final = da3_mask_proxy.preprocess_rgb(source_pixels, process_res)
    with np.load(source / "prediction.npz", allow_pickle=False) as archive:
        processed = archive["processed_images"]
    if processed.shape != (1, *expected_rgb.shape) or processed.dtype != np.uint8 or not np.array_equal(processed[0], expected_rgb):
        raise ValueError("DA3 processed RGB differs from reproduced source preprocessing")
    aligned = da3_mask_proxy.align_mask(selected, first, final)
    provenance = {"selected_mask_pixels_sha256": selected_hash,
        "source_run_hashes": {"object_replay_sha256": _sha256(object_run / "replay.json"),
            "object_manifest_sha256": _sha256(object_run / "manifest.json"),
            "da3_run_sha256": _sha256(source / "run.json"),
            "da3_prediction_sha256": _sha256(source / "prediction.npz"),
            "rgb_sha256": rgb_hash, "mask_sha256": mask_hash},
        "alignment": {"method": "exact_da3_preprocess_rgb_then_nearest_mask",
            "process_res": process_res, "source_size_wh": [source_pixels.shape[1], source_pixels.shape[0]],
            "first_resize_wh": list(first), "depth_size_wh": list(final),
            "processed_rgb_match": "exact_uint8", "aligned_mask_pixels": int(aligned.sum())}}
    return aligned[None, ...], provenance


def _association_mask_binding(association_run: Path, proposal_run: Path,
                              rgb_source: Path, source: Path,
                              observation: dict) -> tuple[np.ndarray, dict]:
    """Authenticate selected multiview SAM2 masks and align to DA3 grids."""
    try:
        from ..indoor_objects import da3_multiview_association, multiview_proposals, da3_mask_proxy
        from . import da3_observation
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from experiments.indoor_objects import da3_multiview_association, multiview_proposals, da3_mask_proxy
        from experiments.indoor_static import da3_observation
    assoc_dir, proposals_dir, rgb_dir = map(lambda p: Path(p).resolve(),
                                             (association_run, proposal_run, rgb_source))
    audit = da3_multiview_association.check(assoc_dir, proposals_dir, source, rgb_dir)
    if not audit.get("passed"):
        raise ValueError("DA3 multiview association did not pass its checker")
    artifact = json.loads((assoc_dir / "association.json").read_text())
    selected = artifact.get("selected")
    if artifact.get("schema") != da3_multiview_association.SCHEMA or artifact.get("status") != "associated" or not isinstance(selected, dict):
        raise ValueError("a checked selected DA3 multiview association is required")
    members = selected.get("members")
    frames = observation.get("input", {}).get("frames", [])
    if not isinstance(members, list) or len(frames) != len(artifact.get("frames", [])) or len(frames) < 2:
        raise ValueError("association and DA3 observation frame counts differ")
    pdoc = json.loads((proposals_dir / "manifest.json").read_text())
    rgb_doc = json.loads((rgb_dir / "manifest.json").read_text())
    rgb_frames = rgb_doc.get("frames")
    if (len(pdoc.get("frames", [])) != len(frames) or not isinstance(rgb_frames, list) or
            len(rgb_frames) != len(frames) or
            pdoc.get("source_frame_order") != [{"file": f.get("file"), "sha256": f.get("sha256")} for f in frames]):
        raise ValueError("proposal, RGB, and DA3 ordered frame manifests differ")
    if [{"file": f.get("file"), "sha256": f.get("sha256")} for f in rgb_frames] != [
            {"file": f.get("file"), "sha256": f.get("sha256")} for f in frames]:
        raise ValueError("RGB and DA3 ordered frame hashes differ")
    indices = [m.get("frame_index") for m in members if isinstance(m, dict)]
    if len(indices) != len(members) or sorted(indices) != list(range(len(frames))):
        raise ValueError("selected association must contain exactly one member for every DA3 frame")
    process_res = da3_observation.check(source)["parameters"]["process_res"]
    with np.load(source / "prediction.npz", allow_pickle=False) as archive:
        depth, processed = archive["depth"], archive["processed_images"]
    combined = np.zeros(depth.shape, dtype=bool)
    selected_records = []
    for member in members:
        index, proposal_index = member.get("frame_index"), member.get("proposal_index")
        if type(index) is not int or type(proposal_index) is not int or not (0 <= index < len(frames)):
            raise ValueError("selected association frame or proposal index is invalid")
        row = pdoc["frames"][index]
        frame = frames[index]
        if (row.get("source_file") != frame.get("file") or row.get("source_sha256") != frame.get("sha256") or
                rgb_frames[index].get("file") != frame.get("file") or
                rgb_frames[index].get("sha256") != frame.get("sha256")):
            raise ValueError("selected proposal source differs from authenticated DA3 frame order")
        with np.load(proposals_dir / row["file"], allow_pickle=False) as proposals:
            masks = proposals["masks"]
        if not 0 <= proposal_index < len(masks):
            raise ValueError("selected proposal index is out of range")
        raw_mask = masks[proposal_index]
        raw_hash = da3_multiview_association.mask_sha(raw_mask)
        stored_rgb = rgb_dir / frame["file"]
        with Image.open(stored_rgb) as image:
            source_pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
        expected, first, final = da3_mask_proxy.preprocess_rgb(source_pixels, process_res)
        if (processed.dtype != np.uint8 or processed.shape[0] != len(frames) or
                not np.array_equal(processed[index], expected) or depth[index].shape != expected.shape[:2]):
            raise ValueError(f"DA3 processed RGB/grid mismatch for selected frame {index}")
        aligned = da3_mask_proxy.align_mask(raw_mask, first, final)
        if aligned.shape != depth[index].shape:
            raise ValueError("aligned proposal mask does not exactly match DA3 processed grid")
        aligned_hash = da3_multiview_association.mask_sha(aligned)
        if aligned_hash != member.get("mask_sha256"):
            raise ValueError("selected aligned proposal mask hash differs from association member")
        combined[index] |= aligned
        selected_records.append({"frame_index": index, "proposal_index": proposal_index,
                                 "source_file": frame["file"], "source_rgb_sha256": frame["sha256"],
                                 "proposal_archive_sha256": row["sha256"],
                                 "proposal_mask_sha256": raw_hash,
                                 "aligned_mask_pixels_sha256": aligned_hash,
                                 "aligned_mask_pixels": int(aligned.sum()),
                                 "alignment": {"method": "exact_da3_preprocess_rgb_then_nearest_mask",
                                               "process_res": process_res,
                                               "source_size_wh": [source_pixels.shape[1], source_pixels.shape[0]],
                                               "first_resize_wh": list(first), "depth_size_wh": list(final)}})
    selected_records.sort(key=lambda member: (member["frame_index"], member["proposal_index"]))
    combined_hash = hashlib.sha256(np.packbits(combined.reshape(-1), bitorder="little").tobytes()).hexdigest()
    provenance = {"selected_mask_pixels_sha256": combined_hash,
        "association_schema": artifact["schema"],
        "association_artifact_sha256": _sha256(assoc_dir / "association.json"),
        "proposal_manifest_sha256": _sha256(proposals_dir / "manifest.json"),
        "rgb_manifest_sha256": _sha256(rgb_dir / "manifest.json"),
        "selected_members": selected_records,
        "combined_aligned_mask_sha256": combined_hash}
    return combined, provenance


def run(observation_dir: str | Path, output_dir: str | Path, *, cell_m: float = CELL_M,
        object_run: str | Path | None = None, association_run: str | Path | None = None,
        proposal_run: str | Path | None = None, rgb_source: str | Path | None = None) -> dict:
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
        if object_run and association_run:
            raise ValueError("--object-run and --association-run are mutually exclusive")
        if association_run and (not proposal_run or not rgb_source):
            raise ValueError("--association-run requires --proposal-run and --rgb-source")
        binding = (_object_mask_binding(Path(object_run).resolve(), source, observation) if object_run else
                   _association_mask_binding(Path(association_run).resolve(), Path(proposal_run), Path(rgb_source),
                                             source, observation) if association_run else None)
        scene = build(prediction, output, cell_m=cell_m,
                      exclude_aligned_mask=binding[0] if binding else None,
                      exclusion_provenance=binding[1] if binding else None)
        artifacts = {name: _sha256(output / name)
                     for name in ("scene.json", "visual.obj", "collision.obj")}
        record = {
            "schema": "pwm.da3-indoor-static-scene-run.v1", "status": "complete",
            "observation_dir": str(source),
            "observation_run_sha256": _sha256(source / "run.json"),
            "observation_manifest_sha256": observation["input"]["manifest_sha256"],
            "prediction_sha256": _sha256(prediction),
            "object_run": str(Path(object_run).resolve()) if object_run else None,
            "object_replay_sha256": _sha256(Path(object_run).resolve() / "replay.json") if object_run else None,
            "association_run": str(Path(association_run).resolve()) if association_run else None,
            "proposal_run": str(Path(proposal_run).resolve()) if proposal_run else None,
            "rgb_source": str(Path(rgb_source).resolve()) if rgb_source else None,
            "association_artifact_sha256": _sha256(Path(association_run).resolve() / "association.json") if association_run else None,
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
    object_run = record.get("object_run")
    association_run = record.get("association_run")
    if object_run and association_run:
        raise ValueError("object and association runs cannot both be bound")
    if object_run:
        object_path = Path(object_run)
        if _sha256(object_path / "replay.json") != record.get("object_replay_sha256"):
            raise ValueError("#36 object replay lineage hash mismatch")
        binding = _object_mask_binding(object_path, source, observation)
    elif association_run:
        assoc_path = Path(association_run)
        if _sha256(assoc_path / "association.json") != record.get("association_artifact_sha256"):
            raise ValueError("DA3 multiview association lineage hash mismatch")
        if not record.get("proposal_run") or not record.get("rgb_source"):
            raise ValueError("association scene run is missing its proposal or RGB source")
        binding = _association_mask_binding(assoc_path, Path(record["proposal_run"]),
                                            Path(record["rgb_source"]), source, observation)
    else:
        binding = None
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
        scene = build(source / "prediction.npz", rebuilt, cell_m=float(record["cell_size_m"]),
                      exclude_aligned_mask=binding[0] if binding else None,
                      exclusion_provenance=binding[1] if binding else None)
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
    run_parser.add_argument("--object-run", type=Path, help="checked #36 SAM2 object run to exclude")
    run_parser.add_argument("--association-run", type=Path, help="checked DA3 multiview association run to exclude")
    run_parser.add_argument("--proposal-run", type=Path, help="framewise SAM2 proposal input for --association-run")
    run_parser.add_argument("--rgb-source", type=Path, help="sparse RGB source for --association-run")
    check_parser = sub.add_parser("check")
    check_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.da3_observation_dir, args.output_dir, cell_m=args.cell_m,
                     object_run=args.object_run, association_run=args.association_run,
                     proposal_run=args.proposal_run, rgb_source=args.rgb_source) if args.command == "run" else check(args.output_dir)
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, KeyError, json.JSONDecodeError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
