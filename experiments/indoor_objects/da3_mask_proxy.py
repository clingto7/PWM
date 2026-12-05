"""Fail-closed binding of authenticated #36 SAM masks to metric DA3 geometry.

This module accepts a checked #36 replay artifact, checked single-frame DA3
observation, and its DA3-built scene. It reproduces DA3's recorded input
preprocessing and requires exact equality with saved ``processed_images``
before applying the same spatial transform to the selected SAM mask.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # CPU-only helper/tests can still report a clear abstention.
    cv2 = None

try:
    from ..indoor_static import da3_geometry, da3_observation
    from ..indoor_static import da3_scene_builder
except ImportError:  # direct script / unittest discovery
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'indoor_static'))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import da3_geometry, da3_observation
    import da3_scene_builder


SCHEMA = 'pwm.da3-sam-object-proxy.v1'
CHECK_SCHEMA = 'pwm.da3-sam-object-proxy-check.v1'
PATCH = 14


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resize_dims(width: int, height: int, process_res: int) -> tuple[int, int]:
    scale = process_res / float(max(width, height))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _nearest_patch(value: int) -> int:
    down = (value // PATCH) * PATCH
    up = down + PATCH
    return max(1, up if abs(up - value) <= abs(value - down) else down)


def _resize_rgb(image: np.ndarray, size: tuple[int, int], *, upscale: bool) -> np.ndarray:
    if cv2 is None:
        raise ValueError('OpenCV is required to reproduce DA3 RGB preprocessing')
    width, height = size
    interpolation = cv2.INTER_CUBIC if upscale else cv2.INTER_AREA
    return cv2.resize(image, (width, height), interpolation=interpolation)


def preprocess_rgb(rgb: np.ndarray, process_res: int = 504) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Reproduce DA3 resize, float32 ImageNet normalization and saved RGB bytes."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('source RGB must be uint8 HxWx3')
    h, w = rgb.shape[:2]
    if min(h, w) <= 0 or process_res <= 0:
        raise ValueError('invalid source image or DA3 process resolution')
    first = _resize_dims(w, h, process_res)
    stage1 = rgb if first == (w, h) else _resize_rgb(
        rgb, first, upscale=process_res > max(w, h))
    second = (_nearest_patch(first[0]), _nearest_patch(first[1]))
    spatial = stage1 if second == first else _resize_rgb(
        stage1, second, upscale=second[0] > first[0] or second[1] > first[1])
    # ToTensor yields float32 RGB/255; torchvision Normalize performs float32
    # arithmetic. DA3 then inverts that normalization in NumPy float64 and
    # truncates to uint8. Mirror those dtype transitions for exact validation.
    values = spatial.astype(np.float32) / np.float32(255.0)
    mean32 = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std32 = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = ((values - mean32) / std32).astype(np.float32)
    denormalized = normalized.astype(np.float64) * np.array([0.229, 0.224, 0.225])
    denormalized += np.array([0.485, 0.456, 0.406])
    saved = (np.clip(denormalized, 0, 1) * 255).astype(np.uint8)
    return saved, first, second


def align_mask(mask: np.ndarray, first_size: tuple[int, int], final_size: tuple[int, int]) -> np.ndarray:
    """Apply DA3's two verified resize geometries to a binary mask via NN."""
    if cv2 is None:
        raise ValueError('OpenCV is required to align SAM masks with DA3 depth')
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError('SAM mask must be a boolean HxW plane')
    first = mask if (mask.shape[1], mask.shape[0]) == first_size else cv2.resize(
        mask.astype(np.uint8), first_size, interpolation=cv2.INTER_NEAREST).astype(bool)
    final = first if final_size == first_size else cv2.resize(
        first.astype(np.uint8), final_size, interpolation=cv2.INTER_NEAREST).astype(bool)
    return final


def _positive_volume_cells(low: float, high: float, cell_size: float) -> tuple[int, ...]:
    """Grid cells having positive-length intersection with [low, high]."""
    first = math.floor(low / cell_size)
    last = math.ceil(high / cell_size) - 1
    return tuple(index for index in range(first, last + 1)
                 if min(high, (index + 1) * cell_size) -
                 max(low, index * cell_size) > 1e-9)


def _read_checked_inputs(object_run: Path, da3_run: Path, scene_path: Path):
    """Authenticate #36, DA3, their exact RGB frame, and the DA3 scene link."""
    if scene_path.name != 'scene.json' or scene_path.is_symlink():
        raise ValueError('scene input must be the regular DA3 scene.json artifact')
    try:
        from . import object_physics
    except ImportError:
        import object_physics
    object_audit = object_physics.check(object_run)
    if not object_audit.get('passed'):
        raise ValueError('#36 object run did not pass its checker')
    object_artifact = json.loads((object_run / 'replay.json').read_text())
    if not isinstance(object_artifact, dict) or object_artifact.get('schema') != object_physics.SCHEMA:
        raise ValueError('#36 checker report has no authenticated artifact')
    inference = object_artifact.get('object', {}).get('inference', {})
    if inference.get('mask_backend') != 'sam2_uniform_points':
        raise ValueError('a verified #36 SAM2 proposal mask is required')

    da3_record = da3_observation.check(da3_run)
    if da3_record.get('status') != 'complete' or not da3_record.get('metric'):
        raise ValueError('DA3 metric observation did not pass its checker')
    if len(da3_record.get('input', {}).get('frames', [])) != 1:
        raise ValueError('DA3 mask binding requires a single-frame observation')

    rgb_path = Path(object_artifact['rgb_path']).resolve()
    rgb_hash = object_artifact.get('rgb_sha256')
    mask_path = Path(object_artifact['mask_path']).resolve()
    mask_hash = object_artifact.get('mask_sha256')
    frame = da3_record['input']['frames'][0]
    if (rgb_hash != frame.get('sha256') or sha(rgb_path) != rgb_hash or
            da3_record['input'].get('camera', {}).get('width') is None):
        raise ValueError('SAM2 RGB and DA3 source frame hash/order do not match')
    if sha(mask_path) != mask_hash:
        raise ValueError('#36 mask proposal hash changed after authentication')
    stored_rgb = da3_run / 'inputs' / frame['file']
    if not stored_rgb.is_file() or sha(stored_rgb) != rgb_hash:
        raise ValueError('DA3 checked source frame is missing or changed')

    scene = json.loads(scene_path.read_text())
    scene_run = da3_scene_builder.check(scene_path.parent)
    if (scene_run.get('observation_run_sha256') != sha(da3_run / 'run.json') or
            scene_run.get('prediction_sha256') != sha(da3_run / 'prediction.npz')):
        raise ValueError('DA3 scene and depth observation lineage differ')
    if scene.get('schema') != 'pwm.da3-indoor-static-scene.v1':
        raise ValueError('unsupported DA3 scene schema')
    if scene.get('source', {}).get('kind') != 'verified_metric_da3_depth':
        raise ValueError('scene does not declare verified metric DA3 provenance')
    return object_artifact, inference, rgb_path, mask_path, rgb_hash, mask_hash, frame, scene


def _processed_rgb(da3_run: Path, frame_name: str, process_res: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, int]]:
    source_path = da3_run / 'inputs' / frame_name
    with Image.open(source_path) as image:
        source = np.asarray(image.convert('RGB'), dtype=np.uint8)
    expected, first, final = preprocess_rgb(source, process_res)
    with np.load(da3_run / 'prediction.npz', allow_pickle=False) as archive:
        if 'processed_images' not in archive.files:
            raise ValueError('DA3 processed_images absent; pixel-grid mapping cannot be verified')
        images = archive['processed_images']
        depth = archive['depth']
    if images.shape != (1, *expected.shape) or depth.shape != (1, *expected.shape[:2]):
        raise ValueError('DA3 output has unexpected dimensions or batch-crop ambiguity')
    if images.dtype != np.uint8 or not np.array_equal(images[0], expected):
        raise ValueError('DA3 processed RGB differs from reproduced source preprocessing')
    return source, depth[0].astype(np.float64), first, final


def _proxy(mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray,
           extrinsics: np.ndarray, floor_plane: np.ndarray, static_voxels: set,
           voxel_size: float, depth_to_scene_scale: float = 1.0,
           static_excludes_mask: bool = False,
           observed_floor_cells: set | None = None) -> dict:
    """Backproject object pixels and infer floor-relative box bounds."""
    if mask.shape != depth.shape:
        raise ValueError('aligned SAM mask and DA3 depth dimensions differ')
    if mask.sum() < 12:
        raise ValueError('aligned object mask has too few pixels')
    ys, xs = np.nonzero(mask)
    values = depth[ys, xs]
    good = np.isfinite(values) & (values > 0)
    ys, xs, values = ys[good], xs[good], values[good]
    if len(values) < 12:
        raise ValueError('too few finite positive metric depth samples inside object mask')
    # Reject occlusion boundaries and mask contamination using a robust central
    # depth band, but retain the observed pixels and report the removed count.
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    tolerance = max(0.08, 3.5 * 1.4826 * mad)
    keep = np.abs(values - median) <= tolerance
    ys, xs, values = ys[keep], xs[keep], values[keep]
    if len(values) < 12:
        raise ValueError('object depth is discontinuous; proxy inference abstained')
    pixels = np.stack((xs, ys, np.ones_like(xs)), axis=1).astype(np.float64)
    inverse = np.linalg.inv(intrinsics)
    camera = np.stack((
        pixels[:, 0] * inverse[0, 0] + pixels[:, 1] * inverse[0, 1] + inverse[0, 2],
        pixels[:, 0] * inverse[1, 0] + pixels[:, 1] * inverse[1, 1] + inverse[1, 2],
        pixels[:, 0] * inverse[2, 0] + pixels[:, 1] * inverse[2, 1] + inverse[2, 2],
    ), axis=1) * values[:, None]
    # DA3 shared-world transform uses OpenCV camera points and frame-0 w2c.
    world = da3_geometry.camera_to_shared_world(camera[None], extrinsics[None])[0]
    world *= depth_to_scene_scale
    plane = np.asarray(floor_plane, dtype=np.float64)
    normal = plane[:3] / np.linalg.norm(plane[:3])
    signed = np.sum(world * normal, axis=1) + plane[3] / np.linalg.norm(plane[:3])
    # Need real depth above the floor and observed bottom support. A floating
    # or wall-like mask remains static and is not promoted to a movable body.
    heights = signed
    low, high = np.percentile(heights, [5, 95])
    support_fraction = float(np.mean(np.abs(heights) <= max(0.10, 1.5 * voxel_size)))
    if high <= 0.08 or high - low <= 0.08:
        raise ValueError('mask has no separable above-floor object volume')
    # Construct a stable ground-plane basis and box extents in that frame.
    axis_x = np.array([1.0, 0.0, 0.0]); axis_x -= normal * float(axis_x @ normal)
    if np.linalg.norm(axis_x) < 1e-6:
        axis_x = np.array([0.0, 0.0, 1.0]); axis_x -= normal * float(axis_x @ normal)
    axis_x /= np.linalg.norm(axis_x)
    axis_z = np.cross(axis_x, normal); axis_z /= np.linalg.norm(axis_z)
    origin = -plane[3] / np.linalg.norm(plane[:3]) * normal
    relative = world - origin
    coords = np.stack((np.sum(relative * axis_x, axis=1), heights,
                       np.sum(relative * axis_z, axis=1)), axis=1)
    bounds = np.percentile(coords, [5, 95], axis=0)
    dims = bounds[1] - bounds[0]
    if np.any(~np.isfinite(dims)) or np.any(dims < 0.06) or np.any(dims > 5.0):
        raise ValueError('inferred metric proxy bounds are implausible')
    center = (bounds[0] + bounds[1]) / 2
    center[1] = max(0.0, bounds[1, 1]) / 2
    center_world = origin + axis_x * center[0] + normal * center[1] + axis_z * center[2]
    # Only an unoccluded, compact, floor-supported object with no overlap into
    # known static occupancy can be considered movable. Everything else stays
    # static. This is a conservative visual/depth decision, not semantics.
    # Grid cells are half-open cubes. Only positive-volume intersections count;
    # a box merely touching a voxel face/edge is not a static collision.
    footprint_x = _positive_volume_cells(float(bounds[0, 0]), float(bounds[1, 0]), voxel_size)
    footprint_z = _positive_volume_cells(float(bounds[0, 2]), float(bounds[1, 2]), voxel_size)
    height_cells = _positive_volume_cells(0.0, float(dims[1]), voxel_size)
    overlaps_static = any((x, z, h) in static_voxels
                          for x in footprint_x for z in footprint_z for h in height_cells)
    # Every grid cell with positive-area intersection under the inferred box
    # must have observed floor evidence. This includes its center, unlike a
    # point-only floor fraction which can hide gaps inside the footprint.
    floor_cells = set()
    # Supplied through the new keyword-only optional argument below.
    if observed_floor_cells is not None:
        floor_cells = {tuple(map(int, cell)) for cell in observed_floor_cells}
    footprint_cells = {(x, z) for x in footprint_x for z in footprint_z}
    supported_cells = footprint_cells & floor_cells
    floor_coverage = (len(supported_cells) / len(footprint_cells)) if footprint_cells else 0.0
    footprint_supported = bool(footprint_cells) and supported_cells == footprint_cells
    movable = (static_excludes_mask and support_fraction >= 0.12 and
               not overlaps_static and footprint_supported and len(values) >= 24)
    if overlaps_static:
        mobility_reason = 'object_voxels_may_be_included_in_static_scene'
    elif not static_excludes_mask:
        mobility_reason = 'scene_does_not_prove_object_voxels_excluded'
    elif not footprint_supported:
        mobility_reason = 'incomplete_observed_floor_coverage'
    elif movable:
        mobility_reason = 'supported_clearance_and_explicit_static_exclusion'
    else:
        mobility_reason = 'uncertain_support_or_static_geometry_overlap'
    return {
        'shape': 'axis_aligned_box_proxy',
        'dimensions_m': [round(float(v), 5) for v in dims],
        'center_world_m': [round(float(v), 5) for v in center_world],
        'floor_support_fraction': round(support_fraction, 6),
        'footprint_floor_coverage': round(floor_coverage, 6),
        'footprint_floor_cells': len(footprint_cells),
        'depth_samples': int(len(values)),
        'depth_median': round(median, 6),
        'movable': bool(movable),
        'mobility_reason': mobility_reason,
    }


def build(object_run: str | Path, da3_run: str | Path, scene_path: str | Path,
          output_path: str | Path) -> dict:
    object_run, da3_run, scene_path, output_path = map(Path, (object_run, da3_run, scene_path, output_path))
    if output_path.exists() or output_path.is_symlink():
        raise ValueError('proxy output path already exists')
    _, inference, rgb_path, mask_path, rgb_hash, mask_hash, frame, scene = _read_checked_inputs(
        object_run, da3_run, scene_path)
    process_res = da3_observation.check(da3_run)['parameters']['process_res']
    source, depth, first_size, final_size = _processed_rgb(da3_run, frame['file'], process_res)
    if sha(rgb_path) != rgb_hash or not np.array_equal(np.asarray(Image.open(rgb_path).convert('RGB')), source):
        raise ValueError('authenticated #36 RGB pixels differ from DA3 manifest frame')
    proposal_index = inference.get('mask_proposal_index')
    try:
        from . import object_physics
    except ImportError:
        import object_physics
    proposals, _, _ = object_physics.load_mask_proposals(
        mask_path, (source.shape[0], source.shape[1]))
    if type(proposal_index) is not int or not 0 <= proposal_index < len(proposals):
        raise ValueError('authenticated #36 selected mask proposal index is invalid')
    selected = proposals[proposal_index]
    if hashlib.sha256(np.packbits(selected).tobytes()).hexdigest() != inference.get('selected_mask_pixels_sha256'):
        raise ValueError('#36 selected proposal pixels differ from checked inference')
    aligned = align_mask(selected, first_size, final_size)
    prediction = da3_geometry.load_prediction(da3_run / 'prediction.npz')
    floor = np.asarray(scene.get('floor', {}).get('plane'), dtype=np.float64)
    if floor.shape != (4,) or not np.isfinite(floor).all():
        raise ValueError('DA3 scene has no valid floor plane')
    static = scene.get('static_geometry', {})
    source_metadata = scene.get('source', {})
    if not isinstance(static, dict) or not isinstance(source_metadata, dict):
        raise ValueError('DA3 scene source and static_geometry must be objects')
    voxel_size = float(static.get('voxel_size_m', 0))
    if voxel_size <= 0:
        raise ValueError('DA3 scene has no valid static voxel scale')
    static_voxels = {tuple(map(int, row)) for row in static.get('voxels_xzh', [])}
    calibration = source_metadata.get('eye_height_calibration')
    if calibration is None:
        # This DA3 scene builder writes depth and its floor plane in validated
        # metric units directly; older scene contracts have no extra scale.
        depth_to_scene_scale = 1.0
    else:
        if not isinstance(calibration, dict):
            raise ValueError('scene eye_height_calibration must be an object')
        depth_to_scene_scale = float(calibration.get('depth_to_scene_scale', 0))
        if not np.isfinite(depth_to_scene_scale) or depth_to_scene_scale <= 0:
            raise ValueError('scene eye-height depth_to_scene_scale must be positive and finite')
    excluded_mask_hash = static.get('excluded_object_mask_sha256')
    static_excludes_mask = excluded_mask_hash == inference.get('selected_mask_pixels_sha256')
    floor_cells = {tuple(map(int, row)) for row in scene.get('floor', {}).get('cells_xz', [])}
    proxy = _proxy(aligned, depth, prediction.intrinsics[0], prediction.extrinsics[0],
                   floor, static_voxels, voxel_size, depth_to_scene_scale,
                   static_excludes_mask, floor_cells)
    result = {
        'schema': SCHEMA,
        'inputs': {'object_replay_sha256': sha(object_run / 'replay.json'),
                   'object_manifest_sha256': sha(object_run / 'manifest.json'),
                   'rgb_sha256': rgb_hash, 'mask_sha256': mask_hash,
                   'da3_run_sha256': sha(da3_run / 'run.json'),
                   'da3_prediction_sha256': sha(da3_run / 'prediction.npz'),
                   'da3_manifest_sha256': sha(da3_run / 'inputs/manifest.json'),
                   'da3_frame': frame['file'], 'da3_frame_sha256': frame['sha256'],
                   'scene_sha256': sha(scene_path)},
        'alignment': {'method': 'exact_da3_preprocess_rgb_then_nearest_mask',
                      'process_res': process_res, 'source_size_wh': [source.shape[1], source.shape[0]],
                      'first_resize_wh': list(first_size), 'depth_size_wh': list(final_size),
                      'processed_rgb_match': 'exact_uint8',
                      'selected_mask_pixels_sha256': inference['selected_mask_pixels_sha256'],
                      'depth_to_scene_scale': depth_to_scene_scale,
                      'static_scene_excludes_object_mask': static_excludes_mask,
                      'aligned_mask_pixels': int(aligned.sum())},
        'proxy': proxy,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
    return result


def check(artifact_path: str | Path, object_run: str | Path, da3_run: str | Path,
          scene_path: str | Path) -> dict:
    artifact_path = Path(artifact_path)
    recorded = json.loads(artifact_path.read_text())
    with tempfile.TemporaryDirectory(
            prefix='.da3-mask-proxy-check-', dir=artifact_path.resolve().parent) as temp:
        expected = build(object_run, da3_run, scene_path, Path(temp) / 'proxy.json')
    checks = {'schema': recorded.get('schema') == SCHEMA and expected['schema'] == SCHEMA,
              'recomputed': recorded == expected}
    return {'schema': CHECK_SCHEMA, 'status': 'complete' if all(checks.values()) else 'failed',
            'checks': checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('object_run', type=Path); run.add_argument('da3_run', type=Path)
    run.add_argument('scene_json', type=Path); run.add_argument('output_json', type=Path)
    verify = sub.add_parser('check')
    verify.add_argument('artifact_json', type=Path); verify.add_argument('object_run', type=Path)
    verify.add_argument('da3_run', type=Path); verify.add_argument('scene_json', type=Path)
    args = parser.parse_args()
    try:
        report = (build(args.object_run, args.da3_run, args.scene_json, args.output_json)
                  if args.command == 'run' else check(args.artifact_json, args.object_run,
                                                      args.da3_run, args.scene_json))
        print(json.dumps(report, sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
