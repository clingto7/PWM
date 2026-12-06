"""RGB-only floor-plane VO diagnostic. Adjacent fits are not a room claim."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.first_person.video import read_source

SCHEMA = 'pwm.room-video-floor-vo.v1'
PRIORS = {'upright_camera': True, 'horizontal_fov_degrees': 90,
          'eye_height_m': 1.6, 'flat_observed_floor': True}
CAMERA = {'width': 320, 'height': 240, 'focal_px': 160.0,
          'principal_point_px': [160.0, 120.0]}
FLOOR_BAND = {'left': 8, 'right_exclusive': 312,
              'top': 150, 'bottom_exclusive': 235}
LIMITS = {'min_tracks': 30, 'min_inliers': 30, 'min_inlier_fraction': .35,
          'max_median_residual_m': .10, 'max_scale_deviation': .25,
          'max_step_m': .50}
CLAIM = 'rgb_floor_pose_diagnostic_only_no_fused_scene_claim'
SOURCE_PROFILES = {'room_video': ('survey', 302),
                   'loop_dev': ('loop_dev', 517),
                   'loop_dev_v6': ('loop_dev_v6', 519),
                   'loop_dev_v7': ('loop_dev_v7', 489)}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def compose_world_to_camera(prior: np.ndarray, step: np.ndarray) -> np.ndarray:
    """The step maps old camera coordinates into new camera coordinates."""
    prior, step = np.asarray(prior, float), np.asarray(step, float)
    if prior.shape != (3, 3) or step.shape != (3, 3):
        raise ValueError('planar poses must be 3x3')
    return step @ prior


def camera_center(world_to_camera: np.ndarray) -> list[float]:
    return [float(v) for v in np.linalg.inv(world_to_camera)[:2, 2]]


def ground_points(pixels: np.ndarray) -> np.ndarray:
    pixels = np.asarray(pixels, dtype=np.float64)
    denominator = pixels[:, 1] - CAMERA['principal_point_px'][1]
    if np.any(denominator <= 0):
        raise ValueError('floor ray must lie below horizon')
    eye = PRIORS['eye_height_m']
    return np.column_stack((eye * (pixels[:, 0] - CAMERA['principal_point_px'][0]) / denominator,
                            eye * CAMERA['focal_px'] / denominator))


def assess_pair(affine: np.ndarray | None, inlier_mask: np.ndarray | None,
                previous_floor: np.ndarray, current_floor: np.ndarray,
                keypoints: int) -> dict:
    """Normalize RANSAC fit to a rigid step and apply declared quality gates."""
    x, y = np.asarray(previous_floor, float), np.asarray(current_floor, float)
    tracked = len(x)
    result = {'status': 'abstained', 'keypoints': int(keypoints), 'tracked_count': tracked}
    if x.shape != y.shape or x.ndim != 2 or x.shape[1:] != (2,) or tracked < LIMITS['min_tracks']:
        result['reason'] = 'insufficient_tracks'
        return result
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        result['reason'] = 'non_finite_tracks'
        return result
    if affine is None or inlier_mask is None:
        result['reason'] = 'ransac_failed'
        return result
    affine = np.asarray(affine, float)
    inliers = np.asarray(inlier_mask).reshape(-1).astype(bool)
    if affine.shape != (2, 3) or inliers.shape != (tracked,) or not np.isfinite(affine).all():
        result['reason'] = 'invalid_ransac_result'
        return result
    count = int(inliers.sum())
    result.update({'inlier_count': count, 'inlier_fraction': count / tracked})
    if count < LIMITS['min_inliers'] or result['inlier_fraction'] < LIMITS['min_inlier_fraction']:
        result['reason'] = 'insufficient_inliers'
        return result
    spread = np.linalg.svd(x[inliers] - x[inliers].mean(axis=0),
                           compute_uv=False)
    result['inlier_spread_singular_values_m'] = [float(v) for v in spread]
    if spread[0] < .05 or spread[1] / spread[0] < .02:
        result['reason'] = 'degenerate_floor_geometry'
        return result
    u, singular, vt = np.linalg.svd(affine[:, :2])
    rotation = u @ vt
    scale = float(np.mean(singular))
    if np.linalg.det(rotation) <= 0 or not math.isfinite(scale):
        result['reason'] = 'invalid_rotation'
        return result
    step = np.eye(3)
    step[:2, :2], step[:2, 2] = rotation, affine[:, 2]
    # RANSAC estimates a similarity so its residual tests correspondence
    # consistency. The rigid pose used for chaining can disagree when the
    # fitted scale differs from one; record that separately as uncertainty.
    residual = np.linalg.norm(x @ affine[:, :2].T + affine[:, 2] - y, axis=1)
    rigid_residual = np.linalg.norm(x @ rotation.T + affine[:, 2] - y, axis=1)
    result.update({'scale_estimate': scale,
                   'median_inlier_residual_m': float(np.median(residual[inliers])),
                   'median_inlier_rigid_residual_m': float(np.median(rigid_residual[inliers])),
                   'step_translation_m': float(np.linalg.norm(affine[:, 2])),
                   'step_yaw_deg': float(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))),
                   'step_world_to_camera': step.tolist()})
    if not 1 - LIMITS['max_scale_deviation'] <= scale <= 1 + LIMITS['max_scale_deviation']:
        result['reason'] = 'implausible_scale'
    elif result['median_inlier_residual_m'] > LIMITS['max_median_residual_m']:
        result['reason'] = 'high_residual'
    elif result['step_translation_m'] > LIMITS['max_step_m']:
        result['reason'] = 'implausible_step'
    else:
        result['status'] = 'fit'
    return result


def fit_pair(previous_rgb: np.ndarray, current_rgb: np.ndarray) -> dict:
    """Track lower-image RGB features and fit an adjacent metric planar step."""
    import cv2  # Existing A800 runtime dependency, imported lazily for Mac tests.

    cv2.setRNGSeed(0)
    previous = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    current = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
    band = FLOOR_BAND
    mask = np.zeros(previous.shape, np.uint8)
    mask[band['top']:band['bottom_exclusive'], band['left']:band['right_exclusive']] = 255
    corners = cv2.goodFeaturesToTrack(previous, maxCorners=1000,
                                       qualityLevel=.01, minDistance=4, mask=mask)
    if corners is None:
        return {'status': 'abstained', 'reason': 'no_floor_features',
                'keypoints': 0, 'tracked_count': 0}
    found, forward_ok, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, corners, None, winSize=(15, 15), maxLevel=2)
    if found is None:
        return {'status': 'abstained', 'reason': 'forward_flow_failed',
                'keypoints': len(corners), 'tracked_count': 0}
    back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, found, None, winSize=(15, 15), maxLevel=2)
    if back is None:
        return {'status': 'abstained', 'reason': 'backward_flow_failed',
                'keypoints': len(corners), 'tracked_count': 0}
    p, q, back = (array.reshape(-1, 2) for array in (corners, found, back))
    keep = ((forward_ok.reshape(-1) == 1) & (backward_ok.reshape(-1) == 1)
            & (np.linalg.norm(back - p, axis=1) < 1)
            & (q[:, 0] >= band['left']) & (q[:, 0] < band['right_exclusive'])
            & (q[:, 1] >= band['top']) & (q[:, 1] < band['bottom_exclusive']))
    p, q = p[keep], q[keep]
    if len(p) < LIMITS['min_tracks']:
        return {'status': 'abstained', 'reason': 'insufficient_tracks',
                'keypoints': len(corners), 'tracked_count': len(p)}
    x, y = ground_points(p), ground_points(q)
    affine, inliers = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=.15,
        maxIters=2000, confidence=.999)
    return assess_pair(affine, inliers, x, y, len(corners))


def authenticated_source(source: Path):
    root, manifest, video, images, frames = read_source(source)
    camera = manifest.get('camera', {})
    profile = SOURCE_PROFILES.get(root.name)
    if (profile is None or manifest.get('route') != profile[0]
            or len(images) != profile[1] or len(frames) != profile[1]
            or camera.get('width') != 320 or camera.get('height') != 240
            or camera.get('fov_degrees') != 90):
        raise ValueError('expected authenticated room_video or loop_dev RGB route')
    return root, manifest, video, images, frames


def frame_lineage(frames: list[dict]) -> list[dict]:
    return [{'index': i, 'tic': frame['tic'], 'time_seconds': frame['time_seconds'],
             'source_file': frame['file'], 'source_rgb_sha256': frame['rgb_sha256']}
            for i, frame in enumerate(frames)]


def estimate_edges(images: list[bytes]) -> tuple[list[dict], str]:
    edges = []
    world_to_camera = np.eye(3)
    contiguous = True
    for index in range(len(images) - 1):
        previous = np.frombuffer(images[index], np.uint8).reshape(240, 320, 3)
        current = np.frombuffer(images[index + 1], np.uint8).reshape(240, 320, 3)
        edge = {'from_index': index, 'to_index': index + 1,
                **fit_pair(previous, current)}
        if edge['status'] == 'fit' and contiguous:
            world_to_camera = compose_world_to_camera(
                world_to_camera, np.asarray(edge['step_world_to_camera']))
            edge['camera_center_m'] = camera_center(world_to_camera)
            edge['chained_world_to_camera'] = world_to_camera.tolist()
        else:
            contiguous = False
            edge['camera_center_m'] = None
            edge['chained_world_to_camera'] = None
        edges.append(edge)
    return edges, ('pose_diagnostic_complete' if contiguous
                   else 'abstained_unresolved_edge')


def run(source: Path, output: Path) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    root, _, video, images, frames = authenticated_source(source)
    edges, outcome = estimate_edges(images)
    record = {'schema': SCHEMA, 'status': 'complete', 'outcome': outcome,
              'claim': CLAIM, 'source_path': str(root),
              'source_manifest_sha256': sha(root / 'manifest.json'),
              'source_video_sha256': sha(video), 'frames': frame_lineage(frames),
              'camera': CAMERA, 'priors': PRIORS, 'floor_band': FLOOR_BAND,
              'limits': LIMITS, 'edges': edges,
              'elapsed_seconds': time.perf_counter() - started,
              'limitations': ['upright camera and flat floor are priors, not observed facts',
                              'the lower image band can include non-floor surfaces',
                              'adjacent residuals do not bound accumulated pose drift',
                              'no fused scene or held-out geometry is produced']}
    artifact = output / 'artifact.json'
    artifact.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps({
        'schema': SCHEMA, 'outputs_sha256': {'artifact.json': sha(artifact)}},
        sort_keys=True, indent=2) + '\n')
    return {'status': record['status'], 'outcome': outcome,
            'fitted_edges': sum(edge['status'] == 'fit' for edge in edges),
            'edge_count': len(edges), 'elapsed_seconds': record['elapsed_seconds']}


def check(output: Path) -> dict:
    output = Path(output).resolve()
    checks = {}
    try:
        entries = list(output.iterdir())
        checks['inventory'] = {path.name for path in entries} == {'artifact.json', 'manifest.json'} and all(
            path.is_file() and not path.is_symlink() for path in entries)
        manifest = json.loads((output / 'manifest.json').read_text())
        record = json.loads((output / 'artifact.json').read_text())
        checks['schema'] = manifest.get('schema') == record.get('schema') == SCHEMA
        checks['artifact_hash'] = manifest.get('outputs_sha256') == {
            'artifact.json': sha(output / 'artifact.json')}
        checks['parameters'] = (record.get('camera') == CAMERA
                                and record.get('priors') == PRIORS
                                and record.get('floor_band') == FLOOR_BAND
                                and record.get('limits') == LIMITS
                                and record.get('claim') == CLAIM)
        root, _, video, images, frames = authenticated_source(Path(record['source_path']))
        checks['source'] = (record['source_path'] == str(root)
                            and record['source_manifest_sha256'] == sha(root / 'manifest.json')
                            and record['source_video_sha256'] == sha(video)
                            and record['frames'] == frame_lineage(frames))
        expected_edges, expected_outcome = estimate_edges(images)
        checks['recomputed_poses'] = (record.get('edges') == expected_edges
                                      and record.get('outcome') == expected_outcome)
        checks['status'] = record.get('status') == 'complete'
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError) as exc:
        checks['read_and_recompute'] = False
        return {'schema': SCHEMA, 'passed': False, 'checks': checks,
                'error': f'{type(exc).__name__}: {exc}'}
    return {'schema': SCHEMA, 'passed': all(checks.values()), 'checks': checks,
            'outcome': record['outcome']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_cmd = sub.add_parser('run')
    run_cmd.add_argument('source', type=Path)
    run_cmd.add_argument('output', type=Path)
    check_cmd = sub.add_parser('check')
    check_cmd.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.source, args.output) if args.command == 'run' else check(args.output)
    print(json.dumps(result, sort_keys=True))
    if args.command == 'check' and not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
