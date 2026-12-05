"""Issue #41 first-stage pilot: independently observe and align DA3 route windows.

This writes pose diagnostics only. It does not fuse windows into a scene and
uses no engine pose, map, or geometry truth.
"""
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
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.first_person.video import read_source
from experiments.indoor_static import da3_observation
from experiments.indoor_static.da3_floor_support import fit_floor_support
from experiments.indoor_static.da3_geometry import camera_centers_shared_world

SCHEMA = 'pwm.da3-window-pose-pilot.v1'
STRIDE = 5
WINDOW_MAX = 12
WINDOW_OVERLAP = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_indices(frame_count: int, stride: int = STRIDE) -> list[int]:
    if frame_count < 2 or stride < 1:
        raise ValueError('source must contain at least two frames and stride must be positive')
    indices = list(range(0, frame_count, stride))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return indices


def plan_windows(indices: list[int], max_frames: int = WINDOW_MAX,
                 overlap: int = WINDOW_OVERLAP) -> list[list[int]]:
    if not indices or max_frames < 2 or overlap < 1 or overlap >= max_frames:
        raise ValueError('invalid window plan parameters')
    if len(set(indices)) != len(indices) or any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError('selected indices must be unique and chronological')
    windows, start = [], 0
    while len(indices) - start > max_frames:
        remaining = len(indices) - start
        # If a full window would leave only 1..overlap new frames, shorten it
        # so the final window can retain exactly `overlap` shared frames.
        take = (remaining - max_frames + overlap
                if 0 < remaining - max_frames <= overlap
                else max_frames)
        windows.append(indices[start:start + take])
        start += take - overlap
    windows.append(indices[start:])
    if any(len(w) > max_frames or len(set(w)) != len(w) for w in windows):
        raise AssertionError('window plan exceeds constraints')
    if sorted(set(i for w in windows for i in w)) != indices:
        raise AssertionError('window plan failed coverage')
    for left, right in zip(windows, windows[1:]):
        if left[-overlap:] != right[:overlap]:
            raise AssertionError('adjacent windows do not have the requested overlap')
    return windows


def fit_similarity_2d(source: np.ndarray, target: np.ndarray) -> dict:
    """Fit target ~= scale * source @ R + translation, with det(R)=+1."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or len(source) < 3:
        return {'status': 'abstained', 'reason': 'insufficient_overlap', 'count': int(len(source))}
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        return {'status': 'abstained', 'reason': 'non_finite_overlap', 'count': int(len(source))}
    xs, xt = source.mean(axis=0), target.mean(axis=0)
    a, b = source - xs, target - xt
    singular = np.linalg.svd(a, compute_uv=False)
    baseline = float(np.median(np.linalg.norm(a, axis=1)))
    if len(singular) < 2 or singular[0] < 0.05 or singular[1] / max(singular[0], 1e-12) < 0.025:
        return {'status': 'abstained', 'reason': 'degenerate_overlap_geometry',
                'count': int(len(source)), 'baseline_m': baseline,
                'singular_values': singular.tolist()}
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(2)
    correction[-1, -1] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    rotation = u @ correction @ vt
    variance = float(np.sum(a * a))
    scale = float(np.sum((a @ rotation) * b) / variance)
    translation = xt - scale * (xs @ rotation)
    fitted = scale * (source @ rotation) + translation
    residuals = np.linalg.norm(fitted - target, axis=1)
    rms = float(np.sqrt(np.mean(residuals ** 2)))
    reason = None
    if not 0.5 <= scale <= 2.0:
        reason = 'implausible_relative_scale'
    elif baseline < 0.05:
        reason = 'insufficient_baseline'
    elif rms > 0.75:
        reason = 'high_alignment_residual'
    return {'status': 'aligned' if reason is None else 'abstained', 'reason': reason,
            'count': int(len(source)), 'rotation': rotation.tolist(),
            'translation_m': translation.tolist(), 'scale': scale,
            'baseline_m': baseline, 'residual_rms_m': rms,
            'residual_median_m': float(np.median(residuals)),
            'determinant': float(np.linalg.det(rotation))}


def _floor_xy(extrinsics: np.ndarray, support) -> np.ndarray:
    centers = camera_centers_shared_world(extrinsics) * support.scale
    normal = np.asarray(support.plane[:3], dtype=float)
    normal /= np.linalg.norm(normal)
    axis = np.array([1.0, 0.0, 0.0])
    axis -= normal * float(axis @ normal)
    if np.linalg.norm(axis) < 1e-6:
        axis = np.array([0.0, 0.0, 1.0])
        axis -= normal * float(axis @ normal)
    axis /= np.linalg.norm(axis)
    # Match the scene builder's floor basis orientation.
    second = np.cross(axis, normal)
    second /= np.linalg.norm(second)
    return np.stack((centers @ axis, centers @ second), axis=1)


def _write_rgb_observation(camera: dict, selected, source_frames, images, folder: Path):
    folder.mkdir(parents=True)
    records = []
    width, height = camera['width'], camera['height']
    for local_index, source_index in enumerate(selected):
        raw = images[source_index]
        name = f'{local_index:05d}.ppm'
        data = f'P6\n{width} {height}\n255\n'.encode() + raw
        (folder / name).write_bytes(data)
        src = source_frames[source_index]
        records.append({'file': name, 'sha256': hashlib.sha256(data).hexdigest(),
                        'tic': src['tic'], 'time_seconds': src['time_seconds'],
                        'source_index': source_index, 'source_file': src['file'],
                        'source_rgb_sha256': src['rgb_sha256']})
    manifest = {'schema': 'pwm.rgb-observation.v1', 'camera': camera,
                'frames': records, 'route': 'issue41-window-pose-pilot', 'actions': []}
    path = folder / 'manifest.json'
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    return manifest


def verify_window_lineage(rgb_dir: Path, rgb_manifest: dict, indices: list[int],
                          source_frames: list[dict], images: list[bytes]) -> None:
    if [f.get('source_index') for f in rgb_manifest.get('frames', [])] != indices:
        raise ValueError('window RGB lineage indices mismatch')
    for local, source_index in enumerate(indices):
        entry = rgb_manifest['frames'][local]
        if (entry.get('source_rgb_sha256') != source_frames[source_index]['rgb_sha256']
                or entry.get('tic') != source_frames[source_index]['tic']
                or entry.get('source_file') != source_frames[source_index]['file']
                or entry.get('time_seconds') != source_frames[source_index]['time_seconds']):
            raise ValueError('window source frame lineage mismatch')
        ppm = Path(rgb_dir) / entry['file']
        if (sha256(ppm) != entry['sha256']
                or ppm.read_bytes().split(b'\n', 3)[-1] != images[source_index]):
            raise ValueError('window source pixels/hash mismatch')


def run(observations: Path, output: Path, weights: Path, device: str):
    observations, output, weights = map(lambda p: Path(p).resolve(), (observations, output, weights))
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    if device not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    output.mkdir(parents=True, exist_ok=True)
    record = {'schema': SCHEMA, 'status': 'running', 'stage': 'source_validation'}
    (output / 'manifest.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    started = time.perf_counter()
    stage = 'source_validation'
    try:
        source, manifest, video, images, source_frames = read_source(observations)
        chosen = select_indices(len(images))
        windows = plan_windows(chosen)
        if not weights.is_dir() or not (weights / 'model.safetensors').is_file():
            raise ValueError('DA3 local weights required; no model download is permitted')
        window_records = []
        stage = 'window_observation'
        for wi, indices in enumerate(windows):
            folder = output / 'windows' / f'{wi:03d}'
            rgb_dir = folder / 'rgb'
            adapted = _write_rgb_observation(manifest['camera'], indices, source_frames, images, rgb_dir)
            observation_output = folder / 'observation'
            da3_observation.run(rgb_dir, observation_output, weights, device)
            checked = da3_observation.check(observation_output)
            with np.load(observation_output / 'prediction.npz', allow_pickle=False) as arrays:
                support = fit_floor_support(arrays['depth'], arrays['intrinsics'], arrays['extrinsics'])
                coords = _floor_xy(arrays['extrinsics'], support)
            window_records.append({'index': wi, 'selected_source_indices': indices,
                'rgb_manifest_sha256': sha256(rgb_dir / 'manifest.json'),
                'observation_run_sha256': sha256(observation_output / 'run.json'),
                'observation_prediction_sha256': sha256(observation_output / 'prediction.npz'),
                'calibration': {'method': 'fit_floor_support_rgb_depth_eye_height_prior',
                    'scale': support.scale, 'plane': support.plane.tolist(),
                    'model_camera_height': support.model_camera_height,
                    'residual_median': support.residual_median, 'residual_p95': support.residual_p95},
                'camera_centers_floor_xy_m': coords.tolist(),
                'observation_status': checked['status']})
        alignments = []
        for wi in range(len(window_records) - 1):
            left, right = window_records[wi], window_records[wi + 1]
            common = sorted(set(left['selected_source_indices']) & set(right['selected_source_indices']))
            li = [left['selected_source_indices'].index(x) for x in common]
            ri = [right['selected_source_indices'].index(x) for x in common]
            fit = fit_similarity_2d(np.asarray(right['camera_centers_floor_xy_m'])[ri],
                                    np.asarray(left['camera_centers_floor_xy_m'])[li])
            alignments.append({'from_window': wi + 1, 'to_window': wi,
                'overlap_source_indices': common, 'transform_convention': 'from_window_xy_to_to_window_xy',
                **fit})
        record = {'schema': SCHEMA, 'status': 'complete', 'stage': 'pose_diagnostics',
            'claim': 'independent_window_pose_diagnostics_only',
            'source': {'directory': str(source), 'manifest_sha256': sha256(source / 'manifest.json'),
                'video_file': video.name, 'video_sha256': sha256(video),
                'frame_count': len(source_frames), 'camera': manifest['camera'],
                'frames': source_frames},
            'selection': {'policy': 'chronological_stride_plus_final', 'stride': STRIDE,
                'selected_indices': chosen, 'windows': windows, 'max_frames': WINDOW_MAX,
                'overlap': WINDOW_OVERLAP},
            'model': {'weights_path': str(weights), 'weight_sha256': sha256(weights / 'model.safetensors'),
                'device': device}, 'windows': window_records, 'alignments': alignments,
            'timing_s': {'total': time.perf_counter() - started}}
        _write_inventory(output, record)
        check(output)
        return record
    except Exception as exc:
        record.update({'status': 'failed', 'stage': locals().get('stage', 'source_validation'),
                       'failure': {'type': type(exc).__name__, 'reason': str(exc)},
                       'timing_s': {'total': time.perf_counter() - started}})
        _write_inventory(output, record)
        raise


def _inventory(root: Path):
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name != 'manifest.json'}


def _write_inventory(root: Path, record: dict):
    record['outputs_sha256'] = _inventory(root)
    (root / 'manifest.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')


def _validate_selection_record(selection: dict, selected: list[int], windows: list[list[int]]) -> None:
    expected = {'policy': 'chronological_stride_plus_final', 'stride': STRIDE,
                'selected_indices': selected, 'windows': windows,
                'max_frames': WINDOW_MAX, 'overlap': WINDOW_OVERLAP}
    if selection != expected:
        raise ValueError('source selection/window policy mismatch')


def check(output: Path):
    output = Path(output).resolve()
    record = json.loads((output / 'manifest.json').read_text())
    if record.get('schema') != SCHEMA or record.get('status') != 'complete':
        raise ValueError('pilot output is not complete')
    if _inventory(output) != record.get('outputs_sha256'):
        raise ValueError('output inventory hash mismatch')
    src = Path(record['source']['directory'])
    source, manifest, video, images, frames = read_source(src)
    if (str(source) != record['source']['directory'] or sha256(src / 'manifest.json') != record['source']['manifest_sha256']
            or video.name != record['source']['video_file'] or sha256(video) != record['source']['video_sha256']
            or frames != record['source']['frames']):
        raise ValueError('source lineage mismatch')
    selected = select_indices(len(frames))
    windows = plan_windows(selected)
    _validate_selection_record(record.get('selection', {}), selected, windows)
    model = record.get('model', {})
    weights_path = Path(model.get('weights_path', ''))
    if (model.get('device') not in ('cpu', 'cuda') or not weights_path.is_dir()
            or not (weights_path / 'model.safetensors').is_file()
            or sha256(weights_path / 'model.safetensors') != model.get('weight_sha256')):
        raise ValueError('recorded model weights or device mismatch')
    if len(record.get('windows', [])) != len(windows):
        raise ValueError('window record count mismatch')
    recomputed = []
    for wi, indices in enumerate(windows):
        folder = output / 'windows' / f'{wi:03d}'
        rgb = folder / 'rgb'
        rgb_manifest = json.loads((rgb / 'manifest.json').read_text())
        if rgb_manifest['camera'] != manifest['camera']:
            raise ValueError(f'window {wi} RGB lineage mismatch')
        verify_window_lineage(rgb, rgb_manifest, indices, frames, images)
        result = da3_observation.check(folder / 'observation')
        observation_model = result.get('model', {})
        if (observation_model.get('weights_path') != str(weights_path)
                or observation_model.get('weight_sha256') != model.get('weight_sha256')
                or observation_model.get('device') != model.get('device')):
            raise ValueError(f'window {wi} model metadata mismatch')
        if sha256(rgb / 'manifest.json') != record['windows'][wi]['rgb_manifest_sha256']:
            raise ValueError(f'window {wi} manifest hash mismatch')
        if (sha256(folder / 'observation/run.json') != record['windows'][wi]['observation_run_sha256']
                or sha256(folder / 'observation/prediction.npz') != record['windows'][wi]['observation_prediction_sha256']):
            raise ValueError(f'window {wi} observation hash mismatch')
        with np.load(folder / 'observation/prediction.npz', allow_pickle=False) as data:
            support = fit_floor_support(data['depth'], data['intrinsics'], data['extrinsics'])
            coords = _floor_xy(data['extrinsics'], support)
        saved = record['windows'][wi]
        if saved.get('index') != wi or saved.get('selected_source_indices') != indices:
            raise ValueError(f'window {wi} record lineage mismatch')
        if saved['observation_status'] != result['status'] or not np.allclose(coords, saved['camera_centers_floor_xy_m'], atol=1e-8, rtol=0):
            raise ValueError(f'window {wi} calibration/camera centers mismatch')
        calibration = saved['calibration']
        expected_calibration = {'scale': support.scale, 'plane': support.plane.tolist(),
            'model_camera_height': support.model_camera_height,
            'residual_median': support.residual_median, 'residual_p95': support.residual_p95}
        for key, value in expected_calibration.items():
            if not np.allclose(calibration[key], value, atol=1e-8, rtol=0):
                raise ValueError(f'window {wi} floor calibration mismatch')
        recomputed.append(coords)
    alignments = []
    for wi in range(len(windows) - 1):
        common = sorted(set(windows[wi]) & set(windows[wi + 1]))
        li = [windows[wi].index(x) for x in common]
        ri = [windows[wi + 1].index(x) for x in common]
        alignments.append({'from_window': wi + 1, 'to_window': wi,
            'overlap_source_indices': common,
            'transform_convention': 'from_window_xy_to_to_window_xy',
            **fit_similarity_2d(recomputed[wi + 1][ri], recomputed[wi][li])})
    if len(record['alignments']) != len(alignments):
        raise ValueError('alignment count mismatch')
    for saved, fit in zip(record['alignments'], alignments):
        if set(saved) != set(fit):
            raise ValueError('alignment metadata keys mismatch')
        for key in fit:
            a, b = saved.get(key), fit[key]
            if isinstance(b, (float, int)):
                if not math.isclose(a, b, rel_tol=0, abs_tol=1e-8):
                    raise ValueError('alignment diagnostics mismatch')
            elif isinstance(b, list):
                if not np.allclose(a, b, atol=1e-8, rtol=0):
                    raise ValueError('alignment diagnostics mismatch')
            elif a != b:
                raise ValueError('alignment diagnostics mismatch')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    rp = sub.add_parser('run')
    rp.add_argument('ffv1_observation_package', type=Path)
    rp.add_argument('output_dir', type=Path)
    rp.add_argument('--weights', required=True, type=Path)
    rp.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    cp = sub.add_parser('check')
    cp.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    result = run(args.ffv1_observation_package, args.output_dir, args.weights, args.device) if args.command == 'run' else check(args.output_dir)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
