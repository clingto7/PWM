"""Source-only, held-out scale audit for the 302-frame room video.

Fit one positive depth scale per DA3 window from checked floor observations
and identical RGB frames in adjacent windows. This is a diagnostic: passing
scale checks alone cannot establish a trusted camera route or scene.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import da3_window_pose as pilot
from . import room_video_floor_vo as vo
from .room_video_fusion import FloorRejection, project

SCHEMA = 'pwm.room-video-window-scale.v1'
GATES = {'floor_holdout_p90_m': .25, 'overlap_holdout_p90_fraction': .02,
         'minimum_floor_train_per_window': 1, 'minimum_overlap_train_per_boundary': 2}


def _read_windows(root: Path, manifest: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    arrays = []
    for wi in range(len(manifest['windows'])):
        path = root / 'windows' / f'{wi:03d}' / 'observation' / 'prediction.npz'
        with np.load(path, allow_pickle=False) as data:
            arrays.append((data['depth'], data['intrinsics']))
    return arrays


def reconstruct(vo_dir: Path, windows: Path) -> dict:
    pose_check = vo.check(vo_dir)
    if not pose_check['passed'] or pose_check['outcome'] != 'pose_diagnostic_complete':
        raise ValueError('floor VO failed authentication or is incomplete')
    pose = json.loads((vo_dir / 'artifact.json').read_text())
    pilot.check(windows)
    manifest = json.loads((windows / 'manifest.json').read_text())
    if (pose['source_video_sha256'] != manifest['source']['video_sha256']
            or pose['source_manifest_sha256'] != manifest['source']['manifest_sha256']):
        raise ValueError('floor VO and DA3 windows have different source videos')
    if len(pose['frames']) != 302:
        raise ValueError('this audit requires the original 302-frame route')
    arrays = _read_windows(windows, manifest)
    floor = []
    for wi, window in enumerate(manifest['windows']):
        depths, intrinsics = arrays[wi]
        for li, frame in enumerate(window['selected_source_indices']):
            depth = depths[li]
            try:
                _, stats = project(depth, intrinsics[li], np.eye(3),
                                   np.zeros(depth.shape, dtype=bool))
            except FloorRejection:
                continue
            floor.append({'window': wi, 'frame': frame, 'scale': stats['scale'],
                          'split': 'train' if frame % 10 == 0 else 'holdout'})
    overlap = []
    for wi in range(len(arrays) - 1):
        left = manifest['windows'][wi]['selected_source_indices']
        right = manifest['windows'][wi + 1]['selected_source_indices']
        for order, frame in enumerate(sorted(set(left) & set(right))):
            a = arrays[wi][0][left.index(frame)]
            b = arrays[wi + 1][0][right.index(frame)]
            if a.shape != b.shape:
                raise ValueError('duplicate frame depth shapes differ')
            h, w = a.shape
            v, u = np.mgrid[4:h:8, 4:w:8]
            x, y = a[v, u], b[v, u]
            valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
            if valid.sum() < 100:
                raise ValueError('duplicate frame has too few valid depth samples')
            overlap.append({'boundary': wi, 'frame': frame,
                            'left_over_right': float(np.median(x[valid] / y[valid])),
                            'sample_count': int(valid.sum()),
                            'split': 'train' if order % 2 == 0 else 'holdout'})
    floor_train = [row for row in floor if row['split'] == 'train']
    overlap_train = [row for row in overlap if row['split'] == 'train']
    if any(sum(row['window'] == wi for row in floor_train) < GATES['minimum_floor_train_per_window']
           for wi in range(len(arrays))):
        raise ValueError('a window lacks training floor support')
    if any(sum(row['boundary'] == wi for row in overlap_train) < GATES['minimum_overlap_train_per_boundary']
           for wi in range(len(arrays) - 1)):
        raise ValueError('a boundary lacks training duplicate frames')

    def residual(log_scales: np.ndarray) -> np.ndarray:
        return np.array(
            [3 * (log_scales[row['window']] - np.log(row['scale'])) for row in floor_train]
            + [8 * (log_scales[row['boundary'] + 1] - log_scales[row['boundary']]
                    - np.log(row['left_over_right'])) for row in overlap_train])

    result = least_squares(residual, np.log(np.full(len(arrays), 2.5)),
                           loss='soft_l1', f_scale=.1)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('window scale optimization failed')
    scales = np.exp(result.x)
    for row in floor:
        row['height_residual_m'] = float(vo.PRIORS['eye_height_m']
                                         * abs(scales[row['window']] / row['scale'] - 1))
    for row in overlap:
        i = row['boundary']
        row['relative_residual_fraction'] = float(abs(
            (scales[i + 1] / scales[i]) / row['left_over_right'] - 1))
    floor_holdout = [row['height_residual_m'] for row in floor if row['split'] == 'holdout']
    overlap_holdout = [row['relative_residual_fraction'] for row in overlap if row['split'] == 'holdout']
    if not floor_holdout or not overlap_holdout:
        raise ValueError('independent held-out evidence is missing')
    metrics = {'floor_holdout_p90_m': float(np.percentile(floor_holdout, 90)),
               'overlap_holdout_p90_fraction': float(np.percentile(overlap_holdout, 90))}
    passed = all(metrics[key] <= limit for key, limit in GATES.items() if key in metrics)
    return {'schema': SCHEMA, 'status': 'scale_diagnostic_complete' if passed else 'abstained',
            'claim': 'window_scale_diagnostic_only', 'source_video_sha256': pose['source_video_sha256'],
            'source_manifest_sha256': pose['source_manifest_sha256'],
            'vo_sha256': vo.sha(vo_dir / 'artifact.json'),
            'window_manifest_sha256': vo.sha(windows / 'manifest.json'),
            'gates': GATES, 'split': {'floor_train': 'source frame modulo 10 == 0',
                                    'overlap_train': 'even ordinal within each boundary'},
            'fit': {'loss': 'soft_l1', 'f_scale': .1, 'floor_weight': 3,
                    'overlap_weight': 8, 'depth_scales': scales.tolist()},
            'metrics': metrics, 'floor': floor, 'overlap': overlap,
            'limitations': ['floor prior and DA3 depths are source-only estimates',
                            'window scale agreement does not bound camera pose drift',
                            'this artifact cannot authorize scene fusion']}


def execute(command: str, vo_dir: Path, windows: Path, output: Path) -> dict:
    expected = reconstruct(vo_dir, windows)
    payload = (json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if command == 'run':
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('output must be empty')
        (output / 'scale.json').write_bytes(payload)
    elif command == 'check':
        if ({p.name for p in output.iterdir()} != {'scale.json'}
                or (output / 'scale.json').is_symlink()
                or (output / 'scale.json').read_bytes() != payload):
            raise ValueError('scale artifact differs from authenticated reconstruction')
    else:
        raise ValueError('unknown command')
    return {'status': expected['status'], 'metrics': expected['metrics'],
            'scales': expected['fit']['depth_scales']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'check'])
    for name in ('vo_dir', 'windows', 'output'):
        parser.add_argument(name, type=Path)
    print(json.dumps(execute(**vars(parser.parse_args()))))


if __name__ == '__main__':
    main()
