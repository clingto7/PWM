"""Per-frame floor evidence audit for room-video fusion.

python -m experiments.indoor_static.room_video_fusion {run,check} VO WINDOWS OUTPUT
Optional --masks DIR contains NNN/{association,proposals} for checked windows.
Every selected view is audited. Local floor agreement cannot establish global accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import da3_window_pose as pilot
from . import room_video_floor_vo as vo

QUALITY_GATES = {'training_cell_p75_m': .15,
                 'minimum_supported_cells': 6,
                 'minimum_pixels_per_cell_per_split': 4,
                 'floor_holdout_p90_m': .25,
                 'minimum_upper_samples_per_half': 16}


def project(depth, intrinsic, pose, excluded):
    """Estimate metric scale on alternating columns, validate on the other half."""
    h, w = depth.shape
    if excluded.shape != depth.shape or not np.allclose(intrinsic[2], [0, 0, 1]):
        raise ValueError('incompatible mask or non-pinhole intrinsics')
    v, u = np.mgrid[4:h:8, 4:w:8]
    keep = ~excluded[v, u]
    v, u = v[keep], u[keep]
    # Require samples outside the calibration band on both sides of the view.
    upper_counts = [int(np.sum((v < h/2) & (u >= side*w/2) & (u < (side+1)*w/2)))
                    for side in range(2)]
    stats = {'upper_samples_per_half': upper_counts}
    if min(upper_counts) < QUALITY_GATES['minimum_upper_samples_per_half']:
        raise FloorRejection('upper_coverage', 'insufficient upper-view coverage', stats)
    pixels = np.column_stack((u, v, np.ones(len(u))))
    rays = np.einsum('ij,nj->ni', np.linalg.inv(intrinsic), pixels)
    camera = rays * depth[v, u, None]
    if not np.isfinite(camera).all() or np.any(depth[v, u] <= 0):
        raise ValueError('invalid sampled depth or intrinsics')
    eye = vo.PRIORS['eye_height_m']
    floor = (v >= .70*h) & (v < .96*h) & (camera[:, 1] > 0)
    train = floor & ((u // 8) % 2 == 0)
    valid = floor & ~train
    # Give each spatial cell one vote. Classify cells using fit pixels only.
    # A wall patch may agree at one row, so require two rows per supported cell.
    cells = (u * 4 // w) + 4 * (v >= .83*h)
    minimum = QUALITY_GATES['minimum_pixels_per_cell_per_split']
    evidence = []
    heights = []
    for i in range(8):
        fit = train & (cells == i)
        test = valid & (cells == i)
        supported = fit.sum() >= minimum and len(np.unique(v[fit])) >= 2
        height = float(np.median(camera[fit, 1])) if supported else None
        heights.append(height)
        evidence.append(dict(cell=i, fit_samples=int(fit.sum()), test_samples=int(test.sum()),
                             training_height=height))
    stats['cells'] = evidence

    def reject(stage, reason):
        raise FloorRejection(stage, reason, stats)

    if not any(x is not None for x in heights):
        reject('floor_coverage', 'insufficient floor coverage')
    initial = eye / np.median([x for x in heights if x is not None])
    stats['initial_scale'] = float(initial)
    selected = []
    for i, height in enumerate(heights):
        if height is None:
            continue
        residual = abs(camera[train & (cells == i), 1] * initial - eye)
        error = float(np.percentile(residual, 75))
        evidence[i]['training_p75_m'] = error
        if error <= QUALITY_GATES['training_cell_p75_m']:
            selected.append(i)
    stats['selected_cells'] = selected
    if len(selected) < QUALITY_GATES['minimum_supported_cells'] or len({i % 4 for i in selected}) < 4:
        reject('floor_coverage', 'insufficient consensus floor coverage')
    scale = eye / np.median([heights[i] for i in selected])
    camera *= scale
    train &= np.isin(cells, selected)
    valid &= np.isin(cells, selected)
    stats.update(scale=float(scale), fit_samples=int(train.sum()), test_samples=int(valid.sum()))
    for i in selected:
        test = valid & (cells == i)
        if test.sum() < minimum or len(np.unique(v[test])) < 2:
            reject('floor_coverage', 'insufficient validation coverage')
        evidence[i]['test_p90_m'] = float(np.percentile(abs(camera[test, 1] - eye), 90))
    p90 = float(np.percentile(abs(camera[valid, 1] - eye), 90))
    stats['floor_p90_m'] = p90
    if (max(evidence[i]['test_p90_m'] for i in selected) > QUALITY_GATES['floor_holdout_p90_m']
            or p90 > QUALITY_GATES['floor_holdout_p90_m']):
        reject('floor_validation', 'held-out floor residual exceeds gate')
    planar = np.column_stack((camera[:, 0], camera[:, 2], np.ones(len(u))))
    world = np.einsum('ij,nj->ni', np.linalg.inv(pose), planar)
    xyz = np.column_stack((world[:, 0], eye-camera[:, 1], world[:, 1]))
    return xyz.astype(np.float32), stats


class FloorRejection(ValueError):
    def __init__(self, stage, reason, evidence):
        super().__init__(reason)
        self.stage = stage
        self.evidence = evidence


def reconstruct(vo_dir, windows, masks=None):
    audit = vo.check(vo_dir)
    if not audit['passed'] or audit['outcome'] != 'pose_diagnostic_complete':
        raise ValueError('floor VO failed authentication or lacks contiguous poses')
    poses = json.loads((vo_dir/'artifact.json').read_text())
    run = pilot.check(windows)
    if (poses['source_video_sha256'] != run['source']['video_sha256']
            or poses['source_manifest_sha256'] != run['source']['manifest_sha256']):
        raise ValueError('window predictions and poses have different sources')
    records, seen = [], set()
    mask_provenance = {}
    mask_windows = set() if masks is None else {p.name for p in masks.iterdir()}
    names = {f'{i:03d}' for i in range(len(run['windows']))}
    if masks is not None and (not mask_windows or mask_windows - names):
        raise ValueError('unexpected or empty mask window inventory')
    for wi, window in enumerate(run['windows']):
        name = f'{wi:03d}'
        folder = windows/'windows'/name
        obs = folder/'observation'
        metadata = json.loads((obs/'run.json').read_text())
        if metadata['input']['manifest_sha256'] != window['rgb_manifest_sha256']:
            raise ValueError('prediction input differs from verified window RGB')
        aligned = None
        if name in mask_windows:
            from .da3_scene_builder import _association_mask_binding
            aligned, mask_provenance[name] = _association_mask_binding(masks/name/'association', masks/name/'proposals',
                                                   folder/'rgb', obs, metadata)
        with np.load(obs/'prediction.npz', allow_pickle=False) as data:
            depths, ks = data['depth'], data['intrinsics']
            for local, index in enumerate(window['selected_source_indices']):
                # Prefer a checked mask over an unmasked duplicate.
                if index in seen or (aligned is None and any(
                        index in run['windows'][int(n)]['selected_source_indices'] for n in mask_windows)):
                    continue
                seen.add(index)
                pose = np.eye(3) if index == 0 else poses['edges'][index-1]['chained_world_to_camera']
                mask = np.zeros(depths[local].shape, bool) if aligned is None else aligned[local]
                try:
                    cloud, stats = project(depths[local], ks[local], pose, mask)
                    stats.update(accepted=True, failure_stage=None)
                    point_count = len(cloud)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    stats = dict(getattr(exc, 'evidence', {}), accepted=False,
                                 failure_stage=getattr(exc, 'stage', 'projection'), reason=str(exc))
                    point_count = 0
                records.append(dict(stats, window=wi, local_index=local, source_index=index,
                                    tic=poses['frames'][index]['tic'],
                                    time_seconds=poses['frames'][index]['time_seconds'],
                                    source_rgb_sha256=poses['frames'][index]['source_rgb_sha256'],
                                    points=point_count, mask_applied=aligned is not None,
                                    excluded_pixels=int(mask.sum())))
    if seen != set(pilot.select_indices(302)):
        raise ValueError('incomplete route sample coverage')
    return None, {
        'schema': 'pwm.room-video-floor-fusion.v2', 'status': 'abstained',
        'claim': 'floor_diagnostic_only',
        'failure_stage': ('frame_validation' if any(not r['accepted'] for r in records)
                          else 'global_consistency_unverified'),
        'source_video_sha256': poses['source_video_sha256'],
        'source_manifest_sha256': poses['source_manifest_sha256'],
        'axes': ['first_camera_right', 'up_from_floor', 'first_camera_forward'],
        'units': 'm', 'quality_gates': QUALITY_GATES,
        'sampling': {'grid_stride_px': 8, 'grid_origin_px': [4, 4],
                     'fit': 'even sampled columns', 'validation': 'odd sampled columns',
                     'cell_row_boundaries_height_fraction': [.70, .83, .96],
                     'cell_columns': 4, 'minimum_distinct_rows_per_split': 2},
        'limitations': ['floor and camera height are generic priors',
                        'adjacent VO agreement does not bound accumulated trajectory drift',
                        'cross-view surface agreement and navigability are not established',
                        'unmasked frames can contain movable objects',
                        'a broad horizontal object can mimic the floor',
                        'validation pixels share a depth prediction with training pixels',
                        'per-frame scaling can conceal window depth-scale drift'],
        'mask_evidence': mask_provenance, 'vo_sha256': vo.sha(vo_dir/'artifact.json'),
        'window_manifest_sha256': vo.sha(windows/'manifest.json'), 'frames': records}


def execute(command, vo_dir, windows, output, masks=None):
    _, expected = reconstruct(vo_dir, windows, masks)
    serialized = json.dumps(expected, indent=2, allow_nan=False)+'\n'
    if command == 'run':
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('output must be empty')
        (output/'fusion.json').write_text(serialized)
    elif command == 'check':
        if {p.name for p in output.iterdir()} != {'fusion.json'}:
            raise ValueError('unexpected fusion inventory')
        if (output/'fusion.json').is_symlink() or (output/'fusion.json').read_bytes() != serialized.encode():
            raise ValueError('floor audit differs from authenticated reconstruction')
    else:
        raise ValueError('unknown command')
    return {'claim': expected['claim'], 'failure_stage': expected['failure_stage'], 'points': 0, 'frames': len(expected['frames'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'check'])
    for arg in ('vo_dir', 'windows', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--masks', type=Path)
    print(json.dumps(execute(**vars(parser.parse_args()))))
