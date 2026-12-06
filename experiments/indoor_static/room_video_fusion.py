"""Diagnostic XYZ cloud in first-camera right/up/forward axes, floor at y=0.

python -m experiments.indoor_static.room_video_fusion {run,check} VO WINDOWS OUTPUT
Optional --masks DIR contains NNN/{association,proposals} for checked windows.
Every selected view must pass. Local floor agreement cannot establish global accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import da3_window_pose as pilot
from . import room_video_floor_vo as vo

QUALITY_GATES = {'floor_holdout_p90_m': .25,
                 'minimum_floor_samples_per_quartile': 4,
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
    if any(np.sum((v < h/2) & (u >= side*w/2) & (u < (side+1)*w/2))
           < QUALITY_GATES['minimum_upper_samples_per_half']
           for side in range(2)):
        raise ValueError('insufficient upper-view coverage')
    pixels = np.column_stack((u, v, np.ones(len(u))))
    rays = np.einsum('ij,nj->ni', np.linalg.inv(intrinsic), pixels)
    camera = rays * depth[v, u, None]
    eye = vo.PRIORS['eye_height_m']
    floor = (v >= .70*h) & (v < .96*h) & (camera[:, 1] > 0)
    train = floor & ((u // 8) % 2 == 0)
    valid = floor & ~train
    for samples in (train, valid):
        # Both halves must cover the width, even after applying object masks.
        if any(np.sum(samples & (u >= lo*w/4) & (u < (lo+1)*w/4))
               < QUALITY_GATES['minimum_floor_samples_per_quartile']
               for lo in range(4)):
            raise ValueError('insufficient floor coverage')
    scale = eye / np.median(camera[train, 1])
    camera *= scale
    p90 = float(np.percentile(abs(camera[valid, 1] - eye), 90))
    if not np.isfinite(camera).all() or p90 > QUALITY_GATES['floor_holdout_p90_m']:
        raise ValueError(f'held-out floor residual exceeds {QUALITY_GATES["floor_holdout_p90_m"]} m: {p90}')
    planar = np.column_stack((camera[:, 0], camera[:, 2], np.ones(len(u))))
    world = np.einsum('ij,nj->ni', np.linalg.inv(pose), planar)
    xyz = np.column_stack((world[:, 0], eye-camera[:, 1], world[:, 1]))
    return xyz.astype(np.float32), {'scale': float(scale), 'floor_p90_m': p90,
                                    'fit_samples': int(sum(train)), 'test_samples': int(sum(valid))}


def reconstruct(vo_dir, windows, masks=None):
    audit = vo.check(vo_dir)
    if not audit['passed'] or audit['outcome'] != 'pose_diagnostic_complete':
        raise ValueError('floor VO failed authentication or lacks contiguous poses')
    poses = json.loads((vo_dir/'artifact.json').read_text())
    run = pilot.check(windows)
    if (poses['source_video_sha256'] != run['source']['video_sha256']
            or poses['source_manifest_sha256'] != run['source']['manifest_sha256']):
        raise ValueError('window predictions and poses have different sources')
    records, chunks, seen = [], [], set()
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
                except ValueError as exc:
                    raise ValueError(f'window {wi}, source frame {index}: {exc}') from exc
                chunks.append(cloud)
                records.append(dict(stats, window=wi, local_index=local, source_index=index,
                                    tic=poses['frames'][index]['tic'],
                                    time_seconds=poses['frames'][index]['time_seconds'],
                                    source_rgb_sha256=poses['frames'][index]['source_rgb_sha256'],
                                    points=len(cloud), mask_applied=aligned is not None,
                                    excluded_pixels=int(mask.sum())))
    if seen != set(pilot.select_indices(302)):
        raise ValueError('incomplete route sample coverage')
    return np.concatenate(chunks), {
        'schema': 'pwm.room-video-floor-fusion.v1', 'claim': 'diagnostic_cloud_only',
        'axes': ['first_camera_right', 'up_from_floor', 'first_camera_forward'],
        'units': 'm', 'quality_gates': QUALITY_GATES,
        'limitations': ['floor and camera height are generic priors',
                        'adjacent VO agreement does not bound accumulated trajectory drift',
                        'cross-view surface agreement and navigability are not established',
                        'unmasked frames can contain movable objects'],
        'mask_evidence': mask_provenance, 'vo_sha256': vo.sha(vo_dir/'artifact.json'),
        'window_manifest_sha256': vo.sha(windows/'manifest.json'), 'frames': records}


def execute(command, vo_dir, windows, output, masks=None):
    xyz, expected = reconstruct(vo_dir, windows, masks)
    if command == 'run':
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('output must be empty')
        np.save(output/'xyz.npy', xyz)
        (output/'fusion.json').write_text(json.dumps(expected, indent=2, allow_nan=False)+'\n')
    elif command == 'check':
        if {p.name for p in output.iterdir()} != {'xyz.npy', 'fusion.json'}:
            raise ValueError('unexpected fusion inventory')
        actual = np.load(output/'xyz.npy', allow_pickle=False)
        if (json.loads((output/'fusion.json').read_text()) != expected
                or actual.dtype != xyz.dtype or not np.array_equal(actual, xyz)):
            raise ValueError('cloud or provenance differs from authenticated reconstruction')
    else:
        raise ValueError('unknown command')
    return {'claim': expected['claim'], 'points': len(xyz), 'frames': len(expected['frames'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'check'])
    for arg in ('vo_dir', 'windows', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--masks', type=Path)
    print(json.dumps(execute(**vars(parser.parse_args()))))
