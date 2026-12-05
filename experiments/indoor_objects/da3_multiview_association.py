"""Checked SAM2 proposal to DA3 geometry association artifact.

This stage records per-proposal world geometry and only selects an identity when
independent views agree. It is an association candidate artifact, not a scene or
physics assertion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import da3_mask_proxy, multiview_proposals
from ..indoor_static import da3_geometry, da3_observation

SCHEMA = 'pwm.da3-multiview-association.v1'
CHECK_SCHEMA = 'pwm.da3-multiview-association-check.v1'
MIN_PIXELS = 12


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask.reshape(-1), bitorder='little').tobytes()).hexdigest()


def robust_geometry(mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray,
                    extrinsics: np.ndarray, *, scale: float = 1.0) -> dict:
    """Return robust metric point summaries for one aligned proposal mask."""
    if mask.shape != depth.shape or mask.dtype != np.bool_:
        raise ValueError('mask and depth must share a boolean processed grid')
    y, x = np.nonzero(mask)
    z = depth[y, x].astype(np.float64)
    valid = np.isfinite(z) & (z > 0)
    y, x, z = y[valid], x[valid], z[valid]
    if len(z) < MIN_PIXELS:
        raise ValueError('insufficient finite positive depth in proposal')
    median = float(np.median(z))
    mad = float(np.median(np.abs(z - median)))
    tolerance = max(0.08, 3.5 * 1.4826 * mad)
    keep = np.abs(z - median) <= tolerance
    y, x, z = y[keep], x[keep], z[keep]
    if len(z) < MIN_PIXELS:
        raise ValueError('proposal depth is discontinuous')
    pixels = np.stack((x, y, np.ones_like(x)), axis=1).astype(np.float64)
    rays = pixels @ np.linalg.inv(intrinsics).T
    camera = rays * z[:, None]
    world = da3_geometry.camera_to_shared_world(camera[None], extrinsics[None])[0] * scale
    if not np.isfinite(world).all():
        raise ValueError('non-finite world points')
    low, high = np.percentile(world, [5, 95], axis=0)
    sample_idx = np.linspace(0, len(world) - 1, min(32, len(world)), dtype=np.int64)
    return {'centroid_world': np.median(world, axis=0).tolist(),
            'bounds_world': [low.tolist(), high.tolist()],
            'world_points_sample': world[sample_idx].tolist(),
            'point_count': int(len(world)), 'depth_median': median,
            'depth_mad': mad, 'world_points': world.tolist()}


def _read_inputs(proposal_run: Path, da3_run: Path, rgb_source: Path):
    """Validate local artifact copies; explicit source path remaps copied RGB."""
    proposal_run, da3_run, rgb_source = map(lambda p: Path(p).resolve(),
                                            (proposal_run, da3_run, rgb_source))
    pdoc = json.loads((proposal_run / 'manifest.json').read_text())
    if pdoc.get('schema') != multiview_proposals.SCHEMA:
        raise ValueError('unsupported framewise proposal manifest')
    ddoc = json.loads((da3_run / 'run.json').read_text())
    if (ddoc.get('schema') != da3_observation.SCHEMA or ddoc.get('status') != 'complete'
            or ddoc.get('metric') is not True):
        raise ValueError('DA3 metric observation is incomplete or unchecked')
    # Existing checkers follow source_dir/weights_path recorded on the remote
    # host. Here we independently check the copied artifact bytes and lineages.
    rgb_doc = json.loads((rgb_source / 'manifest.json').read_text())
    frames = rgb_doc.get('frames')
    if rgb_doc.get('schema') != 'pwm.rgb-observation.v1' or rgb_doc.get('mode') != 'sparse-multiview':
        raise ValueError('unsupported sparse RGB manifest')
    order = [{'file': f['file'], 'sha256': f['sha256']} for f in frames]
    if (order != pdoc.get('source_frame_order') or order != ddoc.get('input', {}).get('frames')
            or sha(rgb_source / 'manifest.json') != pdoc.get('source_manifest_sha256')
            or sha(rgb_source / 'manifest.json') != ddoc.get('input', {}).get('manifest_sha256')):
        raise ValueError('RGB manifest hash or ordered frame hashes differ')
    for frame in frames:
        if sha(rgb_source / frame['file']) != frame['sha256']:
            raise ValueError('source RGB frame hash mismatch')
    with np.load(da3_run / 'prediction.npz', allow_pickle=False) as pred:
        if sha(da3_run / 'prediction.npz') != ddoc['outputs']['prediction.npz']['sha256']:
            raise ValueError('DA3 prediction hash mismatch')
        arrays = {key: pred[key] for key in pred.files}
    if len(frames) != len(pdoc.get('frames', [])) or arrays['depth'].shape[0] != len(frames):
        raise ValueError('proposal, RGB and DA3 frame counts differ')
    if not {'depth', 'intrinsics', 'extrinsics', 'processed_images'} <= set(arrays):
        raise ValueError('DA3 processed images are required for exact grid verification')
    for i, row in enumerate(pdoc['frames']):
        path = proposal_run / row['file']
        if sha(path) != row['sha256']:
            raise ValueError('SAM2 proposal archive hash mismatch')
        with np.load(path, allow_pickle=False) as archive:
            multiview_proposals._validate_arrays(archive['masks'], archive['scores'], archive['points_xy'],
                                                 pdoc['camera']['height'], pdoc['camera']['width'])
            if archive['masks'].shape[0] != row['proposal_count']:
                raise ValueError('proposal count differs from manifest')
    return pdoc, ddoc, rgb_doc, arrays


def _pose_diagnostics(extrinsics: np.ndarray) -> dict:
    centers = da3_geometry.camera_centers_shared_world(extrinsics)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    # A large single step relative to the typical trajectory makes temporal
    # geometry association unsafe without an independent pose source.
    median_step = float(np.median(steps)) if len(steps) else 0.0
    jump_limit = max(2.0, 4.0 * median_step)
    jumps = [int(i + 1) for i, d in enumerate(steps) if d > jump_limit]
    return {'camera_centers_world': centers.tolist(), 'step_distances_m': steps.tolist(),
            'median_step_m': median_step, 'jump_limit_m': jump_limit,
            'jump_frame_indices': jumps}


def compute(proposal_run: Path, da3_run: Path, rgb_source: Path) -> dict:
    pdoc, ddoc, rgb_doc, arrays = _read_inputs(proposal_run, da3_run, rgb_source)
    poses = _pose_diagnostics(arrays['extrinsics'])
    input_hashes = {'proposal_manifest_sha256': sha(Path(proposal_run) / 'manifest.json'),
                    'da3_run_sha256': sha(Path(da3_run) / 'run.json'),
                    'da3_prediction_sha256': sha(Path(da3_run) / 'prediction.npz'),
                    'rgb_manifest_sha256': sha(Path(rgb_source) / 'manifest.json'),
                    'sam2_model_sha256': pdoc['sam2']['weights_sha256'],
                    'da3_model_sha256': ddoc['model']['weight_sha256'],
                    'source_frame_order': pdoc['source_frame_order']}
    if da3_mask_proxy.cv2 is None:
        frames = []
        for i, row in enumerate(pdoc['frames']):
            with np.load(Path(proposal_run) / row['file'], allow_pickle=False) as archive:
                masks, scores = archive['masks'], archive['scores']
            frames.append({'frame_index': i, 'source_file': row['source_file'],
                           'source_sha256': row['source_sha256'],
                           'candidates': [{'proposal_index': j, 'mask_sha256': mask_sha(mask),
                                           'sam2_iou_score': float(scores[j]), 'status': 'abstained',
                                           'abstention_reason': 'opencv_unavailable_exact_preprocessing_not_verified'}
                                          for j, mask in enumerate(masks)]})
        return {'schema': SCHEMA, 'status': 'abstained', 'selected': None,
                'abstention_reasons': (['opencv_unavailable_exact_preprocessing_not_verified',
                                        'source_camera_pose_is_unknown',
                                        'da3_camera_trajectory_has_large_discontinuity',
                                        'source_model_checkers_unavailable_for_local_copies']),
                'frames': frames, 'pose_diagnostics': poses,
                'candidate_geometry': 'not_computed_mask_alignment_unverified',
                'association_policy': {'minimum_independent_views': 3,
                                       'selected_view_support': 0,
                                       'required_evidence': ['reprojection_overlap', 'geometric_consistency',
                                                             'independent_view_support']},
                'inputs': {**input_hashes,
                           'local_copy_integrity': 'hashes_and_lineage_checked',
                           'upstream_model_checkers': 'not_run_remote_paths_unavailable'}}
    process_res = int(ddoc['parameters']['process_res'])
    frame_candidates = []
    records = pdoc['frames']
    for i, (frame, row) in enumerate(zip(rgb_doc['frames'], records)):
        with Image.open(Path(rgb_source) / frame['file']) as image:
            source = np.asarray(image.convert('RGB'), dtype=np.uint8)
        expected, first, final = da3_mask_proxy.preprocess_rgb(source, process_res)
        if (arrays['processed_images'].dtype != np.uint8 or
                not np.array_equal(arrays['processed_images'][i], expected)):
            raise ValueError(f'DA3 processed RGB differs from reproduced preprocessing in frame {i}')
        if arrays['depth'][i].shape != expected.shape[:2]:
            raise ValueError(f'DA3 depth grid mismatch in frame {i}')
        with np.load(Path(proposal_run) / row['file'], allow_pickle=False) as archive:
            masks, scores = archive['masks'], archive['scores']
        candidates = []
        for j, mask in enumerate(masks):
            aligned = da3_mask_proxy.align_mask(mask, first, final)
            item = {'proposal_index': j, 'mask_sha256': mask_sha(aligned),
                    'sam2_iou_score': float(scores[j]), 'status': 'candidate'}
            try:
                geom = robust_geometry(aligned, arrays['depth'][i], arrays['intrinsics'][i],
                                       arrays['extrinsics'][i])
                item.update({k: geom[k] for k in ('centroid_world', 'bounds_world', 'world_points_sample', 'point_count',
                                                   'depth_median', 'depth_mad')})
            except ValueError as exc:
                item.update(status='abstained', abstention_reason=str(exc))
            candidates.append(item)
        frame_candidates.append({'frame_index': i, 'source_file': frame['file'],
                                 'source_sha256': frame['sha256'], 'candidates': candidates})
    reasons = []
    if rgb_doc['camera'].get('pose') in (None, '', 'unknown'):
        reasons.append('source_camera_pose_is_unknown')
    if poses['jump_frame_indices']:
        reasons.append('da3_camera_trajectory_has_large_discontinuity')
    # The source provides no externally calibrated pose accuracy. Do not treat
    # model-produced pose fields alone as validated object identity evidence.
    reasons.append('no_independent_pose_accuracy_or_multiview_reprojection_validation')
    return {'schema': SCHEMA, 'status': 'abstained', 'selected': None,
            'abstention_reasons': reasons, 'frames': frame_candidates,
            'pose_diagnostics': poses,
            'association_policy': {'minimum_independent_views': 3,
                                   'selected_view_support': 0,
                                   'required_evidence': ['reprojection_overlap', 'geometric_consistency',
                                                         'independent_view_support']},
            'inputs': input_hashes}


def run(proposal_run: Path, da3_run: Path, rgb_source: Path, output: Path) -> dict:
    output = Path(output)
    if output.exists():
        raise ValueError('output artifact already exists')
    output.mkdir(parents=True)
    artifact = compute(proposal_run, da3_run, rgb_source)
    (output / 'association.json').write_text(json.dumps(artifact, sort_keys=True, indent=2) + '\n')
    return check(output, proposal_run, da3_run, rgb_source)


def check(output: Path, proposal_run: Path, da3_run: Path, rgb_source: Path) -> dict:
    output = Path(output).resolve()
    if output.is_symlink() or not output.is_dir() or {p.name for p in output.iterdir()} != {'association.json'}:
        raise ValueError('association output must contain only association.json')
    actual = json.loads((output / 'association.json').read_text())
    expected = compute(proposal_run, da3_run, rgb_source)
    if actual != expected:
        raise ValueError('association artifact differs from deterministic recomputation')
    return {'schema': CHECK_SCHEMA, 'passed': True, 'status': actual['status'],
            'frame_count': len(actual['frames']),
            'candidate_count': sum(len(f['candidates']) for f in actual['frames']),
            'selected': actual['selected']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('run')
    create.add_argument('--proposals', type=Path, required=True)
    create.add_argument('--da3', type=Path, required=True)
    create.add_argument('--rgb', type=Path, required=True, help='local remapped sparse RGB input directory')
    create.add_argument('--output', type=Path, required=True)
    verify = sub.add_parser('check')
    verify.add_argument('--artifact', type=Path, required=True)
    verify.add_argument('--proposals', type=Path, required=True)
    verify.add_argument('--da3', type=Path, required=True)
    verify.add_argument('--rgb', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'run':
        result = run(args.proposals, args.da3, args.rgb, args.output)
    else:
        result = check(args.artifact, args.proposals, args.da3, args.rgb)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
