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
MIN_PROPOSAL_IOU = 0.80
MAX_DEPTH_SAMPLES = 4096
MAX_CANDIDATE_EXTENT_M = 3.0
ELIGIBILITY_POLICY = {'minimum_mask_pixels': 24, 'minimum_area_fraction': 0.002,
                      'minimum_fill_fraction': 0.28, 'minimum_aspect_ratio': 0.18,
                      'maximum_aspect_ratio': 5.0, 'minimum_bbox_width_px': 5,
                      'minimum_bbox_height_px': 5, 'maximum_bbox_width_fraction': 0.55,
                      'maximum_bbox_height_fraction': 0.48,
                      'maximum_edge_margin_fraction': 0.01,
                      'minimum_bottom_fraction': 0.58}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask.reshape(-1), bitorder='little').tobytes()).hexdigest()


def candidate_eligibility(mask: np.ndarray) -> dict:
    """Apply objective 2D compactness and lower-frame grounding checks."""
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError('eligibility mask must be a boolean HxW plane')
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    count = len(xs)
    if count == 0:
        return {'eligible': False, 'measurements': {'mask_pixels': 0},
                'abstention_reasons': ['empty_mask']}
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)
    bw, bh = x1-x0, y1-y0
    fill = count / (bw * bh)
    aspect = bw / max(1, bh)
    edge = max(2, int(w * ELIGIBILITY_POLICY['maximum_edge_margin_fraction']))
    reasons = []
    if count < max(ELIGIBILITY_POLICY['minimum_mask_pixels'], int(w*h*ELIGIBILITY_POLICY['minimum_area_fraction'])):
        reasons.append('mask_too_small')
    if x0 < edge or y0 < edge or x1 > w-edge or y1 > h-edge: reasons.append('bbox_near_image_edge')
    if fill < ELIGIBILITY_POLICY['minimum_fill_fraction']: reasons.append('bbox_fill_too_low')
    if bw < ELIGIBILITY_POLICY['minimum_bbox_width_px'] or bh < ELIGIBILITY_POLICY['minimum_bbox_height_px']:
        reasons.append('bbox_too_small')
    if not ELIGIBILITY_POLICY['minimum_aspect_ratio'] <= aspect <= ELIGIBILITY_POLICY['maximum_aspect_ratio']:
        reasons.append('aspect_ratio_out_of_range')
    if bw >= w * ELIGIBILITY_POLICY['maximum_bbox_width_fraction']:
        reasons.append('bbox_too_wide_for_compact_candidate')
    if bh >= h * ELIGIBILITY_POLICY['maximum_bbox_height_fraction']:
        reasons.append('bbox_too_tall_for_compact_candidate')
    bottom_fraction = y1 / h
    if bottom_fraction < ELIGIBILITY_POLICY['minimum_bottom_fraction']:
        reasons.append('candidate_not_grounded_in_lower_image')
    return {'eligible': not reasons,
            'measurements': {'mask_pixels': int(count), 'bbox_xyxy': [x0, y0, x1, y1],
                             'bbox_width_fraction': bw/w, 'bbox_height_fraction': bh/h,
                             'fill_fraction': fill, 'aspect_ratio': aspect,
                             'bottom_fraction': bottom_fraction},
            'abstention_reasons': reasons}


def robust_geometry(mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray,
                    extrinsics: np.ndarray, frame_index: int, *, scale: float = 1.0) -> dict:
    """Return robust metric point summaries for one aligned proposal mask."""
    if mask.shape != depth.shape or mask.dtype != np.bool_:
        raise ValueError('mask and depth must share a boolean processed grid')
    y, x = np.nonzero(mask)
    z = depth[y, x].astype(np.float64)
    valid = np.isfinite(z) & (z > 0)
    y, x, z = y[valid], x[valid], z[valid]
    if len(z) < MIN_PIXELS:
        raise ValueError('insufficient finite positive depth in proposal')
    if len(z) > MAX_DEPTH_SAMPLES:
        sample = np.linspace(0, len(z) - 1, MAX_DEPTH_SAMPLES, dtype=np.int64)
        y, x, z = y[sample], x[sample], z[sample]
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
    poses = np.asarray(extrinsics, dtype=np.float64)
    if poses.ndim != 3 or not 0 <= frame_index < len(poses):
        raise ValueError('full DA3 extrinsics and valid proposal frame index are required')
    # camera_to_shared_world anchors its first pose at frame 0. Supplying the
    # anchor pose and this proposal's pose preserves a common world frame.
    points = np.stack((np.zeros_like(camera), camera), axis=0)
    pair_poses = np.stack((poses[0], poses[frame_index]), axis=0)
    world = da3_geometry.camera_to_shared_world(points, pair_poses)[1] * scale
    if not np.isfinite(world).all():
        raise ValueError('non-finite world points')
    low, high = np.percentile(world, [5, 95], axis=0)
    extent = high - low
    if np.any(extent > MAX_CANDIDATE_EXTENT_M):
        raise ValueError('candidate bounds exceed compact-object extent limit (3.0 m)')
    sample_idx = np.linspace(0, len(world) - 1, min(32, len(world)), dtype=np.int64)
    return {'centroid_world': np.median(world, axis=0).tolist(),
            'bounds_world': [low.tolist(), high.tolist()],
            'world_points_sample': world[sample_idx].tolist(),
            'point_count': int(len(world)), 'depth_median': median,
            'depth_mad': mad}


def _read_inputs(proposal_run: Path, da3_run: Path, rgb_source: Path, *,
                 inspect_unchecked_copies: bool = False):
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
    upstream_checkers = 'passed'
    try:
        multiview_proposals.check(proposal_run, rgb_source)
        da3_observation.check(da3_run)
    except (OSError, ValueError) as exc:
        if not inspect_unchecked_copies:
            raise ValueError(f'upstream input checker failed: {exc}') from exc
        upstream_checkers = f'inspection_only_checker_failure: {type(exc).__name__}: {exc}'
    # Existing checkers follow source_dir/weights_path recorded on the remote
    # host. Here we independently check the copied artifact bytes and lineages.
    rgb_doc = json.loads((rgb_source / 'manifest.json').read_text())
    frames = rgb_doc.get('frames')
    if rgb_doc.get('schema') != 'pwm.rgb-observation.v1' or rgb_doc.get('mode') != 'sparse-multiview':
        raise ValueError('unsupported sparse RGB manifest')
    order = [{'file': f['file'], 'sha256': f['sha256']} for f in frames]
    if (order != pdoc.get('source_frame_order') or order != ddoc.get('input', {}).get('frames')
            or sha(rgb_source / 'manifest.json') != pdoc.get('source_manifest_sha256')
            or sha(rgb_source / 'manifest.json') != ddoc.get('input', {}).get('manifest_sha256')
            or rgb_doc.get('camera') != pdoc.get('camera')
            or rgb_doc.get('camera') != ddoc.get('input', {}).get('camera')):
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
    return pdoc, ddoc, rgb_doc, arrays, upstream_checkers


def _pose_diagnostics(extrinsics: np.ndarray) -> dict:
    centers = da3_geometry.camera_centers_shared_world(extrinsics)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    # A large single step relative to the typical trajectory makes temporal
    # geometry association unsafe without an independent pose source.
    median_step = float(np.median(steps)) if len(steps) else 0.0
    # DA3 multi-view matching is rejected if a sparse step is both physically
    # large and a strong outlier against the observed trajectory.
    jump_limit = max(2.0, 4.0 * median_step)
    jumps = [int(i + 1) for i, d in enumerate(steps) if d > jump_limit]
    return {'camera_centers_world': centers.tolist(), 'step_distances_m': steps.tolist(),
            'median_step_m': median_step, 'jump_limit_m': jump_limit,
            'jump_frame_indices': jumps,
            'discontinuity_rule': 'step_distance_m > max(2.0, 4.0 * median_step_m)'}


def associate_candidates(frames: list[dict], *, minimum_views: int = 3) -> dict:
    """Rank cross-view clusters by metric geometry and SAM2 proposal quality."""
    eligible = [[c for c in frame['candidates'] if c.get('status') == 'candidate'
                 and c.get('sam2_iou_score', 0) >= 0.80] for frame in frames]
    hypotheses = {}
    frame_count = len(frames)
    for source_index, candidates in enumerate(eligible):
        for seed in candidates:
            center = np.asarray(seed['centroid_world'], dtype=np.float64)
            bounds = np.asarray(seed['bounds_world'], dtype=np.float64)
            dims = bounds[1] - bounds[0]
            matches = [(source_index, seed)]
            qualities = [float(seed['sam2_iou_score'])]
            for target_index, target_candidates in enumerate(eligible):
                if target_index == source_index or not target_candidates:
                    continue
                centers = np.asarray([c['centroid_world'] for c in target_candidates], dtype=np.float64)
                extents = np.asarray([np.diff(np.asarray(c['bounds_world']), axis=0)[0]
                                      for c in target_candidates], dtype=np.float64)
                distances = np.linalg.norm(centers - center, axis=1)
                extent_delta = np.max(np.abs(extents - dims), axis=1)
                compatible = (distances <= 0.35) & (extent_delta <= 0.50)
                if not compatible.any():
                    continue
                scores = np.asarray([c['sam2_iou_score'] for c in target_candidates])
                quality = (0.45 * np.exp(-distances / 0.35) +
                           0.25 * np.exp(-extent_delta / 0.35) +
                           0.30 * np.minimum(scores, seed['sam2_iou_score']))
                quality[~compatible] = -1
                winner = int(np.argmax(quality))
                matches.append((target_index, target_candidates[winner]))
                qualities.append(float(quality[winner]))
            if len(matches) < minimum_views:
                continue
            ordered = sorted(matches, key=lambda match: match[0])
            signature = tuple((index, c['proposal_index']) for index, c in ordered)
            confidence = float(np.mean(qualities) * len(matches) / frame_count)
            hypothesis = {'members': [{'frame_index': index,
                                       'proposal_index': c['proposal_index'],
                                       'mask_sha256': c['mask_sha256'],
                                       'sam2_iou_score': c['sam2_iou_score'],
                                       'centroid_world': c['centroid_world'],
                                       'bounds_world': c['bounds_world'],
                                       'world_points_sample': c['world_points_sample']}
                                      for index, c in ordered],
                          'independent_view_support': len(matches),
                          'confidence': confidence}
            if signature not in hypotheses or confidence > hypotheses[signature]['confidence']:
                hypotheses[signature] = hypothesis
    ranked = sorted(hypotheses.values(), key=lambda h: (-h['confidence'],
                                                        tuple((m['frame_index'], m['proposal_index'])
                                                              for m in h['members'])))
    top = ranked[0] if ranked else None
    top_ids = {(m['frame_index'], m['proposal_index']) for m in top['members']} if top else set()
    runner_up = next((h for h in ranked[1:] if len(top_ids &
                     {(m['frame_index'], m['proposal_index']) for m in h['members']}) < minimum_views), None)
    margin = top['confidence'] - runner_up['confidence'] if top and runner_up else 1.0
    selected = (top if top and top['independent_view_support'] >= minimum_views and
                top['confidence'] >= 0.78 and margin >= 0.08 else None)
    return {'selected': selected, 'best_hypothesis': top,
            'runner_up_confidence': runner_up['confidence'] if runner_up else None,
            'confidence_margin': margin if top else None, 'hypothesis_count': len(ranked),
            'minimum_independent_views': minimum_views,
            'selection_thresholds': {'minimum_confidence': 0.78, 'minimum_margin': 0.08,
                                     'minimum_sam2_iou_score': 0.80,
                                     'maximum_centroid_distance_m': 0.35,
                                     'maximum_extent_delta_m': 0.50}}


def compute(proposal_run: Path, da3_run: Path, rgb_source: Path, *,
            inspect_unchecked_copies: bool = False) -> dict:
    pdoc, ddoc, rgb_doc, arrays, upstream_checkers = _read_inputs(
        proposal_run, da3_run, rgb_source, inspect_unchecked_copies=inspect_unchecked_copies)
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
                                        *(['da3_camera_trajectory_has_large_discontinuity']
                                          if poses['jump_frame_indices'] else []),
                                        *(['source_model_checkers_unavailable_for_local_copies']
                                          if upstream_checkers != 'passed' else [])]),
                'frames': frames, 'pose_diagnostics': poses,
                'candidate_geometry': 'not_computed_mask_alignment_unverified',
                'association_policy': {'minimum_independent_views': 3,
                                       'candidate_eligibility': ELIGIBILITY_POLICY,
                                       'selected_view_support': 0,
                                       'required_evidence': ['geometric_consistency', 'high_sam2_iou',
                                                             'independent_view_support']},
                'inputs': {**input_hashes,
                           'local_copy_integrity': 'hashes_and_lineage_checked',
                           'upstream_model_checkers': upstream_checkers}}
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
            eligibility = candidate_eligibility(aligned)
            item['eligibility'] = eligibility
            if not eligibility['eligible']:
                item.update(status='abstained',
                            abstention_reason=';'.join(eligibility['abstention_reasons']))
                candidates.append(item)
                continue
            if scores[j] < MIN_PROPOSAL_IOU:
                item.update(status='abstained',
                            abstention_reason='sam2_iou_below_association_floor_0.80')
                candidates.append(item)
                continue
            try:
                geom = robust_geometry(aligned, arrays['depth'][i], arrays['intrinsics'][i],
                                       arrays['extrinsics'], frame_index=i)
                item.update({k: geom[k] for k in ('centroid_world', 'bounds_world', 'world_points_sample', 'point_count',
                                                   'depth_median', 'depth_mad')})
            except ValueError as exc:
                item.update(status='abstained', abstention_reason=str(exc))
            candidates.append(item)
        frame_candidates.append({'frame_index': i, 'source_file': frame['file'],
                                 'source_sha256': frame['sha256'], 'candidates': candidates})
    association = associate_candidates(frame_candidates)
    reasons = []
    if poses['jump_frame_indices']:
        reasons.append('da3_camera_trajectory_has_large_discontinuity')
    if upstream_checkers != 'passed':
        reasons.append('source_model_checkers_unavailable_for_local_copies')
    if not association['selected']:
        reasons.append('no_unambiguous_high_iou_geometry_cluster_with_independent_view_support')
    selected = association['selected'] if not reasons else None
    return {'schema': SCHEMA, 'status': 'associated' if selected else 'abstained',
            'selected': selected,
            'abstention_reasons': reasons, 'frames': frame_candidates,
            'pose_diagnostics': poses,
            'association': association,
            'association_policy': {'minimum_independent_views': 3,
                                   'candidate_eligibility': ELIGIBILITY_POLICY,
                                   'selected_view_support': selected['independent_view_support'] if selected else 0,
                                   'required_evidence': ['geometric_consistency', 'high_sam2_iou',
                                                         'independent_view_support']},
            'inputs': {**input_hashes, 'upstream_model_checkers': upstream_checkers}}


def run(proposal_run: Path, da3_run: Path, rgb_source: Path, output: Path, *,
        inspect_unchecked_copies: bool = False) -> dict:
    output = Path(output)
    if output.exists():
        raise ValueError('output artifact already exists')
    output.mkdir(parents=True)
    artifact = compute(proposal_run, da3_run, rgb_source,
                       inspect_unchecked_copies=inspect_unchecked_copies)
    (output / 'association.json').write_text(json.dumps(artifact, sort_keys=True, indent=2) + '\n')
    return check(output, proposal_run, da3_run, rgb_source,
                 inspect_unchecked_copies=inspect_unchecked_copies)


def check(output: Path, proposal_run: Path, da3_run: Path, rgb_source: Path, *,
          inspect_unchecked_copies: bool = False) -> dict:
    output = Path(output).resolve()
    artifact_path = output / 'association.json'
    if (output.is_symlink() or not output.is_dir() or
            {p.name for p in output.iterdir()} != {'association.json'} or artifact_path.is_symlink()):
        raise ValueError('association output must contain only association.json')
    actual = json.loads((output / 'association.json').read_text())
    expected = compute(proposal_run, da3_run, rgb_source,
                       inspect_unchecked_copies=inspect_unchecked_copies)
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
    create.add_argument('--inspect-unchecked-copies', action='store_true',
                        help='emit an abstaining inspection artifact when upstream checkers cannot access remote paths')
    verify = sub.add_parser('check')
    verify.add_argument('--artifact', type=Path, required=True)
    verify.add_argument('--proposals', type=Path, required=True)
    verify.add_argument('--da3', type=Path, required=True)
    verify.add_argument('--rgb', type=Path, required=True)
    verify.add_argument('--inspect-unchecked-copies', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'run':
        result = run(args.proposals, args.da3, args.rgb, args.output,
                     inspect_unchecked_copies=args.inspect_unchecked_copies)
    else:
        result = check(args.artifact, args.proposals, args.da3, args.rgb,
                       inspect_unchecked_copies=args.inspect_unchecked_copies)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
