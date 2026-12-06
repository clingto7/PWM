"""RGB-only candidate loop evidence for the room-video pose work.

Thumbnail retrieval is followed by mutual SIFT matching, homography outlier
removal, and a separate floor-rigidity check. A candidate is not a trusted
camera pose or a fused scene.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import room_video_floor_vo as vo
from .room_video_loop_graph import rigid

SCHEMA = 'pwm.room-video-sift-loop-candidates.v1'
GATES = {'coarse_stride': 5, 'minimum_frame_gap': 40,
         'coarse_per_query': 2, 'maximum_seeds': 16,
         'minimum_seed_spacing': 10, 'refine_radius': 4,
         'fine_pairs_per_seed': 3, 'sift_features': 4000,
         'ratio': .72, 'minimum_distinct_pixel_distance_px': 2.0,
         'homography_threshold_px': 3.0,
         'minimum_mutual_matches': 20, 'minimum_homography_inliers': 20,
         'minimum_homography_inlier_fraction': .6,
         'upper_source_y_exclusive': 110, 'upper_target_y_exclusive': 120,
         'floor_y_start': 150, 'floor_y_stop': 235,
         'minimum_upper_matches': 10, 'minimum_upper_width_px': 120,
         'minimum_floor_matches': 6, 'minimum_floor_width_px': 100,
         'minimum_floor_height_px': 25, 'minimum_floor_singular_m': .05,
         'minimum_floor_singular_ratio': .02, 'maximum_floor_p90_m': .10,
         'maximum_relative_translation_m': .5, 'maximum_relative_yaw_deg': 5.0}


def thumbnail(raw: bytes) -> np.ndarray:
    rgb = np.frombuffer(raw, np.uint8).reshape(240, 320, 3)
    return rgb.reshape(12, 20, 16, 20, 3).mean(axis=(1, 3))


def retrieval(images: list[bytes]) -> tuple[list[dict], dict[int, np.ndarray]]:
    """Find separated coarse pairs using RGB alone, then refine within 4 frames."""
    thumbs = {i: thumbnail(raw) for i, raw in enumerate(images)}
    sampled = range(0, len(images), GATES['coarse_stride'])
    coarse = []
    for j in sampled:
        eligible = [(float(np.abs(thumbs[i] - thumbs[j]).mean()), i, j)
                    for i in sampled if j - i >= GATES['minimum_frame_gap']]
        coarse.extend(sorted(eligible)[:GATES['coarse_per_query']])
    seeds = []
    for mae, i, j in sorted(coarse):
        if all(abs(i - a) >= GATES['minimum_seed_spacing']
               and abs(j - b) >= GATES['minimum_seed_spacing']
               for a, b in seeds):
            seeds.append((i, j))
            if len(seeds) == GATES['maximum_seeds']:
                break
    proposals, seen = [], set()
    radius = GATES['refine_radius']
    for a, b in seeds:
        fine = sorted((float(np.abs(thumbs[i] - thumbs[j]).mean()), i, j)
                      for i in range(max(0, a-radius), min(len(images), a+radius+1))
                      for j in range(max(0, b-radius), min(len(images), b+radius+1))
                      if j - i >= GATES['minimum_frame_gap'])
        for mae, i, j in fine[:GATES['fine_pairs_per_seed']]:
            if (i, j) not in seen:
                seen.add((i, j))
                proposals.append({'seed': [a, b], 'i': i, 'j': j,
                                  'thumbnail_mae': mae})
    return proposals, thumbs


def distinct_correspondences(kp_a, kp_b, matches) -> tuple[np.ndarray, np.ndarray]:
    """Count a SIFT pixel once even if it has several descriptor orientations."""
    left, right = [], []
    for match in sorted(matches, key=lambda m: (m.distance, m.queryIdx, m.trainIdx)):
        a = np.asarray(kp_a[match.queryIdx].pt, dtype=np.float32)
        b = np.asarray(kp_b[match.trainIdx].pt, dtype=np.float32)
        radius = GATES['minimum_distinct_pixel_distance_px']
        if any(np.linalg.norm(a - old_a) < radius or np.linalg.norm(b - old_b) < radius
               for old_a, old_b in zip(left, right)):
            continue
        left.append(a)
        right.append(b)
    return (np.asarray(left, dtype=np.float32).reshape(-1, 2),
            np.asarray(right, dtype=np.float32).reshape(-1, 2))


def sift_evidence(left: tuple, right: tuple) -> dict:
    """Validate one RGB candidate; all gates are fixed before held-out use."""
    import cv2

    kp_a, desc_a = left
    kp_b, desc_b = right
    result = {'status': 'abstained', 'mutual_matches': 0,
              'homography_inliers': 0}
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return {**result, 'reason': 'no_sift_descriptors'}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(desc_a, desc_b, k=2)
    reverse = matcher.knnMatch(desc_b, desc_a, k=2)
    ratio = GATES['ratio']
    reverse_best = {m.queryIdx: m.trainIdx for pair in reverse if len(pair) == 2
                    for m, n in [pair] if m.distance < ratio * n.distance}
    matches = [m for pair in forward if len(pair) == 2 for m, n in [pair]
               if m.distance < ratio * n.distance and reverse_best.get(m.trainIdx) == m.queryIdx]
    result['mutual_matches'] = len(matches)
    a, b = distinct_correspondences(kp_a, kp_b, matches)
    result['distinct_matches'] = len(a)
    if len(a) < GATES['minimum_mutual_matches']:
        return {**result, 'reason': 'insufficient_mutual_matches'}
    cv2.setRNGSeed(0)
    try:
        homography, inlier_mask = cv2.findHomography(
            a, b, cv2.RANSAC, GATES['homography_threshold_px'])
    except cv2.error:
        return {**result, 'reason': 'homography_failed'}
    if homography is None or inlier_mask is None or not np.isfinite(homography).all():
        return {**result, 'reason': 'homography_failed'}
    inliers = inlier_mask.ravel().astype(bool)
    result['homography_inliers'] = int(inliers.sum())
    result['homography_inlier_fraction'] = float(inliers.mean())
    if (result['homography_inliers'] < GATES['minimum_homography_inliers']
            or result['homography_inlier_fraction'] < GATES['minimum_homography_inlier_fraction']):
        return {**result, 'reason': 'insufficient_homography_support'}
    a, b = a[inliers], b[inliers]
    upper = ((a[:, 1] < GATES['upper_source_y_exclusive'])
             & (b[:, 1] < GATES['upper_target_y_exclusive']))
    floor = ((a[:, 1] >= GATES['floor_y_start']) & (a[:, 1] < GATES['floor_y_stop'])
             & (b[:, 1] >= GATES['floor_y_start']) & (b[:, 1] < GATES['floor_y_stop']))
    result['upper_matches'] = int(upper.sum())
    result['floor_matches'] = int(floor.sum())
    result['upper_width_px'] = float(np.ptp(a[upper, 0])) if upper.any() else 0.0
    result['floor_width_px'] = float(np.ptp(a[floor, 0])) if floor.any() else 0.0
    result['floor_height_px'] = float(np.ptp(a[floor, 1])) if floor.any() else 0.0
    if (result['upper_matches'] < GATES['minimum_upper_matches']
            or result['upper_width_px'] < GATES['minimum_upper_width_px']
            or result['floor_matches'] < GATES['minimum_floor_matches']
            or result['floor_width_px'] < GATES['minimum_floor_width_px']
            or result['floor_height_px'] < GATES['minimum_floor_height_px']):
        return {**result, 'reason': 'insufficient_spatial_support'}
    x, y = vo.ground_points(a[floor]), vo.ground_points(b[floor])
    try:
        singular = [np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
                    for points in (x, y)]
    except np.linalg.LinAlgError:
        return {**result, 'reason': 'floor_geometry_degenerate'}
    result['floor_singular_values_m'] = [[float(v) for v in values] for values in singular]
    if any(values[0] < GATES['minimum_floor_singular_m']
           or values[1] / values[0] < GATES['minimum_floor_singular_ratio']
           for values in singular):
        return {**result, 'reason': 'floor_geometry_degenerate'}
    try:
        step = rigid(x, y)
    except np.linalg.LinAlgError:
        return {**result, 'reason': 'floor_geometry_degenerate'}
    error = np.linalg.norm(x @ step[:2, :2].T + step[:2, 2] - y, axis=1)
    result['floor_p90_m'] = float(np.percentile(error, 90))
    result['relative_translation_m'] = float(np.linalg.norm(step[:2, 2]))
    result['relative_yaw_deg'] = float(np.degrees(np.arctan2(step[1, 0], step[0, 0])))
    if (result['floor_p90_m'] > GATES['maximum_floor_p90_m']
            or result['relative_translation_m'] > GATES['maximum_relative_translation_m']
            or abs(result['relative_yaw_deg']) > GATES['maximum_relative_yaw_deg']):
        return {**result, 'reason': 'floor_geometry_inconsistent'}
    return {**result, 'status': 'candidate', 'reason': None,
            'relative_world_to_camera': step.tolist()}


def compute(source: Path) -> dict:
    import cv2

    root, manifest, video, images, frames = vo.authenticated_source(Path(source))
    manifest_sha, video_sha = vo.sha(root/'manifest.json'), vo.sha(video)
    proposals, _ = retrieval(images)
    sift = cv2.SIFT_create(nfeatures=GATES['sift_features'])
    feature_cache = {}

    def features(index):
        if index not in feature_cache:
            rgb = np.frombuffer(images[index], np.uint8).reshape(240, 320, 3)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            feature_cache[index] = sift.detectAndCompute(gray, None)
        return feature_cache[index]

    records = []
    for pair in proposals:
        i, j = pair['i'], pair['j']
        records.append({**pair, 'source_rgb_sha256': [frames[i]['rgb_sha256'],
                                                    frames[j]['rgb_sha256']],
                        **sift_evidence(features(i), features(j))})
    accepted_seeds = sorted({tuple(r['seed']) for r in records
                             if r['status'] == 'candidate'})
    second_root, second_manifest, second_video, second_images, second_frames = (
        vo.authenticated_source(root))
    if (second_root != root or second_manifest != manifest or second_video != video
            or second_images != images or second_frames != frames
            or vo.sha(root/'manifest.json') != manifest_sha or vo.sha(video) != video_sha):
        raise ValueError('source changed during loop analysis')
    return {'schema': SCHEMA, 'claim': 'rgb_loop_candidates_only_no_pose_or_scene_claim',
            'source_path': str(root), 'source_manifest_sha256': manifest_sha,
            'source_video_sha256': video_sha, 'frames': vo.frame_lineage(frames),
            'opencv_version': cv2.__version__, 'gates': GATES, 'pairs': records,
            'candidate_count': sum(r['status'] == 'candidate' for r in records),
            'candidate_seed_count': len(accepted_seeds),
            'candidate_seeds': [list(pair) for pair in accepted_seeds],
            'limitations': ['thumbnail retrieval can miss a revisit',
                            'repeated textures can produce false matches',
                            'multiple fine pairs from one seed are not independent loops',
                            'separated seeds can still observe one corridor patch',
                            'a candidate needs independent graph corroboration',
                            'no route-wide pose or navigable room is established']}


def check(artifact: Path) -> bool:
    try:
        artifact = Path(artifact)
        if artifact.is_symlink() or not artifact.is_file():
            return False
        saved_bytes = artifact.read_bytes()
        saved = json.loads(saved_bytes)
        expected = compute(Path(saved['source_path']))
        return saved_bytes == json.dumps(expected, sort_keys=True, allow_nan=False).encode()
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'check'))
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path, nargs='?')
    args = parser.parse_args()
    if args.command == 'check':
        if args.second is not None:
            parser.error('check takes only ARTIFACT')
        passed = check(args.first)
        print(json.dumps({'passed': passed}))
        raise SystemExit(0 if passed else 1)
    if args.second is None:
        parser.error('run requires SOURCE and ARTIFACT')
    record = compute(args.first)
    with args.second.open('x') as out:
        json.dump(record, out, sort_keys=True, allow_nan=False)
    print(json.dumps({'candidate_count': record['candidate_count'],
                      'candidate_seed_count': record['candidate_seed_count'],
                      'pair_count': len(record['pairs'])}))


if __name__ == '__main__':
    main()
