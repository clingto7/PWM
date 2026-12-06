"""RGB-only, split-validated relative-pose candidates for the 302-frame survey.

KLT tracks are checked forward and backward on each adjacent image, then by
endpoint patch similarity. An essential matrix is fit on each of two spatial
subsets and scored on the other. Accepted pairs are candidates, not a metric
pose graph or a scene.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import room_video_floor_vo as vo

SCHEMA = 'pwm.room-video-klt-bridges.v1'
POLICY = {'source_frames': 302, 'gap_frames': 10, 'start_stride': 5,
          'maximum_corners': 2000, 'corner_quality': .005, 'corner_min_distance_px': 3,
          'lk_window_px': 15, 'lk_max_level': 2, 'maximum_forward_backward_px': .7,
          'patch_radius_px': 5, 'minimum_patch_ncc': .8,
          'checker_cell_px': 16, 'essential_threshold_px': 1.0,
          'minimum_patch_matches': 50, 'minimum_split_matches': 25,
          'minimum_split_pose_inliers': 20, 'minimum_split_inlier_fraction': .6,
          'minimum_training_image_cells_4x3': 4,
          'minimum_training_vertical_span_px': 60.,
          'maximum_cross_split_p90_px': 2.0, 'minimum_cross_split_under_1px': .75,
          'maximum_split_yaw_difference_deg': 3.0,
          'minimum_split_translation_dot': .9,
          'maximum_out_of_plane_rotation': .1,
          'maximum_vertical_translation_fraction': .1}
K = np.array([[160., 0., 160.], [0., 160., 120.], [0., 0., 1.]])


def _patch(image: np.ndarray, pixel: np.ndarray) -> np.ndarray | None:
    x, y = np.rint(pixel).astype(int)
    radius = POLICY['patch_radius_px']
    if x < radius + 1 or x >= image.shape[1] - radius - 1 or y < radius + 1 or y >= image.shape[0] - radius - 1:
        return None
    values = image[y-radius:y+radius+1, x-radius:x+radius+1].astype(float)
    values -= values.mean()
    length = np.linalg.norm(values)
    return values / length if length > 1e-5 else None


def _track(gray: list[np.ndarray], start: int, stop: int) -> tuple[np.ndarray, np.ndarray, dict]:
    import cv2

    corners = cv2.goodFeaturesToTrack(
        gray[start], maxCorners=POLICY['maximum_corners'],
        qualityLevel=POLICY['corner_quality'], minDistance=POLICY['corner_min_distance_px'])
    if corners is None:
        return np.empty((0, 2)), np.empty((0, 2)), {'initial_corners': 0, 'survived_flow': 0}
    origin = corners.reshape(-1, 2)
    points = origin.copy()
    initial = len(points)
    for frame in range(start + 1, stop + 1):
        if not len(points):
            break
        forward, ok, _ = cv2.calcOpticalFlowPyrLK(
            gray[frame-1], gray[frame], points.astype(np.float32).reshape(-1, 1, 2), None,
            winSize=(POLICY['lk_window_px'],) * 2, maxLevel=POLICY['lk_max_level'])
        if forward is None:
            return np.empty((0, 2)), np.empty((0, 2)), {
                'initial_corners': initial, 'survived_flow': 0, 'survived_patch': 0}
        backward, back_ok, _ = cv2.calcOpticalFlowPyrLK(
            gray[frame], gray[frame-1], forward, None,
            winSize=(POLICY['lk_window_px'],) * 2, maxLevel=POLICY['lk_max_level'])
        if backward is None:
            return np.empty((0, 2)), np.empty((0, 2)), {
                'initial_corners': initial, 'survived_flow': 0, 'survived_patch': 0}
        updated = forward.reshape(-1, 2)
        margin = POLICY['patch_radius_px'] + 1
        keep = ((ok.ravel() == 1) & (back_ok.ravel() == 1)
                & (np.linalg.norm(backward.reshape(-1, 2) - points, axis=1)
                   < POLICY['maximum_forward_backward_px'])
                & (updated[:, 0] >= margin) & (updated[:, 0] < gray[frame].shape[1] - margin)
                & (updated[:, 1] >= margin) & (updated[:, 1] < gray[frame].shape[0] - margin))
        origin, points = origin[keep], updated[keep]
    survived = len(points)
    scores = []
    for a, b in zip(origin, points):
        left, right = _patch(gray[start], a), _patch(gray[stop], b)
        scores.append(float(np.sum(left * right)) if left is not None and right is not None else -1.)
    keep = np.asarray(scores) >= POLICY['minimum_patch_ncc']
    return origin[keep], points[keep], {'initial_corners': initial,
                                       'survived_flow': survived,
                                       'survived_patch': int(keep.sum())}


def epipolar_error(essential: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Symmetric point-to-epipolar-line distance, in pixels."""
    inverse = np.linalg.inv(K)
    fundamental = inverse.T @ essential @ inverse
    a = np.column_stack((left, np.ones(len(left))))
    b = np.column_stack((right, np.ones(len(right))))
    line_b = (fundamental @ a.T).T
    line_a = (fundamental.T @ b.T).T
    numerator = np.abs(np.sum(b * line_b, axis=1))
    return .5 * numerator * (
        1 / np.maximum(np.linalg.norm(line_a[:, :2], axis=1), 1e-10)
        + 1 / np.maximum(np.linalg.norm(line_b[:, :2], axis=1), 1e-10))


def pair(gray: list[np.ndarray], start: int) -> dict:
    import cv2

    stop = start + POLICY['gap_frames']
    left, right, counts = _track(gray, start, stop)
    result = {'start': start, 'stop': stop, 'status': 'abstained', **counts}
    if len(left) < POLICY['minimum_patch_matches']:
        return {**result, 'reason': 'insufficient_endpoint_patch_matches'}
    checker = ((left[:, 0] // POLICY['checker_cell_px']).astype(int)
               + (left[:, 1] // POLICY['checker_cell_px']).astype(int)) % 2 == 0
    estimates = []
    for name, train in (('a', checker), ('b', ~checker)):
        if min(int(train.sum()), int((~train).sum())) < POLICY['minimum_split_matches']:
            return {**result, 'reason': 'insufficient_spatial_split'}
        cv2.setRNGSeed(0)
        try:
            essential, inlier_mask = cv2.findEssentialMat(
                left[train], right[train], K, method=cv2.RANSAC,
                prob=.999, threshold=POLICY['essential_threshold_px'])
            if essential is None or essential.shape != (3, 3) or inlier_mask is None:
                return {**result, 'reason': 'essential_estimation_failed'}
            count, rotation, translation, _ = cv2.recoverPose(
                essential, left[train], right[train], K, mask=inlier_mask)
        except cv2.error:
            return {**result, 'reason': 'pose_recovery_failed'}
        fraction = count / int(train.sum())
        held_error = epipolar_error(essential, left[~train], right[~train])
        yaw = float(np.degrees(np.arctan2(rotation[2, 0], rotation[0, 0])))
        direction = translation.ravel().astype(float)
        if np.linalg.norm(direction) <= 1e-10:
            return {**result, 'reason': 'translation_degenerate'}
        direction /= np.linalg.norm(direction)
        out_of_plane = float(max(abs(rotation[1, 0]), abs(rotation[0, 1]),
                                 abs(rotation[1, 2]), abs(rotation[2, 1])))
        estimates.append({'split': name, 'training_matches': int(train.sum()),
                          'pose_inliers': int(count), 'inlier_fraction': float(fraction),
                          'heldout_matches': int((~train).sum()),
                          'heldout_epipolar_p90_px': float(np.percentile(held_error, 90)),
                          'heldout_under_1px_fraction': float(np.mean(held_error < 1)),
                          'yaw_deg': yaw, 'translation_direction_xyz': direction.tolist(),
                          'out_of_plane_rotation': out_of_plane,
                          'training_vertical_span_px': float(np.ptp(left[train, 1])),
                          'training_image_cells_4x3': len({(int(x)//80, int(y)//80)
                                                            for x, y in left[train]})})
    result['splits'] = estimates
    yaw_difference = abs((estimates[0]['yaw_deg'] - estimates[1]['yaw_deg'] + 180) % 360 - 180)
    direction_dot = float(np.dot(estimates[0]['translation_direction_xyz'],
                                 estimates[1]['translation_direction_xyz']))
    result['split_yaw_difference_deg'] = yaw_difference
    result['split_translation_dot'] = direction_dot
    checks = {
        'inliers': all(e['pose_inliers'] >= POLICY['minimum_split_pose_inliers']
                       and e['inlier_fraction'] >= POLICY['minimum_split_inlier_fraction']
                       for e in estimates),
        'heldout': all(e['heldout_epipolar_p90_px'] <= POLICY['maximum_cross_split_p90_px']
                       and e['heldout_under_1px_fraction'] >= POLICY['minimum_cross_split_under_1px']
                       for e in estimates),
        'upright': all(e['out_of_plane_rotation'] <= POLICY['maximum_out_of_plane_rotation']
                       and abs(e['translation_direction_xyz'][1])
                       <= POLICY['maximum_vertical_translation_fraction']
                       for e in estimates),
        'spatial_support': all(
            e['training_image_cells_4x3'] >= POLICY['minimum_training_image_cells_4x3']
            and e['training_vertical_span_px'] >= POLICY['minimum_training_vertical_span_px']
            for e in estimates),
        'yaw_consistency': yaw_difference <= POLICY['maximum_split_yaw_difference_deg'],
        'direction_consistency': direction_dot >= POLICY['minimum_split_translation_dot']}
    result['checks'] = checks
    if all(checks.values()):
        result['status'] = 'candidate'
        result['yaw_deg'] = float(np.mean([e['yaw_deg'] for e in estimates]))
        direction = np.mean([e['translation_direction_xyz'] for e in estimates], axis=0)
        result['translation_direction_xyz'] = (direction / np.linalg.norm(direction)).tolist()
    else:
        result['reason'] = 'split_geometry_gate'
    return result


def reconstruct(source: Path) -> dict:
    import cv2

    root, _, video, images, frames = vo.authenticated_source(source)
    if root.name != 'room_video' or len(images) != POLICY['source_frames']:
        raise ValueError('expected original 302-frame room_video survey')
    gray = [cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(240, 320, 3),
                         cv2.COLOR_RGB2GRAY) for raw in images]
    pairs = [pair(gray, start) for start in range(
        0, len(gray) - POLICY['gap_frames'], POLICY['start_stride'])]
    return {'schema': SCHEMA, 'status': 'complete',
            'claim': 'RGB_relative_pose_candidates_only_no_metric_scene_claim',
            'source_directory': str(root), 'source_manifest_sha256': vo.sha(root / 'manifest.json'),
            'source_video_sha256': vo.sha(video),
            'first_source_rgb_sha256': frames[0]['rgb_sha256'],
            'last_source_rgb_sha256': frames[-1]['rgb_sha256'],
            'policy': POLICY, 'opencv_version': cv2.__version__, 'pairs': pairs,
            'limitations': ['relative translation has no metric scale',
                            'epipolar fit does not prove static 3D or route-wide accuracy',
                            'candidates must be checked in a posed graph before scene fusion']}


def execute(command: str, source: Path, output: Path) -> dict:
    expected = reconstruct(source.resolve())
    payload = (json.dumps(expected, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if command == 'run':
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('output directory must be empty')
        (output / 'bridges.json').write_bytes(payload)
    elif command == 'check':
        if ({p.name for p in output.iterdir()} != {'bridges.json'}
                or (output / 'bridges.json').is_symlink()
                or (output / 'bridges.json').read_bytes() != payload):
            raise ValueError('bridge candidates differ from authenticated reconstruction')
    else:
        raise ValueError('unknown command')
    return {'candidate_count': sum(item['status'] == 'candidate' for item in expected['pairs']),
            'pair_count': len(expected['pairs']),
            'candidate_pairs': [[item['start'], item['stop']] for item in expected['pairs']
                                if item['status'] == 'candidate']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'check'])
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    print(json.dumps(execute(**vars(parser.parse_args()))))


if __name__ == '__main__':
    main()
