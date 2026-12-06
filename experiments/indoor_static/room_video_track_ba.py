"""CPU experiment: upright RGB-track bundle adjustment for the room survey.

This module solves source-only geometry, then measures held-out whole tracks.
It is not a scene builder; failed route-wide gates must abstain.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from . import room_video_known_pose as known_pose
from . import room_video_sfm as sfm

SCHEMA = 'pwm.room-video-upright-track-ba.v1'
GATES = {'minimum_heldout_tracks': 100, 'minimum_heldout_cross_boundary_tracks': 6,
         'minimum_cross_boundary_vertical_span_px': 60.,
         'minimum_cross_boundary_image_cells': 4,
         'heldout_reprojection_p90_px': 4.0, 'minimum_cheirality_fraction': .99,
         'minimum_triangulation_angle_deg': .5, 'maximum_step_to_vo_ratio': 2.0,
         'minimum_vo_step_for_ratio_m': .05, 'maximum_relative_step_change_m': .1,
         'maximum_relative_yaw_change_rad': .1}


@dataclass(frozen=True)
class Problem:
    """One observation references one camera and one 3D track."""

    cameras: np.ndarray  # N x 3: center x,z and world-to-camera yaw; camera 0 fixed
    points: np.ndarray  # M x 3: world x,y,z relative to the first camera eye
    camera_index: np.ndarray  # K, in [0,N)
    point_index: np.ndarray  # K, in [0,M)
    pixels: np.ndarray  # K x 2, original 320x240 RGB coordinates
    intrinsics: np.ndarray  # fx,fy,cx,cy

    def validate(self) -> None:
        n, m, k = len(self.cameras), len(self.points), len(self.pixels)
        if (self.cameras.shape != (n, 3) or self.points.shape != (m, 3)
                or self.pixels.shape != (k, 2) or self.camera_index.shape != (k,)
                or self.point_index.shape != (k,) or self.intrinsics.shape != (4,)
                or n < 2 or m < 1 or k < 3):
            raise ValueError('invalid track optimization array shapes')
        if (not all(np.isfinite(a).all() for a in
                    (self.cameras, self.points, self.pixels, self.intrinsics))
                or np.any(self.camera_index < 0) or np.any(self.camera_index >= n)
                or np.any(self.point_index < 0) or np.any(self.point_index >= m)
                or min(self.intrinsics[:2]) <= 0):
            raise ValueError('invalid track optimization values')


def project(cameras: np.ndarray, points: np.ndarray, camera_index: np.ndarray,
            point_index: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project upright, constant-height cameras; return pixels and signed depth."""
    cam, point = cameras[camera_index], points[point_index]
    dx, dz = point[:, 0] - cam[:, 0], point[:, 2] - cam[:, 1]
    cosine, sine = np.cos(cam[:, 2]), np.sin(cam[:, 2])
    x = cosine * dx - sine * dz
    z = sine * dx + cosine * dz
    safe_z = np.maximum(z, .05)
    fx, fy, cx, cy = intrinsics
    return np.column_stack((fx * x / safe_z + cx, fy * point[:, 1] / safe_z + cy)), z


def _unpack(vector: np.ndarray, initial: Problem) -> tuple[np.ndarray, np.ndarray]:
    n = len(initial.cameras)
    cameras = np.vstack((initial.cameras[0], vector[:3 * (n - 1)].reshape(n - 1, 3)))
    points = vector[3 * (n - 1):].reshape(-1, 3)
    return cameras, points


def _relative_steps(cameras: np.ndarray) -> np.ndarray:
    delta = np.diff(cameras[:, :2], axis=0)
    yaw = cameras[:-1, 2]
    cosine, sine = np.cos(yaw), np.sin(yaw)
    local = np.column_stack((cosine * delta[:, 0] - sine * delta[:, 1],
                             sine * delta[:, 0] + cosine * delta[:, 1]))
    return np.column_stack((local, np.diff(cameras[:, 2])))


def _residual(vector: np.ndarray, initial: Problem) -> np.ndarray:
    cameras, points = _unpack(vector, initial)
    predicted, depth = project(cameras, points, initial.camera_index,
                               initial.point_index, initial.intrinsics)
    # Keep a finite penalty even if an iterate crosses the camera plane.
    reprojection = (predicted - initial.pixels).ravel() / 2.0
    cheirality = np.minimum(depth - .05, 0) / .2
    step = (_relative_steps(cameras) - _relative_steps(initial.cameras))
    step[:, :2] /= .4  # weak local VO translation prior, in meters
    step[:, 2] /= .1  # weak local VO yaw prior, in radians
    return np.concatenate((reprojection, cheirality, step.ravel()))


def _sparsity(problem: Problem):
    n, m, k = len(problem.cameras), len(problem.points), len(problem.pixels)
    pose_vars = 3 * (n - 1)
    pattern = lil_matrix((3 * k + 3 * (n - 1), pose_vars + 3 * m), dtype=np.int8)
    for row, (ci, pi) in enumerate(zip(problem.camera_index, problem.point_index)):
        for residual_row in (2 * row, 2 * row + 1, 2 * k + row):
            if ci:
                pattern[residual_row, 3 * (ci - 1):3 * ci] = 1
            pattern[residual_row, pose_vars + 3 * pi:pose_vars + 3 * (pi + 1)] = 1
    for edge in range(n - 1):
        for ci in (edge, edge + 1):
            if ci:
                pattern[3 * k + 3 * edge:3 * k + 3 * (edge + 1),
                        3 * (ci - 1):3 * ci] = 1
    return pattern.tocsr()


def optimize(problem: Problem, *, max_nfev: int = 30) -> dict:
    problem.validate()
    if max_nfev < 1:
        raise ValueError('max_nfev must be positive')
    initial_vector = np.concatenate((problem.cameras[1:].ravel(), problem.points.ravel()))
    initial_residual = _residual(initial_vector, problem)
    fit = least_squares(_residual, initial_vector, args=(problem,), jac='2-point',
                        jac_sparsity=_sparsity(problem), tr_solver='lsmr',
                        loss='soft_l1', f_scale=1.0, max_nfev=max_nfev)
    cameras, points = _unpack(fit.x, problem)
    predicted, depth = project(cameras, points, problem.camera_index,
                               problem.point_index, problem.intrinsics)
    pixel_error = np.linalg.norm(predicted - problem.pixels, axis=1)
    return {'cameras': cameras, 'points': points, 'success': bool(fit.success),
            'message': fit.message, 'function_evaluations': int(fit.nfev),
            'initial_cost': float(np.sum(initial_residual ** 2)),
            'final_cost': float(np.sum(_residual(fit.x, problem) ** 2)),
            'reprojection_median_px': float(np.median(pixel_error)),
            'reprojection_p90_px': float(np.percentile(pixel_error, 90)),
            'cheirality_fraction': float(np.mean(depth > .05))}


def _initial_cameras(poses: list[np.ndarray]) -> np.ndarray:
    cameras = []
    for matrix in poses:
        rotation = matrix[:, :3]
        center = -rotation.T @ matrix[:, 3]
        cameras.append((center[0], center[2], np.arctan2(rotation[2, 0], rotation[0, 0])))
    result = np.asarray(cameras, dtype=float)
    result[:, 2] = np.unwrap(result[:, 2])
    return result


def _tracks(model, image_records: list[dict]):
    by_id = {image.image_id: int(image.name.split('.')[0]) for image in model.images.values()}
    if set(by_id.values()) != set(range(len(image_records))):
        raise ValueError('known-pose model has incomplete source image inventory')
    tracks = []
    duplicate_frame_tracks = 0
    for point_id, point in sorted(model.points3D.items()):
        if point.track.length() < 3 or not np.isfinite(point.error) or point.error > 3.0:
            continue
        observations = []
        for element in point.track.elements:
            image = model.images[element.image_id]
            xy = np.asarray(image.points2D[element.point2D_idx].xy, dtype=float)
            observations.append((by_id[element.image_id], xy))
        observations.sort(key=lambda item: item[0])
        if len({frame for frame, _ in observations}) != len(observations):
            duplicate_frame_tracks += 1
            continue
        tracks.append((int(point_id), np.asarray(point.xyz, dtype=float), observations))
    return tracks, duplicate_frame_tracks


def _problem(cameras: np.ndarray, tracks, intrinsics: np.ndarray) -> Problem:
    points, camera_index, point_index, pixels = [], [], [], []
    for index, (_, xyz, observations) in enumerate(tracks):
        points.append(xyz)
        for frame, xy in observations:
            camera_index.append(frame)
            point_index.append(index)
            pixels.append(xy)
    return Problem(cameras, np.asarray(points, dtype=float),
                   np.asarray(camera_index, dtype=int), np.asarray(point_index, dtype=int),
                   np.asarray(pixels, dtype=float), intrinsics)


def _projection_matrix(camera: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    cx, cz, yaw = camera
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    center = np.array([cx, 0, cz])
    fx, fy, px, py = intrinsics
    intrinsic = np.array([[fx, 0, px], [0, fy, py], [0, 0, 1]])
    return intrinsic @ np.column_stack((rotation, -rotation @ center))


def _triangulate(camera_a: np.ndarray, pixel_a: np.ndarray,
                 camera_b: np.ndarray, pixel_b: np.ndarray,
                 intrinsics: np.ndarray) -> tuple[np.ndarray, float] | None:
    a = _projection_matrix(camera_a, intrinsics)
    b = _projection_matrix(camera_b, intrinsics)
    rows = np.vstack((pixel_a[0] * a[2] - a[0], pixel_a[1] * a[2] - a[1],
                      pixel_b[0] * b[2] - b[0], pixel_b[1] * b[2] - b[1]))
    _, singular, vt = np.linalg.svd(rows)
    if singular[-2] <= 0 or abs(vt[-1, 3]) < 1e-10:
        return None
    point = vt[-1, :3] / vt[-1, 3]
    rays = np.array([point - [camera_a[0], 0, camera_a[1]],
                     point - [camera_b[0], 0, camera_b[1]]])
    cosine = np.dot(*rays) / np.prod(np.linalg.norm(rays, axis=1))
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    if not np.isfinite(point).all() or not np.isfinite(angle):
        return None
    return point, angle


def evaluate(cameras: np.ndarray, tracks, intrinsics: np.ndarray) -> dict:
    errors, cross = [], {190: set(), 200: set()}
    cross_pixels = {boundary: [] for boundary in cross}
    attempted = valid = 0
    for point_id, _, observations in tracks:
        if len(observations) < 3:
            continue
        # Choose triangulation views by time only, without looking at pixels.
        anchor = 2 * len(observations) // 3
        (first, xy_first), (second, xy_second) = observations[0], observations[anchor]
        attempted += 1
        solved = _triangulate(cameras[first], xy_first, cameras[second], xy_second,
                              intrinsics)
        if solved is None or solved[1] < GATES['minimum_triangulation_angle_deg']:
            continue
        xyz, angle = solved
        rest = [(frame, xy) for i, (frame, xy) in enumerate(observations)
                if i not in (0, anchor)]
        projected, depth = project(cameras, xyz[None],
                                   np.asarray([frame for frame, _ in rest]),
                                   np.zeros(len(rest), dtype=int), intrinsics)
        if not np.all(depth > .05):
            continue
        valid += 1
        errors.extend(np.linalg.norm(projected - np.asarray([xy for _, xy in rest]), axis=1))
        frames = {frame for frame, _ in observations}
        for boundary in cross:
            if any(boundary - 10 <= frame < boundary for frame in frames) and any(
                    boundary <= frame < boundary + 10 for frame in frames):
                cross[boundary].add(point_id)
                cross_pixels[boundary].extend(
                    xy for frame, xy in observations if boundary <= frame < boundary + 10)
    if not errors:
        raise ValueError('no held-out tracks have valid posed reprojection')
    support = {}
    for boundary, pixels in cross_pixels.items():
        xy = np.asarray(pixels, dtype=float).reshape(-1, 2)
        support[str(boundary)] = {
            'tracks': len(cross[boundary]),
            'vertical_span_px': float(np.ptp(xy[:, 1])) if len(xy) else 0.,
            'image_cells_4x3': len({(int(x) // 80, int(y) // 80) for x, y in xy})}
    return {'attempted_tracks': attempted, 'valid_tracks': valid,
            'reprojection_median_px': float(np.median(errors)),
            'reprojection_p90_px': float(np.percentile(errors, 90)),
            'cross_boundary_support': support}


def reconstruct(known_pose_dir: Path, *, max_nfev: int = 30) -> dict:
    if known_pose.check(known_pose_dir)['outcome'] != 'triangulation_diagnostic_complete':
        raise ValueError('checked known-pose triangulation is incomplete')
    manifest = json.loads((known_pose_dir / 'manifest.json').read_text())
    sfm_dir, _, sfm_record, _, _, poses = known_pose._inputs(
        Path(manifest['source']['sfm_directory']), Path(manifest['source']['vo_directory']))
    import pycolmap
    model = pycolmap.Reconstruction(str(known_pose_dir / 'model'))
    camera = next(iter(model.cameras.values()))
    if (len(model.cameras) != 1 or camera.model_name != 'PINHOLE'
            or list(camera.params) != [160., 160., 160., 120.]):
        raise ValueError('unexpected source camera intrinsics')
    tracks, duplicate_frame_tracks = _tracks(model, sfm_record['images'])
    train_candidates = [track for track in tracks if track[0] % 5 != 0]
    holdout = [track for track in tracks if track[0] % 5 == 0]
    bins: dict[int, list] = {}
    for track in train_candidates:
        bins.setdefault(track[2][0][0] // 10, []).append(track)
    selected = []
    for key in sorted(bins):
        selected.extend(sorted(bins[key], key=lambda track: (
            -(track[2][-1][0] - track[2][0][0]), -len(track[2]), track[0]))[:100])
    initial = _initial_cameras(poses)
    problem = _problem(initial, selected, np.asarray(camera.params, dtype=float))
    fit = optimize(problem, max_nfev=max_nfev)
    heldout = evaluate(fit['cameras'], holdout, problem.intrinsics)
    initial_steps = np.linalg.norm(np.diff(initial[:, :2], axis=0), axis=1)
    fitted_steps = np.linalg.norm(np.diff(fit['cameras'][:, :2], axis=0), axis=1)
    moving = initial_steps >= GATES['minimum_vo_step_for_ratio_m']
    step_ratio = float(np.max(fitted_steps[moving] / initial_steps[moving])) if moving.any() else None
    local_step_delta = _relative_steps(fit['cameras']) - _relative_steps(initial)
    step_change = float(np.max(np.linalg.norm(local_step_delta[:, :2], axis=1)))
    yaw_change = float(np.max(np.abs(local_step_delta[:, 2])))
    checks = {'solver': fit['success'],
              'heldout_count': heldout['valid_tracks'] >= GATES['minimum_heldout_tracks'],
              'cross_boundary': all(
                  support['tracks'] >= GATES['minimum_heldout_cross_boundary_tracks']
                  and support['vertical_span_px'] >= GATES['minimum_cross_boundary_vertical_span_px']
                  and support['image_cells_4x3'] >= GATES['minimum_cross_boundary_image_cells']
                  for support in heldout['cross_boundary_support'].values()),
              'heldout_reprojection': heldout['reprojection_p90_px'] <= GATES['heldout_reprojection_p90_px'],
              'train_cheirality': fit['cheirality_fraction'] >= GATES['minimum_cheirality_fraction'],
              'step_ratio': step_ratio is not None and step_ratio <= GATES['maximum_step_to_vo_ratio'],
              'step_change': step_change <= GATES['maximum_relative_step_change_m'],
              'yaw_change': yaw_change <= GATES['maximum_relative_yaw_change_rad']}
    return {'schema': SCHEMA, 'status': 'pose_diagnostic_complete' if all(checks.values()) else 'abstained',
            'claim': 'source_only_upright_pose_diagnostic_no_scene_claim',
            'source': {'known_pose_manifest_sha256': sfm.sha256(known_pose_dir / 'manifest.json'),
                       'sfm_directory': str(sfm_dir),
                       'vo_artifact_sha256': manifest['source']['vo_artifact_sha256'],
                       'video_sha256': sfm_record['source']['video_sha256']},
            'parameters': {'max_nfev': max_nfev, 'track_holdout': 'point3D_id modulo 5 == 0',
                           'train_tracks_per_start_10_frame_bin': 100,
                           'pixel_sigma': 2., 'vo_translation_sigma_m': .4,
                           'vo_yaw_sigma_rad': .1},
            'gates': GATES, 'checks': checks,
            'training': {'selected_tracks': len(selected), 'observations': len(problem.pixels),
                         'duplicate_frame_tracks_excluded': duplicate_frame_tracks,
                         'reprojection_median_px': fit['reprojection_median_px'],
                         'reprojection_p90_px': fit['reprojection_p90_px'],
                         'cheirality_fraction': fit['cheirality_fraction'],
                         'function_evaluations': fit['function_evaluations'],
                         'initial_cost': fit['initial_cost'], 'final_cost': fit['final_cost']},
            'heldout': heldout, 'maximum_step_to_vo_ratio': step_ratio,
            'maximum_relative_step_change_m': step_change,
            'maximum_relative_yaw_change_rad': yaw_change,
            'cameras_xz_yaw': fit['cameras'].tolist(),
            'limitations': ['held-out tracks are excluded from BA fit but share the upstream RGB VO prior',
                            'held-out tracks may not span all occlusions',
                            'small reprojection error alone does not bound global drift',
                            'no scene may be built from an abstained pose diagnostic']}


def execute(command: str, known_pose_dir: Path, output: Path, *, max_nfev: int = 30) -> dict:
    expected = reconstruct(known_pose_dir.resolve(), max_nfev=max_nfev)
    payload = (json.dumps(expected, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if command == 'run':
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('output directory must be empty')
        (output / 'pose.json').write_bytes(payload)
    elif command == 'check':
        if ({p.name for p in output.iterdir()} != {'pose.json'}
                or (output / 'pose.json').is_symlink()
                or (output / 'pose.json').read_bytes() != payload):
            raise ValueError('pose artifact differs from authenticated reconstruction')
    else:
        raise ValueError('unknown command')
    return {'status': expected['status'], 'checks': expected['checks'],
            'training': expected['training'], 'heldout': expected['heldout']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'check'])
    parser.add_argument('known_pose_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-nfev', type=int, default=30)
    print(json.dumps(execute(**vars(parser.parse_args()))))


if __name__ == '__main__':
    main()
