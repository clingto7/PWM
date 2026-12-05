"""Read-only Doom held-out geometry scoring for a checked DA3 multiview scene.

Engine diagnostics are opened only after the DA3 scene and observation runs
have been checked and are used exclusively by this evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'pwm.da3-doom-heldout-evaluation.v1'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path):
    return json.loads(path.read_text())


def _check_runs(scene_run: Path, observation_run: Path):
    sys.path.insert(0, str(ROOT / 'experiments' / 'indoor_static'))
    import da3_scene_builder
    import da3_observation
    scene_run, observation_run = scene_run.resolve(), observation_run.resolve()
    scene_record = da3_scene_builder.check(scene_run)
    observation_record = da3_observation.check(observation_run)
    if Path(scene_record['observation_dir']).resolve() != observation_run:
        raise ValueError('scene run does not bind the supplied observation run')
    if scene_record.get('observation_run_sha256') != _sha(observation_run / 'run.json'):
        raise ValueError('scene run observation run hash mismatch')
    return scene_run, observation_run, scene_record, observation_record


def _frames(manifest, base: Path, label: str):
    rows = manifest.get('frames') if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{label} manifest has no frames')
    out = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('tic'), int):
            raise ValueError(f'{label} manifest has invalid frame record')
        name, digest = row.get('file'), row.get('sha256')
        if not isinstance(name, str) or Path(name).name != name or not isinstance(digest, str):
            raise ValueError(f'{label} manifest has unsafe or unhashed frame')
        path = base / name
        if path.is_symlink() or not path.is_file() or _sha(path) != digest:
            raise ValueError(f'{label} RGB hash mismatch: {name}')
        if row['tic'] in out:
            raise ValueError(f'{label} manifest has duplicate tics')
        out[row['tic']] = row
    return out


def fit_similarity(source_xy, target_uv):
    """Fit target = scale * source @ R + translation, enforcing det(R)=+1."""
    x, y = np.asarray(source_xy, dtype=float), np.asarray(target_uv, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or y.shape != x.shape or len(x) < 3:
        raise ValueError('similarity calibration needs at least three paired 2D points')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('similarity calibration contains non-finite points')
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    spread = float(np.sqrt(np.mean(np.sum(xc * xc, axis=1))))
    if spread < 1e-4 or np.linalg.matrix_rank(xc, tol=1e-6) < 2:
        raise ValueError('degenerate source calibration geometry')
    covariance = xc.T @ yc
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(2)
    correction[-1, -1] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(xc * xc))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('invalid calibration scale')
    translation = ym - scale * (xm @ rotation)
    predicted = scale * (x @ rotation) + translation
    residual = np.linalg.norm(predicted - y, axis=1)
    rms, maximum = float(np.sqrt(np.mean(residual ** 2))), float(residual.max())
    if not np.isfinite([rms, maximum]).all():
        raise ValueError('non-finite calibration residual')
    return {'scale': scale, 'rotation': rotation, 'translation': translation,
            'rms_m': rms, 'max_m': maximum, 'source_spread_doom': spread}


def _capture_directory_for_source_route(route):
    mapping = {'survey': 'multi', 'object_survey': 'object_multi'}
    if route not in mapping:
        raise ValueError(f'unsupported sparse multiview source route: {route}')
    return mapping[route]


def _video_source_lineage(adapter_root: Path, source_manifest: dict, capture_root: Path):
    """Authenticate the FFV1 adapter package and bind decoded frames to Doom RGB."""
    sys.path.insert(0, str(ROOT / 'experiments' / 'first_person'))
    import video_da3_chain
    report = video_da3_chain.check(adapter_root)
    if report.get('passed') is not True:
        raise ValueError(f'video DA3 adapter check failed: {report.get("checks")}')
    lineage = _json(adapter_root / 'lineage.json')
    if source_manifest.get('route') != 'decoded-video-sparse-multiview':
        raise ValueError('video adapter selected manifest route is invalid')
    source_observations = Path(lineage.get('source', {}).get('observation_directory', '')).resolve()
    observations_root = (capture_root / 'observations').resolve()
    if source_observations.parent != observations_root or source_observations.name not in {'video', 'room_video'}:
        raise ValueError('video lineage source observations differ from Doom capture')
    return lineage, source_observations


def _validate_video_frames(source_manifest, source_manifest_path, lineage, capture_root,
                           capture_package=None, engine=None):
    """Tie selected decoded frames through video package to captured RGB/tics."""
    video_lineage = source_manifest.get('video_lineage')
    if not isinstance(video_lineage, dict):
        raise ValueError('selected video manifest is missing video lineage')
    src = lineage['source']
    if (video_lineage.get('file') != src.get('video_file')
            or video_lineage.get('sha256') != src.get('video_sha256')
            or video_lineage.get('source_manifest_sha256') != src.get('manifest_sha256')
            or video_lineage.get('codec') != 'ffv1'):
        raise ValueError('selected video manifest does not bind original FFV1 package')
    if capture_package is None:
        source_dir = Path(lineage.get('source', {}).get('observation_directory', '')).resolve()
        capture_package = source_dir.name
    if capture_package not in {'video', 'room_video'}:
        raise ValueError('unsupported Doom video observation package')
    capture_manifest_path = capture_root / 'observations' / capture_package / 'manifest.json'
    capture_manifest = _json(capture_manifest_path)
    if capture_manifest.get('route') != 'survey':
        raise ValueError('Doom video capture manifest route must be survey')
    if engine is not None and capture_manifest.get('scene_version') != engine.get('scene_sha256'):
        raise ValueError('video capture manifest scene version mismatch')
    capture_rows = _frames(capture_manifest, capture_manifest_path.parent, 'video capture')
    source_frames = src.get('frames')
    selected = source_manifest.get('frames')
    if not isinstance(source_frames, list) or not isinstance(selected, list) or not selected:
        raise ValueError('video lineage has no selected source frames')
    for row in selected:
        idx = row.get('source_index')
        if not isinstance(idx, int) or idx < 0 or idx >= len(source_frames):
            raise ValueError('selected video frame has invalid source index')
        original = source_frames[idx]
        captured = capture_rows.get(row.get('tic'))
        if (row.get('source_file') != original.get('file')
                or row.get('source_package_sha256') != original.get('packaged_frame_sha256')
                or row.get('source_rgb_sha256') != original.get('rgb_sha256')
                or row.get('tic') != original.get('tic')
                or not captured or row.get('tic') != captured.get('tic')
                or row.get('sha256') != _sha(source_manifest_path.parent / row.get('file', ''))):
            raise ValueError(f'video selected frame lineage mismatch at tic {row.get("tic")}')
        # Capture manifests hash the PPM package; adapter lineage separately
        # binds that package to the decoded FFV1 RGB raster.
        if captured.get('sha256') != original.get('packaged_frame_sha256'):
            raise ValueError(f'video packaged frame differs from Doom capture at tic {row["tic"]}')
    return capture_manifest_path, capture_manifest


def _calibration_quality(fit, cell_size_m):
    if not isinstance(cell_size_m, (int, float)) or not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError('invalid scene floor cell size for calibration quality')
    rms_limit, max_limit = 2.0 * cell_size_m, 5.0 * cell_size_m
    return {'quality_pass': fit['rms_m'] <= rms_limit and fit['max_m'] <= max_limit,
            'rms_limit_m': rms_limit, 'max_limit_m': max_limit,
            'criterion': 'RMS <= 2 floor cells and max <= 5 floor cells'}


def _grid_points(scene, centers, metric_scale):
    from da3_first_person import DA3GridGeometry
    geom = DA3GridGeometry(scene)
    c = np.asarray(centers, dtype=float) * metric_scale
    rel = c - np.asarray(geom.origin)
    return np.column_stack((rel @ np.asarray(geom.axis_u), rel @ np.asarray(geom.axis_v))), geom


def _metric_point(point, fit):
    return fit['scale'] * np.asarray(point, dtype=float) @ fit['rotation'] + fit['translation']


def _status_for_point(point, geom):
    u, v = map(float, point)
    # A point is only observed when the complete player capsule footprint has
    # measured support. Unknown boundary cells must not count as blocked.
    if not geom.supported(u, v):
        return {'status': 'unobserved', 'supported': False, 'blocked': None}
    return {'status': 'observed', 'supported': True,
            'blocked': geom.obstacle_contact(u, 0.0, v) is not None}


def evaluate(scene_run, observation_run, source_manifest_path, capture_root):
    scene_run, observation_run = Path(scene_run), Path(observation_run)
    source_manifest_path, capture_root = Path(source_manifest_path), Path(capture_root)
    metrics, evidence, hashes, calibration = {}, {}, {}, {}
    try:
        scene_run, observation_run, sr, obr = _check_runs(scene_run, observation_run)
        scene_path = scene_run / 'scene.json'
        scene = _json(scene_path)
        obs_manifest_path = observation_run / 'inputs' / 'manifest.json'
        obs_manifest = _json(obs_manifest_path)
        source_dir = Path(obr['input']['source_dir'])
        if source_manifest_path.resolve() != (source_dir / 'manifest.json').resolve():
            raise ValueError('source manifest path differs from checked observation lineage')
        source_manifest = _json(source_manifest_path)
        source_route = source_manifest.get('route')
        if source_manifest != obs_manifest or source_manifest.get('mode') != 'sparse-multiview':
            raise ValueError('source must be a checked sparse multiview manifest')
        if sr.get('observation_manifest_sha256') != _sha(source_manifest_path):
            raise ValueError('scene run source manifest hash mismatch')

        video_mode = source_route == 'decoded-video-sparse-multiview'
        if video_mode:
            adapter_root = source_dir.parent
            lineage, _ = _video_source_lineage(adapter_root, source_manifest, capture_root)
            capture_package = Path(lineage['source']['observation_directory']).name
            capture_manifest_path, capture_manifest = _validate_video_frames(
                source_manifest, source_manifest_path, lineage, capture_root, capture_package)
            capture_route = 'survey'
        else:
            capture_route = _capture_directory_for_source_route(source_route)
            capture_manifest_path = capture_root / 'observations' / capture_route / 'manifest.json'
            capture_manifest = _json(capture_manifest_path)

        held_manifest_path = capture_root / 'observations' / 'held_out' / 'manifest.json'
        engine_path, wad_path = capture_root / 'diagnostics' / 'engine.json', capture_root / 'diagnostics' / 'indoor.wad'
        engine = _json(engine_path)
        if engine.get('scene_sha256') != _sha(wad_path):
            raise ValueError('capture WAD hash does not match engine diagnostics')
        capture_manifest = _json(capture_manifest_path)
        held_manifest = _json(held_manifest_path)
        expected_capture_manifest_route = 'survey' if video_mode else source_route
        if capture_manifest.get('route') != expected_capture_manifest_route or held_manifest.get('route') != 'held_out':
            raise ValueError('capture route manifest names are invalid')
        if source_manifest.get('scene_version') != engine['scene_sha256'] or held_manifest.get('scene_version') != engine['scene_sha256']:
            raise ValueError('RGB manifest scene version mismatch')
        if capture_manifest.get('scene_version') != engine['scene_sha256']:
            raise ValueError('capture manifest scene version mismatch')
        source_rows = _frames(source_manifest, source_manifest_path.parent, 'source')
        capture_rows = _frames(capture_manifest, capture_manifest_path.parent, f'capture {source_route}')
        held_rows = _frames(held_manifest, held_manifest_path.parent, 'held-out')
        if not video_mode:
            for tic, row in source_rows.items():
                full = capture_rows.get(tic)
                if not full or (row['file'], row['sha256']) != (full['file'], full['sha256']):
                    raise ValueError(f'source selected RGB does not match full route at tic {tic}')
        routes = engine.get('routes', {})
        def route_map(name):
            route = routes.get(name)
            if not isinstance(route, list) or not route:
                raise ValueError(f'engine route {name} is missing')
            result = {}
            for row in route:
                if not isinstance(row, dict) or not isinstance(row.get('tic'), int) or row['tic'] in result:
                    raise ValueError(f'engine route {name} has malformed or duplicate tics')
                result[row['tic']] = row
            return result
        survey, held = route_map('survey' if video_mode else source_route), route_map('held_out')
        if set(held_rows) != set(held):
            raise ValueError('held-out RGB manifest does not cover the complete engine route')
        if not set(source_rows) <= set(survey):
            raise ValueError(f'source RGB tics do not align with {source_route} engine route')
        for tic, row in held_rows.items():
            if not isinstance(held[tic].get('depth_sha256'), str):
                raise ValueError('held-out engine route is missing depth evidence')
        hashes = {'scene_run_sha256': _sha(scene_run / 'run.json'), 'observation_run_sha256': _sha(observation_run / 'run.json'),
                  'source_manifest_sha256': _sha(source_manifest_path), 'capture_manifest_sha256': _sha(capture_manifest_path),
                  'heldout_manifest_sha256': _sha(held_manifest_path), 'engine_diagnostics_sha256': _sha(engine_path), 'wad_sha256': _sha(wad_path)}
        # DA3 predicted camera centers are in shared-world coordinates. Apply
        # the same recorded metric scale and floor basis used by scene build.
        from da3_geometry import load_prediction, camera_centers_shared_world
        pred = load_prediction(observation_run / 'prediction.npz')
        centers = camera_centers_shared_world(pred.extrinsics)
        obs_frames = obs_manifest['frames']
        if len(obs_frames) != len(centers) or [f['tic'] for f in obs_frames] != list(source_rows):
            raise ValueError('DA3 frame order does not match selected source route frames')
        metric_scale = float(scene['source']['eye_height_calibration']['depth_to_scene_scale'])
        grid, geom = _grid_points(scene, centers, metric_scale)
        frame_tics = [f['tic'] for f in obs_frames]
        engine_xy = np.array([[survey[t]['camera_x'], survey[t]['camera_y']] for t in frame_tics], dtype=float)
        source_grid = np.array([grid[i] for i in range(len(grid))], dtype=float)
        fit = fit_similarity(engine_xy, source_grid)
        calibration = {'method': 'proper_2d_similarity_source_frames_only', 'frame_count': len(frame_tics),
                       'tics': frame_tics, 'rms_m': fit['rms_m'], 'max_m': fit['max_m'],
                       'source_spread_doom': fit['source_spread_doom'],
                       'scale_m_per_doom_unit': fit['scale']}
        calibration.update(_calibration_quality(fit, geom.cell))
        if not calibration['quality_pass']:
            raise ValueError('source-only calibration residual exceeds scene-cell quality limits')
        route_points = [_metric_point([held[t]['camera_x'], held[t]['camera_y']], fit) for t in sorted(held)]
        route_status = [_status_for_point(p, geom) for p in route_points]
        metrics['heldout_supported_fraction'] = sum(s['supported'] for s in route_status) / len(route_status)
        metrics['heldout_observed_fraction'] = sum(s['status'] == 'observed' for s in route_status) / len(route_status)
        evidence['heldout_route_samples'] = len(route_status)
        landmarks = engine.get('evaluation_geometry', {})
        door = landmarks.get('doorway')
        col = landmarks.get('fixed_column')
        if not isinstance(door, dict) or not isinstance(col, dict):
            raise ValueError('private evaluation landmarks are missing')
        # The doorway is scored at five interior points along its Doom opening.
        margin = 12.0
        door_samples = [_metric_point([door['x'], door['y_min'] + margin + (door['y_max'] - door['y_min'] - 2*margin)*i/4], fit) for i in range(5)]
        door_status = [_status_for_point(p, geom) for p in door_samples]
        observed_door = [s for s in door_status if s['status'] == 'observed']
        metrics['doorway_coverage_fraction'] = len(observed_door) / len(door_status)
        metrics['doorway_passability_fraction'] = (sum(s['supported'] and not s['blocked'] for s in observed_door) / len(observed_door) if observed_door else None)
        metrics['doorway_status'] = 'unobserved' if not observed_door else ('passable' if metrics['doorway_passability_fraction'] == 1 else 'blocked_or_unsupported')
        col_point = _metric_point([col['x'], col['y']], fit)
        col_status = _status_for_point(col_point, geom)
        metrics['column_status'] = 'unobserved' if col_status['status'] == 'unobserved' else ('obstacle' if col_status['blocked'] else 'not_observed_as_obstacle')
        metrics['column_in_trusted_extent'] = col_status['status'] == 'observed'
        evidence['doorway_samples'] = len(door_status)
        evidence['doorway_observed_samples'] = len(observed_door)
        evidence['column_samples'] = 1
        # Validity means evidence is complete and calibration is sound. Metric
        # pass is an independent policy result and does not change validity.
        return {'schema': SCHEMA, 'valid': True, 'metric_pass': None,
                'metric_status': 'not_configured', 'metrics': metrics,
                'evidence_counts': evidence, 'calibration': calibration, 'hashes': hashes, 'errors': []}
    except Exception as exc:
        return {'schema': SCHEMA, 'valid': False, 'metric_pass': None,
                'metric_status': 'not_assessed_invalid_evidence', 'metrics': metrics,
                'evidence_counts': evidence, 'calibration': calibration, 'hashes': hashes,
                'errors': [f'{type(exc).__name__}: {exc}']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene_run', type=Path)
    parser.add_argument('observation_run', type=Path)
    parser.add_argument('source_manifest', type=Path)
    parser.add_argument('capture_root', type=Path)
    args = parser.parse_args()
    report = evaluate(args.scene_run, args.observation_run, args.source_manifest, args.capture_root)
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report['valid'] else 1)


if __name__ == '__main__':
    main()
