"""Read-only held-out Doom geometry evaluation for an inferred scene."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONTROLLER = ROOT / 'experiments' / 'first_person' / 'controller.py'
SCHEMA = 'pwm.heldout-geometry-evaluation.v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _geometry_class():
    spec = importlib.util.spec_from_file_location('pwm_heldout_controller', CONTROLLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SceneGeometry


def _tic_map(route, name):
    if not isinstance(route, list) or not route:
        raise ValueError(f'{name} engine route is missing or empty')
    result = {}
    for row in route:
        if not isinstance(row, dict) or not isinstance(row.get('tic'), int):
            raise ValueError(f'{name} engine route has invalid tic record')
        if row['tic'] in result:
            raise ValueError(f'{name} engine route has duplicate tics')
        for key in ('x', 'y', 'z', 'camera_x', 'camera_y', 'camera_z', 'camera_angle'):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(float(row[key])):
                raise ValueError(f'{name} engine route has invalid {key}')
        result[row['tic']] = row
    return result


def _inside(poly, x, z):
    inside = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and x < (x2-x1)*(z-z1)/(z2-z1) + x1:
            inside = not inside
    return inside


def evaluate(scene_path, source_manifest_path, capture_root):
    scene_path, source_manifest_path, capture_root = map(Path, (scene_path, source_manifest_path, capture_root))
    errors = []
    hashes = {}
    metrics = {}
    evidence = {}
    calibration = {}
    try:
        scene, source = _read(scene_path), _read(source_manifest_path)
        held_path = capture_root / 'observations' / 'held_out' / 'manifest.json'
        engine_path = capture_root / 'diagnostics' / 'engine.json'
        wad_path = capture_root / 'diagnostics' / 'indoor.wad'
        held, engine = _read(held_path), _read(engine_path)
        hashes = {'scene_sha256': sha(scene_path), 'source_manifest_sha256': sha(source_manifest_path),
                  'held_out_manifest_sha256': sha(held_path), 'engine_diagnostics_sha256': sha(engine_path),
                  'wad_sha256': sha(wad_path)}

        def verify_frames(manifest, base):
            checked = 0
            for frame in manifest.get('frames', []):
                filename, expected = frame.get('file'), frame.get('sha256')
                if not isinstance(filename, str) or Path(filename).name != filename:
                    raise ValueError('manifest frame has missing or unsafe file name')
                image_path = base / filename
                if not image_path.is_file() or image_path.is_symlink():
                    raise ValueError(f'manifest frame image is missing or unsafe: {filename}')
                if not isinstance(expected, str):
                    raise ValueError('manifest frame is missing sha256')
                if sha(image_path) != expected:
                    raise ValueError(f'manifest frame hash mismatch: {filename}')
                checked += 1
            return checked

        held_image_count = verify_frames(held, held_path.parent)
        source_image_count = verify_frames(source, source_manifest_path.parent)
        evidence['held_out_rgb_frames_hash_verified'] = held_image_count
        evidence['source_rgb_frames_hash_verified'] = source_image_count

        version = engine.get('scene_sha256')
        if not version or sha(wad_path) != version:
            raise ValueError('diagnostics scene hash does not match indoor.wad')
        if source.get('scene_version') != version or held.get('scene_version') != version:
            raise ValueError('source/held-out manifest scene_version mismatch')
        if source.get('route') not in ('survey', 'decoded-video') or held.get('route') != 'held_out':
            raise ValueError('manifest route names are invalid')

        routes = engine.get('routes', {})
        survey = _tic_map(routes.get('survey'), 'survey')
        held_route = _tic_map(routes.get('held_out'), 'held_out')
        source_frames = source.get('frames')
        held_frames = held.get('frames')
        if not isinstance(source_frames, list) or not source_frames or not isinstance(held_frames, list) or not held_frames:
            raise ValueError('source and held-out manifests require frames')
        for label, frames, route in (('source', source_frames, survey), ('held-out', held_frames, held_route)):
            tics = [f.get('tic') for f in frames if isinstance(f, dict)]
            if len(tics) != len(frames) or len(tics) != len(set(tics)) or any(t not in route for t in tics):
                raise ValueError(f'{label} frame tics do not align with engine route')
        if len(held_route) != len(held_frames):
            raise ValueError('held-out manifest must cover the complete held-out engine route')

        anchor = Path(str(scene.get('evidence', {}).get('anchor_view', ''))).name
        anchor_frame = next((f for f in source_frames if Path(str(f.get('file', ''))).name == anchor), None)
        if not anchor or anchor_frame is None:
            raise ValueError('scene anchor_view is not a source manifest frame')
        anchor_row = survey[anchor_frame['tic']]
        calibration_tic = min(survey)
        calibration_row = survey[calibration_tic]
        eye = float(scene['scale_prior']['player_eye_height_m'])
        dz = float(calibration_row['camera_z']) - float(calibration_row['z'])
        if not math.isfinite(eye) or eye <= 0 or dz <= 0:
            raise ValueError('invalid anchor eye-height scale calibration')
        scale = eye / dz
        calibration = {'anchor_tic': anchor_frame['tic'], 'initial_tic': calibration_tic,
                       'eye_height_doom_units': dz, 'scale_m_per_doom_unit': scale}
        angle = math.radians(float(anchor_row['camera_angle']))
        ax, ay = float(anchor_row['camera_x']), float(anchor_row['camera_y'])

        def local(row):
            dx, dy = float(row['x']) - ax, float(row['y']) - ay
            forward = dx * math.cos(angle) + dy * math.sin(angle)
            right = dx * math.sin(angle) - dy * math.cos(angle)
            return right * scale, forward * scale

        Geometry = _geometry_class()
        geometry = Geometry.from_scene(scene)
        positions = [local(held_route[f['tic']]) for f in held_frames]
        supported = [geometry.can_occupy(x, z) for x, z in positions]
        metrics['supported_route_fraction'] = sum(supported) / len(supported)
        evidence['held_out_route_samples'] = len(supported)

        landmarks = engine.get('evaluation_geometry')
        doorway = landmarks.get('doorway') if isinstance(landmarks, dict) else None
        column = landmarks.get('fixed_column') if isinstance(landmarks, dict) else None
        if not isinstance(doorway, dict) or not isinstance(column, dict):
            raise ValueError('private evaluation landmarks are missing')
        dx0 = float(doorway['x'])
        ymin, ymax = float(doorway['y_min']), float(doorway['y_max'])
        # A capsule cannot occupy the linedef endpoints. Keep samples inside
        # the opening by at least the inferred player radius in Doom units.
        margin = min((ymax-ymin)*0.2, max(1.0, geometry.radius / scale))
        door_samples = [local({'x': dx0, 'y': ymin + margin + (ymax-ymin-2*margin)*i/4})
                        for i in range(5)]
        crosses = False
        ordered_route = [held_route[tic] for tic in sorted(held_route)]
        for before, after in zip(ordered_route, ordered_route[1:]):
            x1, x2 = float(before['x']), float(after['x'])
            if (x1-dx0)*(x2-dx0) < 0:
                t = (dx0-x1)/(x2-x1)
                y_cross = float(before['y']) + t*(float(after['y'])-float(before['y']))
                if ymin + margin <= y_cross <= ymax - margin:
                    crosses = True
                    break
        if not crosses:
            raise ValueError('held-out engine route does not cross the doorway opening')
        evidence['held_out_doorway_crossings'] = 1
        door_pass = [geometry.can_occupy(x, z) for x, z in door_samples]
        metrics['doorway_sample_passability_fraction'] = sum(door_pass) / len(door_pass)
        evidence['doorway_samples'] = len(door_pass)

        cx, cz = local({'x': float(column['x']), 'y': float(column['y'])})
        in_trusted = _inside(scene['trusted_extent']['polygon_xz_m'], cx, cz)
        wall_segments = geometry.contact(cx, geometry.floor_y, cz)['wall_segment_indices']
        metrics['fixed_column_in_trusted_extent'] = bool(in_trusted)
        metrics['fixed_column_blocked_by_wall'] = bool(wall_segments) if in_trusted else None
        evidence['fixed_column_samples'] = 1
        evidence['fixed_column_wall_segments'] = len(wall_segments) if in_trusted else 0
        report = {'schema': SCHEMA, 'valid': True, 'metrics': metrics,
                  'evidence_counts': evidence, 'calibration': calibration,
                  'hashes': hashes, 'errors': []}
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        report = {'schema': SCHEMA, 'valid': False, 'metrics': metrics,
                  'evidence_counts': evidence, 'calibration': calibration,
                  'hashes': hashes, 'errors': errors}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene_json', type=Path)
    parser.add_argument('source_manifest_json', type=Path)
    parser.add_argument('capture_root', type=Path)
    args = parser.parse_args()
    report = evaluate(args.scene_json, args.source_manifest_json, args.capture_root)
    print(json.dumps(report, sort_keys=True, indent=2))
    raise SystemExit(0 if report['valid'] else 1)


if __name__ == '__main__':
    main()
