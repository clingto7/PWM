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


def _anchor_frame(scene, source, source_manifest_path, source_manifest, video_pipeline_root=None):
    """Resolve a #32 selected video frame to its hash-verified source record."""
    anchor = scene.get('evidence', {}).get('anchor_view')
    if not isinstance(anchor, str) or Path(anchor).name != anchor or not anchor:
        raise ValueError('scene anchor_view must be a frame name')
    source_frames = source_manifest.get('frames')
    if not isinstance(source_frames, list):
        raise ValueError('source manifest frames are missing')
    direct = [f for f in source_frames if isinstance(f, dict) and f.get('file') == anchor]
    if len(direct) == 1:
        return direct[0]
    if direct:
        raise ValueError('scene anchor_view is ambiguous in source manifest')

    if source.get('schema') != 'pwm.first-person-video.v1':
        raise ValueError('scene anchor_view is not a source manifest frame')
    selection = source.get('source', {}).get('frame_selection')
    selected = selection.get('selected_frames') if isinstance(selection, dict) else None
    source_indices = selection.get('selected_source_indices') if isinstance(selection, dict) else None
    if video_pipeline_root is None:
        raise ValueError('video pipeline root is required for selected-frame anchor mapping')
    video_pipeline_root = Path(video_pipeline_root)
    output_manifest_path = video_pipeline_root / 'manifest.json'
    output_manifest = _read(output_manifest_path)
    artifact_hashes = output_manifest.get('outputs_sha256')
    if (source.get('schema') != 'pwm.first-person-video.v1' or
            not isinstance(artifact_hashes, dict) or
            artifact_hashes.get('source.json') != sha(video_pipeline_root / 'source.json')):
        raise ValueError('video source artifact is not bound to its output manifest')
    decoded_manifest_path = video_pipeline_root / 'decoded_observations' / 'manifest.json'
    decoded_dir = decoded_manifest_path.parent
    try:
        decoded_manifest = _read(decoded_manifest_path)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError('video decoded-observation manifest is missing or invalid') from exc
    decoded_frames = decoded_manifest.get('frames')
    if (not isinstance(selected, list) or not isinstance(decoded_frames, list) or
            not isinstance(source_indices, list) or len(selected) != len(source_indices) or
            len(selected) != len(decoded_frames)):
        raise ValueError('video selected-frame lineage is missing')
    if artifact_hashes.get('decoded_observations/manifest.json') != sha(decoded_manifest_path):
        raise ValueError('decoded-observation manifest is not bound to video output manifest')
    try:
        slot = int(anchor[:-4])
    except ValueError as exc:
        raise ValueError('scene anchor_view is not a numbered selected video frame') from exc
    if slot < 0 or slot >= len(selected):
        raise ValueError('scene anchor_view selection slot is out of range')
    decoded = decoded_frames[slot]
    if not isinstance(decoded, dict) or decoded.get('file') != anchor:
        raise ValueError('decoded video manifest slot does not match scene anchor')
    decoded_path = decoded_dir / anchor
    if (artifact_hashes.get(f'decoded_observations/{anchor}') != sha(decoded_path) or
            decoded_path.is_symlink() or not decoded_path.is_file() or
            not isinstance(decoded.get('sha256'), str) or sha(decoded_path) != decoded['sha256']):
        raise ValueError('selected video anchor RGB hash mismatch')
    source_record = selected[slot]
    if not isinstance(source_record, dict):
        raise ValueError('selected video anchor lineage is invalid')
    if source_indices[slot] != source_record.get('index'):
        raise ValueError('selected source index does not match video lineage')
    if source_record.get('file') != next((f.get('file') for f in source_frames
                                          if isinstance(f, dict) and f.get('tic') == source_record.get('tic')), None):
        raise ValueError('selected video anchor source filename does not match source manifest')
    if decoded.get('tic') != source_record.get('tic'):
        raise ValueError('selected video anchor tic does not match lineage')
    raw_hash = source_record.get('rgb_sha256')
    original_name = source_record.get('file')
    originals = [f for f in source_frames if isinstance(f, dict) and f.get('file') == original_name
                 and f.get('tic') == source_record.get('tic')]
    if len(originals) != 1 or not isinstance(raw_hash, str):
        raise ValueError('selected video anchor has no unique original source frame')
    original = originals[0]
    original_path = source_manifest_path.parent / original_name
    if (Path(original_name).name != original_name or original_path.is_symlink() or
            not original_path.is_file() or not isinstance(original.get('sha256'), str) or
            sha(original_path) != original['sha256']):
        raise ValueError('original video source RGB hash mismatch')
    # PPM payload hash differs from RGB raster hash; verify the raster bytes.
    import re
    data = original_path.read_bytes()
    match = re.match(rb'P6\s+(?:#.*?\s+)?(\d+)\s+(?:#.*?\s+)?(\d+)\s+(?:#.*?\s+)?(\d+)\s', data, re.S)
    selected_data = decoded_path.read_bytes()
    selected_match = re.match(rb'P6\s+(?:#.*?\s+)?(\d+)\s+(?:#.*?\s+)?(\d+)\s+(?:#.*?\s+)?(\d+)\s', selected_data, re.S)
    if (not match or not selected_match or int(match.group(3)) != 255 or
            int(selected_match.group(3)) != 255 or
            hashlib.sha256(data[match.end():]).hexdigest() != raw_hash or
            hashlib.sha256(selected_data[selected_match.end():]).hexdigest() != raw_hash):
        raise ValueError('original video source RGB hash does not match selected-frame lineage')
    return original


def evaluate(scene_path, source_manifest_path, capture_root, video_pipeline_root=None):
    scene_path, source_manifest_path, capture_root = map(Path, (scene_path, source_manifest_path, capture_root))
    errors = []
    hashes = {}
    metrics = {}
    evidence = {}
    calibration = {}
    try:
        scene, source_manifest = _read(scene_path), _read(source_manifest_path)
        source = {}
        video_source_path = Path(video_pipeline_root) / 'source.json' if video_pipeline_root else None
        if video_source_path and video_source_path.is_file():
            source = _read(video_source_path)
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
        source_image_count = verify_frames(source_manifest, source_manifest_path.parent)
        evidence['held_out_rgb_frames_hash_verified'] = held_image_count
        evidence['source_rgb_frames_hash_verified'] = source_image_count

        version = engine.get('scene_sha256')
        if not version or sha(wad_path) != version:
            raise ValueError('diagnostics scene hash does not match indoor.wad')
        if source_manifest.get('scene_version') != version or held.get('scene_version') != version:
            raise ValueError('source/held-out manifest scene_version mismatch')
        if source_manifest.get('route') not in ('survey', 'decoded-video') or held.get('route') != 'held_out':
            raise ValueError('manifest route names are invalid')

        routes = engine.get('routes', {})
        survey = _tic_map(routes.get('survey'), 'survey')
        held_route = _tic_map(routes.get('held_out'), 'held_out')
        source_frames = source_manifest.get('frames')
        held_frames = held.get('frames')
        if not isinstance(source_frames, list) or not source_frames or not isinstance(held_frames, list) or not held_frames:
            raise ValueError('source and held-out manifests require frames')
        for label, frames, route in (('source', source_frames, survey), ('held-out', held_frames, held_route)):
            tics = [f.get('tic') for f in frames if isinstance(f, dict)]
            if len(tics) != len(frames) or len(tics) != len(set(tics)) or any(t not in route for t in tics):
                raise ValueError(f'{label} frame tics do not align with engine route')
        if len(held_route) != len(held_frames):
            raise ValueError('held-out manifest must cover the complete held-out engine route')

        anchor_frame = _anchor_frame(scene, source, source_manifest_path, source_manifest,
                                     video_pipeline_root)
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
    parser.add_argument('--video-pipeline-root', type=Path)
    args = parser.parse_args()
    report = evaluate(args.scene_json, args.source_manifest_json, args.capture_root,
                      video_pipeline_root=args.video_pipeline_root)
    print(json.dumps(report, sort_keys=True, indent=2))
    raise SystemExit(0 if report['valid'] else 1)


if __name__ == '__main__':
    main()
