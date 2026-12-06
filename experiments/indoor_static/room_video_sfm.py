"""CPU-only COLMAP pose diagnostic for the verified Issue #41 room video.

This produces an SfM reconstruction diagnostic, not a room or scene claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.first_person.video import read_source
from experiments.indoor_static import room_video_floor_vo as floor_vo

SCHEMA = 'pwm.room-video-sfm.v1'
SCHEMA_OVERLAP = 'pwm.room-video-sfm.v2'
SCHEMA_VO_PRIOR = 'pwm.room-video-sfm-vo-prior.v1'
STRIDE = 5
MAX_STRIDE = 302
DEFAULT_OVERLAP = 10
CAMERA = {'model': 'PINHOLE', 'width': 320, 'height': 240,
          'params': [160.0, 160.0, 160.0, 120.0], 'fov_degrees': 90}
PYCOLMAP_VERSION = '4.2.1'
MAX_ADJACENT_STEP_TO_P90 = 8.0
VO_PRIOR_COVARIANCE_M2 = [[4.0, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 4.0]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_indices(frame_count: int, stride: int = STRIDE) -> list[int]:
    if frame_count < 2 or type(stride) is not int or not 1 <= stride <= MAX_STRIDE:
        raise ValueError(f'source must contain at least two frames and stride must be in [1, {MAX_STRIDE}]')
    indices = list(range(0, frame_count, stride))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return indices


def _validate_selection(record: dict, frame_count: int) -> list[int]:
    selection = record.get('selection', {})
    stride = selection.get('stride')
    indices = select_indices(frame_count, stride)
    expected = {'policy': 'chronological_stride_plus_final', 'stride': stride,
                'indices': indices, 'count': len(indices)}
    if selection != expected:
        raise ValueError('selection policy mismatch')
    return indices


def _inventory(root: Path):
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name != 'manifest.json'}


def _write_manifest(root: Path, record: dict):
    record['outputs_sha256'] = _inventory(root)
    (root / 'manifest.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')


def _write_images(folder: Path, manifest: dict, selected: list[int], images: list[bytes], frames: list[dict]):
    folder.mkdir(parents=True)
    width, height = manifest['camera']['width'], manifest['camera']['height']
    records = []
    for i, index in enumerate(selected):
        raw = images[index]
        name = f'{i:05d}.png'
        try:
            from PIL import Image
            Image.frombytes('RGB', (width, height), raw).save(folder / name, format='PNG', optimize=False)
        except ImportError as exc:
            raise RuntimeError('Pillow is required to encode lossless selected PNG images') from exc
        src = frames[index]
        records.append({'file': name, 'source_index': index, 'tic': src['tic'],
                        'time_seconds': src['time_seconds'], 'source_file': src['file'],
                        'source_rgb_sha256': src['rgb_sha256'],
                        'converted_sha256': sha256(folder / name)})
    return records


def _verify_images(folder: Path, records: list[dict], selected: list[int], images: list[bytes], frames: list[dict], camera: dict):
    if [r.get('source_index') for r in records] != selected:
        raise ValueError('converted image selection lineage mismatch')
    if sorted(p.name for p in folder.iterdir()) != [f'{i:05d}.png' for i in range(len(selected))]:
        raise ValueError('image folder contains missing or unexpected selected images')
    from PIL import Image
    for i, index in enumerate(selected):
        rec = records[i]
        src = frames[index]
        if any(rec.get(k) != v for k, v in {
            'tic': src['tic'], 'time_seconds': src['time_seconds'], 'source_file': src['file'],
            'source_rgb_sha256': src['rgb_sha256'], 'file': f'{i:05d}.png'}.items()):
            raise ValueError('converted image source lineage mismatch')
        path = folder / rec['file']
        if sha256(path) != rec.get('converted_sha256'):
            raise ValueError('converted image hash mismatch')
        with Image.open(path) as im:
            if im.size != (camera['width'], camera['height']) or im.convert('RGB').tobytes() != images[index]:
                raise ValueError('converted image RGB differs from authenticated source')


def _model_metrics(model, image_names: list[str], output: Path):
    regs = []
    points = []
    for image_id, image in sorted(model.images.items()):
        if not image.has_pose:
            continue
        pose = image.cam_from_world()
        regs.append({'image_id': int(image_id), 'name': image.name,
                     'registered': True, 'qvec': [float(x) for x in pose.rotation.quat],
                     'tvec': [float(x) for x in pose.translation]})
    registered_names = [r['name'] for r in regs]
    if len(registered_names) != len(set(registered_names)):
        raise ValueError('SfM model contains duplicate registered image names')
    if not set(registered_names).issubset(set(image_names)):
        raise ValueError('SfM model registered an image outside the selected input set')
    errors = []
    for point in model.points3D.values():
        if math.isfinite(float(point.error)):
            errors.append(float(point.error))
    return {'registered_count': len(regs), 'registered_images': regs,
            'point3d_count': len(model.points3D),
            'reprojection_error_mean_px': sum(errors) / len(errors) if errors else None,
            'reprojection_error_median_px': sorted(errors)[len(errors)//2] if errors else None}


def assess_pose_continuity(registered_images: list[dict], image_names: list[str]) -> dict:
    """Reject large chronological jumps without using engine poses or scale.

    A continuous RGB video can contain stops and turns. We therefore compare
    adjacent camera translations with the route's upper typical step, rather
    than requiring every step to be nonzero or imposing a metric speed limit.
    This gate catches gross registration jumps; it does not certify low drift.
    """
    by_name = {image['name']: image for image in registered_images}
    if len(by_name) != len(registered_images) or set(by_name) != set(image_names):
        return {'passes_adjacent_step_gate': False, 'status': 'incomplete_registration',
                'registered_count': len(registered_images), 'expected_count': len(image_names)}
    centers = []
    for name in image_names:
        pose = by_name[name]
        q = np.asarray(pose['qvec'], dtype=np.float64)
        t = np.asarray(pose['tvec'], dtype=np.float64)
        if q.shape != (4,) or t.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(t).all():
            raise ValueError('SfM pose contains invalid quaternion or translation')
        if not np.isclose(np.linalg.norm(q), 1.0, atol=1e-3, rtol=0):
            raise ValueError('SfM pose quaternion is not normalized')
        x, y, z, w = q  # pycolmap Rotation3d.quat uses xyzw order.
        rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
        ])
        centers.append(-rotation.T @ t)
    steps = np.linalg.norm(np.diff(np.asarray(centers), axis=0), axis=1)
    reference = float(np.percentile(steps, 90))
    if not np.isfinite(reference) or reference <= 1e-10:
        return {'passes_adjacent_step_gate': False, 'status': 'insufficient_translation',
                'registered_count': len(registered_images), 'expected_count': len(image_names)}
    jumps = [int(i) for i, step in enumerate(steps)
             if step > MAX_ADJACENT_STEP_TO_P90 * reference]
    return {'passes_adjacent_step_gate': not jumps,
            'status': 'continuous_at_adjacent_step_gate' if not jumps else 'discontinuous_pose',
            'registered_count': len(registered_images), 'expected_count': len(image_names),
            'reference_step_p90_model_units': reference,
            'maximum_step_model_units': float(np.max(steps)),
            'maximum_step_to_p90': float(np.max(steps) / reference),
            'jump_after_selected_indices': jumps,
            'maximum_allowed_step_to_p90': MAX_ADJACENT_STEP_TO_P90}


def _pose_continuity_for_models(models: list[dict], image_names: list[str]) -> dict:
    complete = next((model for model in models
                     if model['registered_count'] == len(image_names)
                     and model['point3d_count'] > 0), None)
    return assess_pose_continuity(complete['registered_images'] if complete else [], image_names)


def _jsonable_camera(camera):
    return {'camera_id': int(camera.camera_id), 'model': camera.model_name,
            'width': int(camera.width), 'height': int(camera.height),
            'params': [float(x) for x in camera.params]}


def _validate_source_identity(source: Path, manifest: dict, frame_count: int) -> None:
    camera = manifest.get('camera', {})
    if (source.name != 'room_video' or manifest.get('route') != 'survey'
            or frame_count != 302 or camera.get('width') != 320
            or camera.get('height') != 240 or camera.get('fov_degrees') != 90):
        raise ValueError('expected 302-frame 320x240 90-degree survey room_video source')


def _validated_model_directory(output: Path, model_record: dict) -> Path:
    model_index = model_record.get('model_index')
    if not isinstance(model_index, int) or model_index < 0:
        raise ValueError('invalid saved model index')
    expected = f'sparse/{model_index:03d}'
    if model_record.get('directory') != expected:
        raise ValueError('saved model directory does not match model index')
    path = output / expected
    sparse_root = output / 'sparse'
    if (path.is_symlink() or sparse_root.is_symlink()
            or not path.resolve().is_relative_to(sparse_root.resolve())
            or not path.is_dir()):
        raise ValueError('saved model directory is missing or escapes output')
    return path


def _write_model(model, model_path: Path) -> None:
    model_path.mkdir(parents=True, exist_ok=True)
    model.write(str(model_path))


def _serialized_model_metrics(pycolmap, model, model_path: Path, image_names: list[str], output: Path):
    """Summarize the exact representation that the checker will reopen."""
    _write_model(model, model_path)
    saved_model = pycolmap.Reconstruction(str(model_path))
    return (_model_metrics(saved_model, image_names, output), saved_model)


def _validate_overlap(overlap: int) -> int:
    if type(overlap) is not int or not 1 <= overlap <= DEFAULT_OVERLAP:
        raise ValueError(f'sequential overlap must be in [1, {DEFAULT_OVERLAP}]')
    return overlap


def _matching_diagnostics(database: Path, image_records: list[dict], overlap: int) -> dict:
    """Verify COLMAP's logarithmic sequential pairs respect the declared policy.

    pycolmap's ``overlap`` is a count of powers-of-two offsets, not a maximum
    frame distance: overlap=5 proposes offsets 1, 2, 4, 8, and 16.
    """
    order = {record['file']: index for index, record in enumerate(image_records)}
    counts = {}
    offsets = {1 << exponent for exponent in range(overlap)}
    with sqlite3.connect(database) as db:
        image_ids = {row[0]: order[row[1]] for row in db.execute('SELECT image_id, name FROM images')}
        if len(image_ids) != len(order):
            raise ValueError('SfM database image inventory differs from selected RGB')
        for table in ('matches', 'two_view_geometries'):
            pairs = [row[0] for row in db.execute(f'SELECT pair_id FROM {table}')]
            for pair in pairs:
                first, second = divmod(pair, 2147483647)
                span = (abs(image_ids[first] - image_ids[second])
                        if first in image_ids and second in image_ids else 0)
                if span not in offsets:
                    raise ValueError(f'SfM {table} pair exceeds declared sequential overlap')
            counts[table] = len(pairs)
    return {'policy': 'logarithmic_sequential', 'overlap': overlap,
            'offsets': [1 << exponent for exponent in range(overlap)],
            'candidate_pair_counts': counts}


def _vo_prior_positions(vo_record: dict, frames: list[dict]) -> list[list[float]]:
    """Use only the authenticated RGB floor-VO chain as metric position prior."""
    if (vo_record.get('outcome') != 'pose_diagnostic_complete'
            or vo_record.get('frames') != floor_vo.frame_lineage(frames)):
        raise ValueError('VO prior frame lineage or outcome mismatch')
    edges = vo_record.get('edges')
    if not isinstance(edges, list) or len(edges) != len(frames) - 1:
        raise ValueError('VO prior edge count mismatch')
    positions = [[0.0, 0.0, 0.0]]
    for index, edge in enumerate(edges):
        if (edge.get('from_index') != index or edge.get('to_index') != index + 1
                or edge.get('status') != 'fit'):
            raise ValueError('VO prior edge continuity mismatch')
        center = np.asarray(edge.get('camera_center_m'), dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError('VO prior camera center invalid')
        positions.append([float(center[0]), 0.0, float(center[1])])
    return positions


def _checked_vo_prior(vo_dir: Path, frames: list[dict]) -> dict:
    vo_dir = Path(vo_dir).resolve()
    result = floor_vo.check(vo_dir)
    if not result.get('passed'):
        raise ValueError('RGB floor-VO prior independent check failed')
    record = json.loads((vo_dir / 'artifact.json').read_text())
    return {'directory': str(vo_dir), 'artifact_sha256': sha256(vo_dir / 'artifact.json'),
            'manifest_sha256': sha256(vo_dir / 'manifest.json'),
            'covariance_m2': VO_PRIOR_COVARIANCE_M2,
            'positions_m': _vo_prior_positions(record, frames)}


def _database_prior_positions(database: Path, image_records: list[dict], pycolmap) -> list[list[float]]:
    # Database.open may perform a schema write even when only reading. Open a
    # disposable copy so a later independent check cannot mutate hashed output.
    with tempfile.TemporaryDirectory(dir=Path(database).parent) as scratch:
        probe = Path(scratch) / 'database.db'
        shutil.copy2(database, probe)
        with pycolmap.Database.open(str(probe)) as db:
            images = {image.name: image for image in db.read_all_images()}
            priors = db.read_all_pose_priors()
    if len(images) != len(image_records) or len(priors) != len(image_records):
        raise ValueError('SfM VO prior database count mismatch')
    ordered = []
    for entry in image_records:
        image = images.get(entry['file'])
        if image is None:
            raise ValueError('SfM VO prior image name mismatch')
        matched = [prior for prior in priors if prior.corr_data_id == image.data_id]
        if len(matched) != 1:
            raise ValueError('SfM VO prior correspondence mismatch')
        prior = matched[0]
        if (prior.coordinate_system != pycolmap.PosePriorCoordinateSystem.CARTESIAN
                or not prior.has_position_cov()
                or not np.allclose(prior.position_covariance, VO_PRIOR_COVARIANCE_M2,
                                   atol=1e-12, rtol=0)):
            raise ValueError('SfM VO prior covariance or coordinate system mismatch')
        ordered.append([float(value) for value in prior.position])
    return ordered


def _run_colmap(images_dir: Path, database: Path, sparse_dir: Path, overlap: int,
                prior_positions: list[list[float]] | None = None):
    import pycolmap
    version = getattr(pycolmap, '__version__', None)
    if version != PYCOLMAP_VERSION:
        raise RuntimeError(f'pycolmap {PYCOLMAP_VERSION} required, found {version!r}')
    database.parent.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True)
    extract = pycolmap.FeatureExtractionOptions(use_gpu=False, num_threads=1)
    reader = pycolmap.ImageReaderOptions(camera_model='PINHOLE', camera_params='160,160,160,120')
    pycolmap.extract_features(database_path=str(database), image_path=str(images_dir),
        image_names=sorted(p.name for p in images_dir.glob('*.png')),
        camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
        extraction_options=extract, device=pycolmap.Device.cpu)
    if prior_positions is not None:
        names = sorted(p.name for p in images_dir.glob('*.png'))
        if len(names) != len(prior_positions):
            raise ValueError('VO prior selection length mismatch')
        with pycolmap.Database.open(str(database)) as db:
            images = {image.name: image for image in db.read_all_images()}
            if set(images) != set(names):
                raise ValueError('VO prior database image inventory mismatch')
            for name, position in zip(names, prior_positions):
                prior = pycolmap.PosePrior()
                prior.corr_data_id = images[name].data_id
                prior.position = np.asarray(position, dtype=np.float64)
                prior.position_covariance = np.asarray(VO_PRIOR_COVARIANCE_M2, dtype=np.float64)
                prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
                db.write_pose_prior(prior)
        measured = _database_prior_positions(database,
            [{'file': name} for name in names], pycolmap)
        if not np.allclose(measured, prior_positions, atol=1e-12, rtol=0):
            raise ValueError('VO priors differ after database write')
    pairing = pycolmap.SequentialPairingOptions(overlap=overlap)
    matching = pycolmap.FeatureMatchingOptions(use_gpu=False, num_threads=1)
    pycolmap.match_sequential(database_path=str(database), pairing_options=pairing,
        matching_options=matching, device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions(ba_use_gpu=False, num_threads=1,
        ba_refine_focal_length=False, ba_refine_principal_point=False,
        ba_refine_extra_params=False)
    if prior_positions is not None:
        options.use_prior_position = True
        options.use_robust_loss_on_prior_position = True
    models = pycolmap.incremental_mapping(database_path=str(database), image_path=str(images_dir),
        output_path=str(sparse_dir), options=options)
    return pycolmap, models


def run(observations: Path, output: Path, stride: int = STRIDE,
        overlap: int = DEFAULT_OVERLAP, vo_prior: Path | None = None):
    observations, output = Path(observations).resolve(), Path(output).resolve()
    select_indices(2, stride)
    _validate_overlap(overlap)
    if vo_prior is not None and stride != 1:
        raise ValueError('VO position priors require full-route stride 1')
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    schema = SCHEMA_VO_PRIOR if vo_prior is not None else SCHEMA_OVERLAP
    record = {'schema': schema, 'status': 'running', 'stage': 'source_validation'}
    (output / 'manifest.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    started = time.perf_counter()
    stage = 'source_validation'
    try:
        source, source_manifest, video, images, frames = read_source(observations)
        _validate_source_identity(source, source_manifest, len(frames))
        selected = select_indices(len(frames), stride)
        prior = _checked_vo_prior(vo_prior, frames) if vo_prior is not None else None
        image_records = _write_images(output / 'images', source_manifest, selected, images, frames)
        _verify_images(output / 'images', image_records, selected, images, frames, source_manifest['camera'])
        stage = 'sfm'
        database = output / 'database.db'
        sparse = output / 'sparse'
        pycolmap, models = _run_colmap(output / 'images', database, sparse, overlap,
                                      prior['positions_m'] if prior is not None else None)
        matching = _matching_diagnostics(database, image_records, overlap)
        if prior is not None:
            measured = _database_prior_positions(database, image_records, pycolmap)
            if not np.allclose(measured, prior['positions_m'], atol=1e-12, rtol=0):
                raise ValueError('SfM VO prior database position mismatch')
        disconnected = []
        summaries = []
        for model_id, model in sorted(models.items()):
            model_path = sparse / f'{int(model_id):03d}'
            metrics, saved_model = _serialized_model_metrics(
                pycolmap, model, model_path,
                sorted(p.name for p in (output / 'images').glob('*.png')), output)
            metrics.update({'model_index': int(model_id), 'directory': model_path.relative_to(output).as_posix(),
                            'camera': _jsonable_camera(sorted(saved_model.cameras.values(), key=lambda c: c.camera_id)[0]) if saved_model.cameras else None})
            if metrics['registered_count'] > 0:
                if len(saved_model.cameras) != 1:
                    raise ValueError(f'SfM model {model_id} must have exactly one camera')
                if metrics['camera'] is not None and {k: metrics['camera'][k] for k in ('model', 'width', 'height', 'params')} != {
                        'model': 'PINHOLE', 'width': 320, 'height': 240,
                        'params': [160.0, 160.0, 160.0, 120.0]}:
                    raise ValueError(f'SfM model {model_id} camera differs from fixed nominal intrinsics')
            summaries.append(metrics)
            disconnected.append(metrics['registered_count'])
        expected_params = {'model': 'PINHOLE', 'width': 320, 'height': 240,
                           'params': [160.0, 160.0, 160.0, 120.0]}
        complete_model = any(m['registered_count'] == len(selected) and m['point3d_count'] > 0
                             and {k: m['camera'][k] for k in expected_params} == expected_params
                             for m in summaries if m['camera'] is not None)
        continuity = _pose_continuity_for_models(
            summaries, [record['file'] for record in image_records])
        record = {'schema': schema, 'status': 'complete', 'stage': 'diagnostic',
            'outcome': ('abstained_incomplete_or_degenerate' if not complete_model else
                        'pose_diagnostic_complete' if continuity['passes_adjacent_step_gate'] else
                        'abstained_discontinuous_pose'),
            'claim': 'sfm_pose_diagnostic_only_no_scene_claim',
            'runtime': {'pycolmap_version': pycolmap.__version__, 'device': 'cpu', 'threads': 1},
            'source': {'directory': str(source), 'manifest_sha256': sha256(source / 'manifest.json'),
                'video_file': video.name, 'video_sha256': sha256(video), 'frame_count': len(frames),
                'camera': source_manifest['camera'], 'frames': frames},
            'selection': {'policy': 'chronological_stride_plus_final', 'stride': stride,
                'indices': selected, 'count': len(selected)},
            'matching': matching,
            **({'vo_position_prior': prior} if prior is not None else {}),
            'images': image_records,
            'intrinsics': {'model': 'PINHOLE', 'width': 320, 'height': 240,
                'params': [160.0, 160.0, 160.0, 120.0], 'source': 'manifest_nominal_fov_90'},
            'models': summaries, 'disconnected_model_registered_counts': disconnected,
            'pose_continuity': continuity,
            'timing_s': {'total': time.perf_counter() - started}}
        _write_manifest(output, record)
        check(output)
        return record
    except Exception as exc:
        record.update({'status': 'failed', 'stage': stage,
            'failure': {'type': type(exc).__name__, 'reason': str(exc)},
            'timing_s': {'total': time.perf_counter() - started}})
        _write_manifest(output, record)
        raise


def check(output: Path):
    output = Path(output).resolve()
    record = json.loads((output / 'manifest.json').read_text())
    if record.get('schema') not in (SCHEMA, SCHEMA_OVERLAP, SCHEMA_VO_PRIOR) or record.get('status') != 'complete':
        raise ValueError('SfM diagnostic output is not complete')
    if _inventory(output) != record.get('outputs_sha256'):
        raise ValueError('output inventory hash mismatch')
    src = Path(record['source']['directory'])
    source, manifest, video, images, frames = read_source(src)
    _validate_source_identity(source, manifest, len(frames))
    if (str(source) != record['source']['directory'] or sha256(src / 'manifest.json') != record['source']['manifest_sha256']
        or video.name != record['source']['video_file'] or sha256(video) != record['source']['video_sha256']
        or frames != record['source']['frames']):
        raise ValueError('source lineage mismatch')
    selected = _validate_selection(record, len(frames))
    _verify_images(output / 'images', record.get('images', []), selected, images, frames, manifest['camera'])
    if record['schema'] in (SCHEMA_OVERLAP, SCHEMA_VO_PRIOR):
        declared = record.get('matching', {})
        overlap = _validate_overlap(declared.get('overlap'))
        measured = _matching_diagnostics(output / 'database.db', record['images'], overlap)
        if declared.get('policy') == 'sequential' and overlap <= 2:
            measured = {'policy': 'sequential', 'overlap': overlap,
                        'candidate_pair_counts': measured['candidate_pair_counts']}
        if declared != measured:
            raise ValueError('SfM matching metadata differs from saved database')
    if record.get('intrinsics') != {'model': 'PINHOLE', 'width': 320, 'height': 240,
            'params': [160.0, 160.0, 160.0, 120.0], 'source': 'manifest_nominal_fov_90'}:
        raise ValueError('camera intrinsics mismatch')
    # Model files are part of the hashed inventory. Re-open them with the
    # runtime and recompute poses, registration, camera parameters and errors.
    import pycolmap
    if getattr(pycolmap, '__version__', None) != record.get('runtime', {}).get('pycolmap_version'):
        raise ValueError('pycolmap runtime version mismatch')
    if record['schema'] == SCHEMA_VO_PRIOR:
        declared_prior = record.get('vo_position_prior', {})
        if declared_prior != _checked_vo_prior(Path(declared_prior['directory']), frames):
            raise ValueError('SfM VO prior provenance or positions mismatch')
        saved_positions = _database_prior_positions(output / 'database.db', record['images'], pycolmap)
        if not np.allclose(saved_positions, declared_prior['positions_m'], atol=1e-12, rtol=0):
            raise ValueError('SfM VO prior database mismatch')
    elif 'vo_position_prior' in record:
        raise ValueError('VO priors declared for unprioritized SfM artifact')
    actual_models = []
    for saved in record.get('models', []):
        model_path = _validated_model_directory(output, saved)
        model = pycolmap.Reconstruction(str(model_path))
        metrics = _model_metrics(model, [r['file'] for r in record['images']], output)
        cameras = sorted(model.cameras.values(), key=lambda c: c.camera_id)
        camera = _jsonable_camera(cameras[0]) if cameras else None
        expected_params = {'model': 'PINHOLE', 'width': 320, 'height': 240,
                           'params': [160.0, 160.0, 160.0, 120.0]}
        invalid_camera = (metrics['registered_count'] > 0 and
            (len(cameras) != 1 or camera is None or
             {k: camera[k] for k in expected_params} != expected_params))
        if (metrics != {k: saved[k] for k in metrics} or camera != saved.get('camera')
                or invalid_camera):
            raise ValueError('saved SfM model metrics or camera mismatch')
        actual_models.append(metrics['registered_count'])
    if actual_models != record.get('disconnected_model_registered_counts'):
        raise ValueError('disconnected model summary mismatch')
    expected_params = {'model': 'PINHOLE', 'width': 320, 'height': 240,
                       'params': [160.0, 160.0, 160.0, 120.0]}
    complete_model = any(m['registered_count'] == len(selected) and m['point3d_count'] > 0
                         and m['camera'] is not None
                         and {k: m['camera'][k] for k in expected_params} == expected_params
                         for m in record.get('models', []))
    continuity = _pose_continuity_for_models(
        record.get('models', []), [entry['file'] for entry in record['images']])
    if 'pose_continuity' in record and record['pose_continuity'] != continuity:
        raise ValueError('pose continuity diagnostics mismatch')
    # Older diagnostic artifacts remain readable, but their original outcome
    # predates the continuity gate. The returned effective outcome fails closed.
    legacy = 'pose_continuity' not in record
    expected_outcome = ('pose_diagnostic_complete' if complete_model
                        else 'abstained_incomplete_or_degenerate') if legacy else (
                        'abstained_incomplete_or_degenerate' if not complete_model else
                        'pose_diagnostic_complete' if continuity['passes_adjacent_step_gate'] else
                        'abstained_discontinuous_pose')
    if record.get('outcome') != expected_outcome or record.get('claim') != 'sfm_pose_diagnostic_only_no_scene_claim':
        raise ValueError('SfM outcome/claim mismatch')
    record['effective_outcome'] = ('abstained_incomplete_or_degenerate' if not complete_model else
                                   'pose_diagnostic_complete' if continuity['passes_adjacent_step_gate'] else
                                   'abstained_discontinuous_pose')
    record['postcheck_pose_continuity'] = continuity
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    rp = sub.add_parser('run'); rp.add_argument('room_video', type=Path); rp.add_argument('output', type=Path)
    rp.add_argument('--stride', type=int, default=STRIDE)
    rp.add_argument('--overlap', type=int, default=DEFAULT_OVERLAP)
    rp.add_argument('--vo-prior', type=Path)
    cp = sub.add_parser('check'); cp.add_argument('output', type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.room_video, a.output, stride=a.stride, overlap=a.overlap,
                         vo_prior=a.vo_prior)
                     if a.command == 'run' else check(a.output), sort_keys=True))


if __name__ == '__main__':
    main()
