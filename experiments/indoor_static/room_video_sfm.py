"""CPU-only COLMAP pose diagnostic for the verified Issue #41 room video.

This produces an SfM reconstruction diagnostic, not a room or scene claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.first_person.video import read_source

SCHEMA = 'pwm.room-video-sfm.v1'
STRIDE = 5
MAX_STRIDE = 302
CAMERA = {'model': 'PINHOLE', 'width': 320, 'height': 240,
          'params': [160.0, 160.0, 160.0, 120.0], 'fov_degrees': 90}
PYCOLMAP_VERSION = '4.2.1'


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


def _run_colmap(images_dir: Path, database: Path, sparse_dir: Path):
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
    pairing = pycolmap.SequentialPairingOptions(overlap=10)
    matching = pycolmap.FeatureMatchingOptions(use_gpu=False, num_threads=1)
    pycolmap.match_sequential(database_path=str(database), pairing_options=pairing,
        matching_options=matching, device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions(ba_use_gpu=False, num_threads=1,
        ba_refine_focal_length=False, ba_refine_principal_point=False,
        ba_refine_extra_params=False)
    models = pycolmap.incremental_mapping(database_path=str(database), image_path=str(images_dir),
        output_path=str(sparse_dir), options=options)
    return pycolmap, models


def run(observations: Path, output: Path, stride: int = STRIDE):
    observations, output = Path(observations).resolve(), Path(output).resolve()
    select_indices(2, stride)
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    record = {'schema': SCHEMA, 'status': 'running', 'stage': 'source_validation'}
    (output / 'manifest.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    started = time.perf_counter()
    stage = 'source_validation'
    try:
        source, source_manifest, video, images, frames = read_source(observations)
        _validate_source_identity(source, source_manifest, len(frames))
        selected = select_indices(len(frames), stride)
        image_records = _write_images(output / 'images', source_manifest, selected, images, frames)
        _verify_images(output / 'images', image_records, selected, images, frames, source_manifest['camera'])
        stage = 'sfm'
        database = output / 'database.db'
        sparse = output / 'sparse'
        pycolmap, models = _run_colmap(output / 'images', database, sparse)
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
        success = complete_model
        record = {'schema': SCHEMA, 'status': 'complete', 'stage': 'diagnostic',
            'outcome': 'pose_diagnostic_complete' if success else 'abstained_incomplete_or_degenerate',
            'claim': 'sfm_pose_diagnostic_only_no_scene_claim',
            'runtime': {'pycolmap_version': pycolmap.__version__, 'device': 'cpu', 'threads': 1},
            'source': {'directory': str(source), 'manifest_sha256': sha256(source / 'manifest.json'),
                'video_file': video.name, 'video_sha256': sha256(video), 'frame_count': len(frames),
                'camera': source_manifest['camera'], 'frames': frames},
            'selection': {'policy': 'chronological_stride_plus_final', 'stride': stride,
                'indices': selected, 'count': len(selected)},
            'images': image_records,
            'intrinsics': {'model': 'PINHOLE', 'width': 320, 'height': 240,
                'params': [160.0, 160.0, 160.0, 120.0], 'source': 'manifest_nominal_fov_90'},
            'models': summaries, 'disconnected_model_registered_counts': disconnected,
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
    if record.get('schema') != SCHEMA or record.get('status') != 'complete':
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
    if record.get('intrinsics') != {'model': 'PINHOLE', 'width': 320, 'height': 240,
            'params': [160.0, 160.0, 160.0, 120.0], 'source': 'manifest_nominal_fov_90'}:
        raise ValueError('camera intrinsics mismatch')
    # Model files are part of the hashed inventory. Re-open them with the
    # runtime and recompute poses, registration, camera parameters and errors.
    import pycolmap
    if getattr(pycolmap, '__version__', None) != record.get('runtime', {}).get('pycolmap_version'):
        raise ValueError('pycolmap runtime version mismatch')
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
    expected_outcome = ('pose_diagnostic_complete' if complete_model
                        else 'abstained_incomplete_or_degenerate')
    if record.get('outcome') != expected_outcome or record.get('claim') != 'sfm_pose_diagnostic_only_no_scene_claim':
        raise ValueError('SfM outcome/claim mismatch')
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    rp = sub.add_parser('run'); rp.add_argument('room_video', type=Path); rp.add_argument('output', type=Path)
    rp.add_argument('--stride', type=int, default=STRIDE)
    cp = sub.add_parser('check'); cp.add_argument('output', type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.room_video, a.output, stride=a.stride) if a.command == 'run' else check(a.output), sort_keys=True))


if __name__ == '__main__':
    main()
