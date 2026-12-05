"""Run and validate a local DA3 RGB-only depth/camera observation stage."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

SCHEMA = 'pwm.da3-indoor-observation.v1'
MAX_FRAMES = 12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _read_inputs(folder: Path):
    from PIL import Image
    if folder.is_symlink():
        raise ValueError('RGB observation directory must not be a symlink')
    folder = folder.resolve()
    manifest_path = folder / 'manifest.json'
    if manifest_path.is_symlink():
        raise ValueError('RGB observation manifest must not be a symlink')
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get('schema') != 'pwm.rgb-observation.v1':
        raise ValueError('unsupported RGB observation manifest')
    camera = manifest.get('camera')
    if not isinstance(camera, dict) or camera.get('format') != 'RGB24':
        raise ValueError('expected RGB24 camera manifest')
    width, height, fov = camera.get('width'), camera.get('height'), camera.get('fov_degrees')
    if (type(width) is not int or type(height) is not int or width < 32 or height < 32 or
            type(fov) not in (int, float) or not 20 <= fov <= 140):
        raise ValueError('invalid camera dimensions or horizontal FOV')
    frames = manifest.get('frames')
    if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f'frame count must be between 1 and {MAX_FRAMES}')
    entries = []
    seen = set()
    for frame in frames:
        name = frame.get('file') if isinstance(frame, dict) else None
        if (not isinstance(name, str) or Path(name).name != name or name == 'manifest.json' or
                name in seen or not name.lower().endswith(('.ppm', '.png', '.jpg', '.jpeg'))):
            raise ValueError('invalid or duplicate RGB frame path')
        seen.add(name)
        path = folder / name
        if path.is_symlink():
            raise ValueError(f'RGB frame must not be a symlink: {name}')
        if not path.is_file() or frame.get('sha256') != sha256(path):
            raise ValueError(f'missing frame or RGB frame hash mismatch: {name}')
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f'RGB frame dimensions differ: {name}')
            image.convert('RGB')
        entries.append((name, path, sha256(path)))
    return manifest, entries, sha256(manifest_path)


def _live_provider(frames: list[Path], weights: Path, device: str):
    import torch
    # Match skeleton observation's torchvision compatibility behavior.
    try:
        import torchvision  # noqa: F401
    except RuntimeError as exc:
        if 'operator torchvision::nms does not exist' not in str(exc):
            raise
        import sys
        for name in list(sys.modules):
            if name == 'torchvision' or name.startswith('torchvision.'):
                del sys.modules[name]
        schema = torch.library.Library('torchvision', 'FRAGMENT')
        schema.define('nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor')
        import torchvision  # noqa: F401
    from depth_anything_3.api import DepthAnything3
    # A validated local model directory is passed directly; no model ID is used.
    model = DepthAnything3.from_pretrained(str(weights)).to(device).eval()
    if device == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    prediction = model.inference([str(p) for p in frames], infer_gs=False, process_res=504)
    if device == 'cuda':
        torch.cuda.synchronize()
    return prediction, time.perf_counter() - started


def _validate_prediction(prediction, frame_count: int):
    import numpy as np
    depth = np.asarray(prediction.depth)
    intrinsics = np.asarray(prediction.intrinsics)
    extrinsics = np.asarray(prediction.extrinsics)
    if depth.ndim != 3 or depth.shape[0] != frame_count or min(depth.shape[1:]) < 1:
        raise ValueError(f'DA3 depth shape must be [N,H,W] in manifest order, got {depth.shape}')
    if intrinsics.shape != (frame_count, 3, 3):
        raise ValueError(f'DA3 intrinsics shape must be [N,3,3], got {intrinsics.shape}')
    if extrinsics.shape not in ((frame_count, 3, 4), (frame_count, 4, 4)):
        raise ValueError(f'DA3 extrinsics must be [N,3,4] or [N,4,4], got {extrinsics.shape}')
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError('DA3 depth must be positive and finite')
    if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
        raise ValueError('DA3 camera matrices must be finite')
    if any(abs(float(np.linalg.det(matrix))) < 1e-10 for matrix in intrinsics):
        raise ValueError('DA3 intrinsics contain a singular camera matrix')
    for matrix in extrinsics:
        rotation = matrix[:3, :3]
        determinant = float(np.linalg.det(rotation))
        if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-3):
            raise ValueError('DA3 extrinsics rotation is not orthonormal')
        if not np.isclose(determinant, 1.0, rtol=0, atol=1e-3):
            raise ValueError('DA3 extrinsics rotation is not right-handed')
        if matrix.shape == (4, 4) and not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-5):
            raise ValueError('DA3 4x4 extrinsics must have a homogeneous rigid-transform row')
    metric_flag = getattr(prediction, 'is_metric', None)
    # DA3's Prediction declares this field as int and sets 1 for metric output.
    if not isinstance(metric_flag, (bool, np.bool_, int, np.integer)) or metric_flag != 1:
        raise ValueError('DA3 prediction is not explicitly metric; refusing to invent scale')
    optional = {}
    conf = getattr(prediction, 'conf', None)
    if conf is not None:
        conf = np.asarray(conf)
        if conf.shape != depth.shape:
            raise ValueError(f'DA3 confidence shape must match depth [N,H,W], got {conf.shape}')
        if not np.issubdtype(conf.dtype, np.floating) or not np.isfinite(conf).all():
            raise ValueError('DA3 confidence must have a finite floating-point dtype')
        optional['conf'] = conf
    processed_images = getattr(prediction, 'processed_images', None)
    if processed_images is not None:
        processed_images = np.asarray(processed_images)
        if processed_images.shape != (*depth.shape, 3):
            raise ValueError(f'DA3 processed_images shape must be [N,H,W,3] aligned with depth, got {processed_images.shape}')
        valid_dtype = (processed_images.dtype == np.uint8 or
                       np.issubdtype(processed_images.dtype, np.floating))
        if not valid_dtype or not np.isfinite(processed_images).all():
            raise ValueError('DA3 processed_images must have finite uint8 or floating-point RGB values')
        optional['processed_images'] = processed_images
    return depth.astype(np.float32), intrinsics.astype(np.float64), extrinsics.astype(np.float64), optional


def _optional_summary(value):
    import numpy as np
    if value is None:
        return {'present': False}
    return {'present': True, 'shape': list(value.shape), 'dtype': str(value.dtype),
            'finite': bool(np.isfinite(value).all())}


def run(input_dir: Path, output_dir: Path, weights: Path, device: str, provider=None):
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError('output directory must be empty')
    started = time.perf_counter()
    phase = 'input_validation'
    status = {'schema': SCHEMA, 'status': 'failed', 'phase': phase}
    _json(output_dir / 'run.json', status)
    try:
        manifest, frames, manifest_hash = _read_inputs(input_dir)
        if not weights.is_dir() or not (weights / 'model.safetensors').is_file():
            raise ValueError('DA3 local weights required; no model download is permitted')
        phase = 'model_inference'
        _json(output_dir / 'run.json', {**status, 'phase': phase})
        inference_started = time.perf_counter()
        prediction, provider_seconds = (provider or _live_provider)([p for _, p, _ in frames], weights, device)
        inference_seconds = time.perf_counter() - inference_started
        phase = 'prediction_validation'
        depth, intrinsics, extrinsics, optional = _validate_prediction(prediction, len(frames))
        import numpy as np
        npz = output_dir / 'prediction.npz'
        arrays = {'depth': depth, 'intrinsics': intrinsics, 'extrinsics': extrinsics, **optional}
        np.savez_compressed(npz, **arrays)
        (output_dir / 'inputs').mkdir()
        shutil.copy2(input_dir / 'manifest.json', output_dir / 'inputs/manifest.json')
        for name, path, _ in frames:
            shutil.copy2(path, output_dir / 'inputs' / name)
        summary = {'depth': {'shape': list(depth.shape), 'finite': bool(np.isfinite(depth).all()),
                             'positive': bool(np.all(depth > 0)), 'units': 'meters'},
                   'intrinsics': {'shape': list(intrinsics.shape), 'finite': bool(np.isfinite(intrinsics).all()),
                                  'nonsingular': True},
                   'extrinsics': {'shape': list(extrinsics.shape), 'finite': bool(np.isfinite(extrinsics).all()),
                                  'rotation_orthonormal': True, 'rotation_right_handed': True,
                                  'homogeneous_row_valid': bool(extrinsics.shape[-2:] != (4, 4) or
                                                               np.allclose(extrinsics[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-5))},
                   'conf': _optional_summary(optional.get('conf')),
                   'processed_images': _optional_summary(optional.get('processed_images'))}
        status = {'schema': SCHEMA, 'status': 'complete', 'metric': True,
                  'input': {'manifest_sha256': manifest_hash,
                            'source_dir': str(input_dir.resolve()),
                            'frames': [{'file': n, 'sha256': h} for n, _, h in frames],
                            'camera': manifest['camera']},
                  'model': {'name': 'depth-anything/DA3NESTED-GIANT-LARGE-1.1',
                            'weights_path': str(weights.resolve()),
                            'weight_sha256': sha256(weights / 'model.safetensors'),
                            'device': device},
                  'parameters': {'process_res': 504, 'infer_gs': False, 'frame_order': 'manifest',
                                 'max_frames': MAX_FRAMES},
                  'runtime': {'python': __import__('platform').python_version(),
                              'torch': importlib.metadata.version('torch')},
                  'timing_s': {'inference': inference_seconds, 'provider_reported': provider_seconds,
                               'total': time.perf_counter() - started},
                  'outputs': {'prediction.npz': {'sha256': sha256(npz), 'arrays': summary}}}
        _json(output_dir / 'run.json', status)
        check(output_dir)
        return status
    except Exception as exc:
        status.update({'status': 'failed', 'phase': phase,
                       'failure': {'type': type(exc).__name__, 'reason': str(exc)}})
        _json(output_dir / 'run.json', status)
        raise


def check(output_dir: Path):
    import numpy as np
    root = output_dir.resolve()
    record = json.loads((root / 'run.json').read_text())
    if record.get('schema') != SCHEMA or record.get('status') != 'complete':
        raise ValueError('run is not a completed DA3 observation')
    manifest_path = root / 'inputs/manifest.json'
    if sha256(manifest_path) != record['input']['manifest_sha256']:
        raise ValueError('input manifest hash mismatch')
    manifest, frames, _ = _read_inputs(root / 'inputs')
    if [{'file': n, 'sha256': h} for n, _, h in frames] != record['input']['frames']:
        raise ValueError('input RGB hashes or frame order mismatch')
    if manifest['camera'] != record['input']['camera']:
        raise ValueError('input camera differs from recorded camera')
    source_dir = Path(record['input']['source_dir'])
    source_manifest, source_frames, source_manifest_hash = _read_inputs(source_dir)
    if source_manifest_hash != record['input']['manifest_sha256']:
        raise ValueError('original RGB observation manifest hash mismatch')
    if source_manifest != manifest:
        raise ValueError('original RGB observation manifest differs from saved input')
    if [(n, h) for n, _, h in source_frames] != [(n, h) for n, _, h in frames]:
        raise ValueError('original RGB frame hashes or frame order differ from saved input')
    weights_hash = record['model']['weight_sha256']
    if not isinstance(weights_hash, str) or len(weights_hash) != 64:
        raise ValueError('invalid recorded model weight hash')
    weight_file = Path(record['model']['weights_path']) / 'model.safetensors'
    if not weight_file.is_file() or sha256(weight_file) != weights_hash:
        raise ValueError('model weight file is missing or its hash differs')
    if (record.get('parameters') != {'process_res': 504, 'infer_gs': False,
                                    'frame_order': 'manifest', 'max_frames': MAX_FRAMES} or
            record.get('model', {}).get('device') not in ('cpu', 'cuda') or
            not isinstance(record.get('runtime'), dict) or not isinstance(record.get('timing_s'), dict)):
        raise ValueError('invalid runtime, parameters, or device metadata')
    npz = root / 'prediction.npz'
    if sha256(npz) != record['outputs']['prediction.npz']['sha256']:
        raise ValueError('prediction NPZ hash mismatch')
    with np.load(npz, allow_pickle=False) as data:
        if not {'depth', 'intrinsics', 'extrinsics'} <= set(data.files):
            raise ValueError('unexpected prediction arrays')
        class Pred: pass
        pred = Pred()
        pred.depth, pred.intrinsics, pred.extrinsics = data['depth'], data['intrinsics'], data['extrinsics']
        pred.conf = data['conf'] if 'conf' in data.files else None
        pred.processed_images = data['processed_images'] if 'processed_images' in data.files else None
        pred.is_metric = record.get('metric')
        depth, intrinsics, extrinsics, optional = _validate_prediction(pred, len(frames))
        expected = {'depth': {'shape': list(depth.shape), 'finite': True, 'positive': True, 'units': 'meters'},
                    'intrinsics': {'shape': list(intrinsics.shape), 'finite': True, 'nonsingular': True},
                    'extrinsics': {'shape': list(extrinsics.shape), 'finite': True,
                                   'rotation_orthonormal': True, 'rotation_right_handed': True,
                                   'homogeneous_row_valid': bool(extrinsics.shape[-2:] != (4, 4) or
                                                                np.allclose(extrinsics[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-5))},
                    'conf': _optional_summary(optional.get('conf')),
                    'processed_images': _optional_summary(optional.get('processed_images'))}
        expected_names = {'depth', 'intrinsics', 'extrinsics'} | set(optional)
        if set(data.files) != expected_names:
            raise ValueError('unexpected prediction arrays')
        if expected != record['outputs']['prediction.npz']['arrays']:
            raise ValueError('prediction shape or validity summary mismatch')
    if not record.get('metric'):
        raise ValueError('prediction is not declared metric')
    expected_files = {'run.json', 'prediction.npz', 'inputs/manifest.json'} | {
        f'inputs/{name}' for name, _, _ in frames}
    actual_files = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual_files != expected_files:
        raise ValueError('unexpected or missing files in observation output')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('input_rgb_observation_dir', type=Path)
    run_parser.add_argument('output_dir', type=Path)
    run_parser.add_argument('--weights', required=True, type=Path)
    run_parser.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    check_parser = sub.add_parser('check')
    check_parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    try:
        result = (run(args.input_rgb_observation_dir, args.output_dir, args.weights, args.device)
                  if args.command == 'run' else check(args.output_dir))
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, KeyError, json.JSONDecodeError, ImportError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
