"""Framewise SAM2 point proposals for sparse RGB multiview observations.

Proposals are deliberately independent per frame. This stage does not assign
cross-frame identity or infer movable-object truth.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from . import object_physics
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import object_physics

SCHEMA = 'pwm.sam2-framewise-proposals.v1'
CHECK_SCHEMA = 'pwm.sam2-framewise-proposals-check.v1'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def weights_sha256(weights: Path) -> str:
    weights = Path(weights)
    if not weights.is_dir() or weights.is_symlink():
        raise ValueError('SAM2 weights must be a regular local directory')
    files = sorted(p for p in weights.rglob('*') if p.is_file())
    if not files or any(p.is_symlink() for p in weights.rglob('*')):
        raise ValueError('SAM2 weights directory is empty or contains symlinks')
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(weights).as_posix().encode())
        digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()


def read_source(source: Path):
    source = Path(source).absolute()
    if source.is_symlink() or not source.is_dir():
        raise ValueError('RGB observation must be a regular directory')
    if any(p.is_symlink() for p in source.iterdir()):
        raise ValueError('RGB observation cannot contain symlinks')
    manifest_path = source / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get('schema') != 'pwm.rgb-observation.v1':
        raise ValueError('unsupported RGB observation manifest')
    if manifest.get('mode') != 'sparse-multiview':
        raise ValueError('expected sparse-multiview RGB observation')
    camera = manifest.get('camera')
    if not isinstance(camera, dict) or camera.get('format') != 'RGB24':
        raise ValueError('expected RGB24 camera manifest')
    width, height = camera.get('width'), camera.get('height')
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError('invalid camera dimensions')
    frames = manifest.get('frames')
    if not isinstance(frames, list) or not 2 <= len(frames) <= 12:
        raise ValueError('sparse-multiview proposal input requires 2 to 12 ordered frames')
    names, entries = set(), []
    from PIL import Image
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError('invalid frame entry')
        name = frame.get('file')
        if not isinstance(name, str) or Path(name).name != name or name == 'manifest.json' or name in names:
            raise ValueError('frame names must be unique basenames')
        names.add(name)
        path = source / name
        if path.is_symlink() or not path.is_file() or frame.get('sha256') != sha(path):
            raise ValueError(f'missing frame or frame hash mismatch: {name}')
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f'frame dimensions differ from camera manifest: {name}')
            if image.mode not in ('RGB', 'P'):
                raise ValueError(f'frame is not an RGB-compatible image: {name}')
        entries.append({'file': name, 'sha256': sha(path), 'path': path})
    expected = names | {'manifest.json'}
    if {p.name for p in source.iterdir()} != expected:
        raise ValueError('RGB observation contains missing or unexpected files')
    return manifest, entries, sha(manifest_path)


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return 'unavailable'


def run(source: Path, weights: Path, output: Path, device='cuda', provider=None):
    source, output = Path(source).absolute(), Path(output).absolute()
    weights = Path(weights).resolve()
    if output.exists():
        raise ValueError('output directory already exists')
    manifest, frames, source_manifest_sha = read_source(source)
    model_hash = weights_sha256(weights)
    started_all = time.perf_counter()
    output.mkdir(parents=True)
    records = []
    filenames = [f'frame-{index:02d}.npz' for index in range(len(frames))]
    if provider is None:
        # Existing #36 inference logic with one SAM2 model load shared across frames.
        timings = object_physics.sam2_proposals_batch(
            [frame['path'] for frame in frames], weights,
            [output / name for name in filenames], device=device)
    else:
        timings = []
        for frame, filename in zip(frames, filenames):
            target = output / filename
            started = time.perf_counter()
            returned = provider(frame['path'], weights, target, device)
            if returned is None or Path(returned).absolute() != target.absolute():
                raise ValueError('proposal provider returned an unexpected output path')
            timings.append((target, time.perf_counter() - started))
    for index, (frame, filename, (target, inference_seconds)) in enumerate(zip(frames, filenames, timings)):
        if Path(target).absolute() != (output / filename).absolute():
            raise ValueError('proposal provider returned an unexpected output path')
        with np.load(target, allow_pickle=False) as arrays:
            masks = np.asarray(arrays['masks'])
            scores = np.asarray(arrays['scores'])
            points = np.asarray(arrays['points_xy'])
        _validate_arrays(masks, scores, points, int(manifest['camera']['height']),
                         int(manifest['camera']['width']))
        records.append({'index': index, 'source_file': frame['file'],
                        'source_sha256': frame['sha256'], 'file': filename,
                        'sha256': sha(target), 'proposal_count': int(masks.shape[0]),
                        'mask_shape': list(masks.shape),
                        'inference_seconds': inference_seconds})
    metadata = {'schema': SCHEMA, 'source_manifest_sha256': source_manifest_sha,
                'source_frame_order': [{'file': e['file'], 'sha256': e['sha256']} for e in frames],
                'camera': manifest['camera'],
                'sam2': {'model': 'facebook/sam2.1-hiera-large',
                         'weights_path': str(weights), 'weights_sha256': model_hash, 'device': device,
                         'transformers_version': _version('transformers'),
                         'torch_version': _version('torch'),
                         'point_grid': {'columns': 16, 'rows': 9,
                                        'normalized_range': [0.04, 0.96]},
                         'proposal_rule': 'best_iou_multimask_per_uniform_point'},
                'inference_seconds_total': time.perf_counter() - started_all,
                'frames': records}
    (output / 'manifest.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
    return check(output, source)


def _validate_arrays(masks, scores, points, height, width):
    if masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[1:] != (height, width):
        raise ValueError('proposal masks must be boolean [P,H,W] in source pixels')
    count = masks.shape[0]
    if count < 1 or scores.shape != (count,) or scores.dtype.kind not in 'fiu':
        raise ValueError('proposal scores must be numeric [P] with at least one proposal')
    if points.shape != (count, 2) or points.dtype.kind not in 'fiu':
        raise ValueError('prompt points must be numeric [P,2]')
    if not np.isfinite(scores).all() or not np.isfinite(points).all():
        raise ValueError('proposal scores and points must be finite')
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError('proposal scores must be within [0,1]')
    if (points[:, 0] < 0).any() or (points[:, 0] >= width).any() or (points[:, 1] < 0).any() or (points[:, 1] >= height).any():
        raise ValueError('prompt points must lie within source frame')
    if not masks.reshape(count, -1).any(axis=1).all():
        raise ValueError('empty proposal mask')


def check(output: Path, source: Path):
    output = Path(output).absolute()
    if output.is_symlink() or not output.is_dir() or any(p.is_symlink() for p in output.iterdir()):
        raise ValueError('proposal output must be a regular directory without symlinks')
    manifest_path = output / 'manifest.json'
    doc = json.loads(manifest_path.read_text())
    if doc.get('schema') != SCHEMA:
        raise ValueError('unsupported proposal manifest')
    order = doc.get('source_frame_order')
    frames = doc.get('frames')
    camera = doc.get('camera')
    if not isinstance(order, list) or not 2 <= len(order) <= 12 or not isinstance(frames, list) or len(frames) != len(order):
        raise ValueError('proposal manifest frame cardinality is invalid')
    if not isinstance(camera, dict) or type(camera.get('width')) is not int or type(camera.get('height')) is not int:
        raise ValueError('proposal manifest camera is invalid')
    if (type(doc.get('inference_seconds_total')) not in (int, float)
            or not np.isfinite(doc['inference_seconds_total']) or doc['inference_seconds_total'] < 0):
        raise ValueError('invalid total inference timing')
    model = doc.get('sam2')
    expected_grid = {'columns': 16, 'rows': 9, 'normalized_range': [0.04, 0.96]}
    if (not isinstance(model, dict) or model.get('model') != 'facebook/sam2.1-hiera-large'
            or model.get('point_grid') != expected_grid
            or model.get('proposal_rule') != 'best_iou_multimask_per_uniform_point'
            or model.get('device') not in ('cpu', 'cuda')):
        raise ValueError('unsupported SAM2 model or proposal configuration')
    weights_path = Path(model.get('weights_path', ''))
    if not weights_path.is_absolute() or weights_sha256(weights_path) != model.get('weights_sha256'):
        raise ValueError('SAM2 weights path or hash mismatch')
    source_manifest, source_entries, manifest_hash = read_source(source)
    if manifest_hash != doc.get('source_manifest_sha256'):
        raise ValueError('source RGB manifest hash mismatch')
    current_order = [{'file': e['file'], 'sha256': e['sha256']} for e in source_entries]
    if current_order != order or source_manifest.get('camera') != camera:
        raise ValueError('source RGB frame order or camera differs from proposal run')
    expected_files = {'manifest.json'}
    for index, (source, row) in enumerate(zip(order, frames)):
        if row.get('index') != index or row.get('source_file') != source.get('file') or row.get('source_sha256') != source.get('sha256'):
            raise ValueError('proposal frame order or source linkage mismatch')
        filename = row.get('file')
        if filename != f'frame-{index:02d}.npz':
            raise ValueError('unexpected proposal filename or order')
        expected_files.add(filename)
        path = output / filename
        if not path.is_file() or sha(path) != row.get('sha256'):
            raise ValueError(f'proposal artifact missing or hash mismatch: {filename}')
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) != {'masks', 'scores', 'points_xy'}:
                raise ValueError(f'unexpected proposal arrays: {filename}')
            masks, scores, points = (np.asarray(arrays[k]) for k in ('masks', 'scores', 'points_xy'))
        _validate_arrays(masks, scores, points, camera['height'], camera['width'])
        if list(masks.shape) != row.get('mask_shape') or masks.shape[0] != row.get('proposal_count'):
            raise ValueError('proposal manifest shape/count mismatch')
        timing = row.get('inference_seconds')
        if type(timing) not in (int, float) or not np.isfinite(timing) or timing < 0:
            raise ValueError('invalid per-frame inference timing')
    if {p.name for p in output.iterdir()} != expected_files:
        raise ValueError('proposal output contains missing or unexpected files')
    if not isinstance(doc.get('source_manifest_sha256'), str) or len(doc['source_manifest_sha256']) != 64:
        raise ValueError('source manifest hash is invalid')
    return {'schema': CHECK_SCHEMA, 'passed': True, 'frame_count': len(frames),
            'proposal_counts': [r['proposal_count'] for r in frames],
            'manifest_sha256': sha(manifest_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('source', type=Path)
    run_parser.add_argument('weights', type=Path)
    run_parser.add_argument('output', type=Path)
    run_parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    check_parser = sub.add_parser('check')
    check_parser.add_argument('output', type=Path)
    check_parser.add_argument('source', type=Path)
    args = parser.parse_args(argv)
    result = run(args.source, args.weights, args.output, args.device) if args.command == 'run' else check(args.output, args.source)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
