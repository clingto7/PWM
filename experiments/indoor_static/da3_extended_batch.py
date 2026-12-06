"""Issue #41 single CUDA batch diagnostic on survey indices 0, 5, ..., 115."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.first_person.video import read_source
from experiments.indoor_static.da3_observation import _live_provider, _validate_prediction, sha256
from experiments.indoor_static.room_video_sfm import _validate_source_identity, _verify_images, _write_images

INDICES = list(range(0, 120, 5))
SCHEMA = 'pwm.da3-extended-batch.v1'


def _source(path):
    source, manifest, video, images, frames = read_source(path)
    _validate_source_identity(source, manifest, len(frames))
    identity = {'path': str(source), 'manifest_sha256': sha256(source / 'manifest.json'),
                'video_sha256': sha256(video)}
    return identity, manifest, images, frames


def _model(weights):
    return {'name': 'depth-anything/DA3NESTED-GIANT-LARGE-1.1', 'path': str(weights.resolve()),
            'files': {name: sha256(weights / name) for name in ('config.json', 'model.safetensors')},
            'device': 'cuda', 'infer_gs': False, 'process_res': 504}


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def _infer(paths, weights, cache, provider):
    cache.mkdir()
    variables = {name: str(cache / name.lower()) for name in (
        'XDG_CACHE_HOME', 'HF_HOME', 'HF_HUB_CACHE', 'TRANSFORMERS_CACHE', 'TORCH_HOME',
        'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH', 'MPLCONFIGDIR',
        'NUMBA_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'TORCHINDUCTOR_FX_GRAPH_CACHE_DIR',
        'HF_MODULES_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_ASSETS_CACHE', 'HOME')}
    variables.update(HF_HUB_OFFLINE='1', TMPDIR=str(cache), XFORMERS_CACHE_DIR=str(cache))
    with patch.dict(os.environ, variables), patch.object(tempfile, 'tempdir', str(cache)), \
            patch.object(sys, 'dont_write_bytecode', True):
        return provider(paths, weights, 'cuda')[0]


def run(source, output, weights, provider=None):
    started = time.perf_counter()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('output directory must be empty')
    identity, manifest, images, frames = _source(source)
    selected = _write_images(output / 'images', manifest, INDICES, images, frames)
    del images
    record = {'schema': SCHEMA, 'source': identity, 'frames': selected, 'model': _model(weights),
              'provider': 'live' if provider is None else 'injected'}
    stage = 'model_inference'
    inference_started = time.perf_counter()
    try:
        prediction = _infer([output / 'images' / f['file'] for f in selected], weights.resolve(),
                            output / 'cache', provider or _live_provider)
        stage = 'prediction_validation'
        depth, intrinsics, extrinsics, optional = _validate_prediction(prediction, len(INDICES))
    except Exception as exc:
        artifact = output / 'failure.json'
        _write(artifact, {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)})
        record.update(status='failed', artifact_sha256=sha256(artifact))
    else:
        artifact = output / 'prediction.npz'
        np.savez_compressed(artifact, depth=depth, intrinsics=intrinsics, extrinsics=extrinsics,
                            is_metric=True, **optional)
        record.update(status='complete', artifact_sha256=sha256(artifact))
    record['timing_s'] = {'model_call_and_validation': time.perf_counter() - inference_started,
                          'total_before_check': time.perf_counter() - started}
    _write(output / 'run.json', record)
    return check(output)


def check(output):
    record = json.loads((output / 'run.json').read_text())
    if record.get('schema') != SCHEMA or record.get('provider') not in ('live', 'injected'):
        raise ValueError('unknown extended batch schema or provider')
    identity, manifest, images, frames = _source(Path(record['source']['path']))
    if identity != record['source'] or _model(Path(record['model']['path'])) != record['model']:
        raise ValueError('source or model identity mismatch')
    timing = record.get('timing_s', {})
    if (set(timing) != {'model_call_and_validation', 'total_before_check'} or
            any(not isinstance(timing[key], (int, float)) or
                not np.isfinite(timing[key]) or timing[key] < 0 for key in timing) or
            timing['total_before_check'] < timing['model_call_and_validation']):
        raise ValueError('invalid trial timing')
    _verify_images(output / 'images', record['frames'], INDICES, images, frames, manifest['camera'])
    failed = record['status'] == 'failed'
    artifact = output / ('failure.json' if failed else 'prediction.npz')
    if (record['status'] not in ('failed', 'complete') or
            {p.name for p in output.iterdir()} != {'images', 'cache', 'run.json', artifact.name} or
            sha256(artifact) != record['artifact_sha256']):
        raise ValueError('trial status, output inventory or artifact hash mismatch')
    if failed:
        failure = json.loads(artifact.read_text())
        if (failure.get('stage') not in ('model_inference', 'prediction_validation') or
                not isinstance(failure.get('type'), str) or not failure['type'].isidentifier() or
                not isinstance(failure.get('message'), str)):
            raise ValueError('invalid failure provenance')
    else:
        with np.load(artifact, allow_pickle=False) as data:
            required = {'depth', 'intrinsics', 'extrinsics', 'is_metric'}
            if not required <= set(data.files) <= required | {'conf', 'processed_images'}:
                raise ValueError('unexpected prediction arrays')
            prediction = SimpleNamespace(**data)
            prediction.is_metric = prediction.is_metric.item()
            _validate_prediction(prediction, len(INDICES))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    trial = commands.add_parser('run')
    trial.add_argument('source', type=Path)
    trial.add_argument('output', type=Path)
    trial.add_argument('--weights', type=Path, required=True)
    commands.add_parser('check').add_argument('output', type=Path)
    args = parser.parse_args()
    record = (run(args.source, args.output, args.weights) if args.command == 'run'
              else check(args.output))
    print(json.dumps(record, sort_keys=True))
    return int(args.command == 'run' and record['status'] == 'failed')


if __name__ == '__main__':
    sys.exit(main())
