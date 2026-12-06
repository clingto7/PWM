import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.indoor_static import da3_extended_batch as trial


class ExtendedBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.source = cls.root / 'room_video'
        cls.source.mkdir()
        frames = []
        for i in range(302):
            name = f'{i:03}.ppm'
            data = b'P6\n320 240\n255\n' + bytes([i % 256, i // 256, 0]) * (320 * 240)
            (cls.source / name).write_bytes(data)
            frames.append(dict(file=name, tic=i, time_seconds=i / 35,
                               sha256=hashlib.sha256(data).hexdigest()))
        subprocess.run(['ffmpeg', '-v', 'error', '-framerate', '35', '-i',
                        str(cls.source / '%03d.ppm'), '-c:v', 'ffv1', '-pix_fmt', 'bgr0',
                        str(cls.source / 'rgb.mkv')], check=True)
        trial._write(cls.source / 'manifest.json', {
            'schema': 'pwm.rgb-observation.v1', 'route': 'survey', 'frames': frames,
            'camera': dict(width=320, height=240, fov_degrees=90),
            'video': dict(file='rgb.mkv', fps=35, codec='ffv1')})
        cls.weights = cls.root / 'weights'
        cls.weights.mkdir()
        for name in ('config.json', 'model.safetensors'):
            (cls.weights / name).write_bytes(b'fixture')

    def test_batch_and_tampering(self):
        from PIL import Image

        def provider(paths, weights, device):
            self.assertEqual((weights, device), (self.weights.resolve(), 'cuda'))
            self.assertEqual(len(paths), 24)
            for path, index in zip(paths, range(0, 120, 5)):
                with Image.open(path) as image:
                    self.assertEqual(image.getpixel((0, 0)), (index, 0, 0))
            return SimpleNamespace(is_metric=True, depth=np.ones((24, 2, 3)),
                                   intrinsics=np.tile(np.eye(3), (24, 1, 1)),
                                   extrinsics=np.tile(np.eye(4), (24, 1, 1))), 0.1

        output = self.root / 'success'
        record = trial.run(self.source, output, self.weights, provider)
        self.assertEqual(record['status'], 'complete')
        self.assertGreaterEqual(record['timing_s']['total_before_check'],
                                record['timing_s']['model_call_and_validation'])
        for path in (self.source / '301.ppm', output / 'images/00000.png',
                     self.weights / 'config.json', output / 'prediction.npz'):
            with self.subTest(path=path):
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b'x')
                    with self.assertRaises(ValueError):
                        trial.check(output)
                finally:
                    path.write_bytes(original)
        original_timing = record['timing_s']['total_before_check']
        record['timing_s']['total_before_check'] = -1
        trial._write(output / 'run.json', record)
        with self.assertRaisesRegex(ValueError, 'timing'):
            trial.check(output)
        record['timing_s']['total_before_check'] = original_timing
        trial._write(output / 'run.json', record)
        path = output / 'prediction.npz'
        with np.load(path) as data:
            arrays = dict(data)
        arrays['depth'][0, 0, 0] = np.nan
        np.savez(path, **arrays)
        record['artifact_sha256'] = trial.sha256(path)
        trial._write(output / 'run.json', record)
        with self.assertRaisesRegex(ValueError, 'finite'):
            trial.check(output)

    def test_provider_failure(self):
        def provider(*args):
            raise RuntimeError('simulated CUDA OOM')

        output = self.root / 'failure'
        record = trial.run(self.source, output, self.weights, provider)
        self.assertEqual(record['status'], 'failed')
        path = output / 'failure.json'
        failure = json.loads(path.read_text())
        self.assertEqual(failure, dict(stage='model_inference', type='RuntimeError',
                                       message='simulated CUDA OOM'))
        self.assertFalse((output / 'prediction.npz').exists())
        trial._write(path, {**failure, 'stage': 'unknown'})
        record['artifact_sha256'] = trial.sha256(path)
        trial._write(output / 'run.json', record)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            trial.check(output)
