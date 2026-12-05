import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import da3_observation as stage


class Prediction:
    def __init__(self, count, width, height, metric=True):
        self.depth = np.ones((count, height, width), dtype=np.float32) * 2
        self.intrinsics = np.repeat(np.eye(3)[None], count, axis=0)
        self.extrinsics = np.repeat(np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)[None], count, axis=0)
        self.is_metric = metric


class FakeProvider:
    def __init__(self, metric=True):
        self.metric = metric
        self.names = None

    def __call__(self, frames, weights, device):
        self.names = [p.name for p in frames]
        return Prediction(len(frames), 32, 32, self.metric), .01


class Da3ObservationContractTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'rgb'
        self.source.mkdir()
        self.weights = self.root / 'weights'
        self.weights.mkdir()
        (self.weights / 'model.safetensors').write_bytes(b'fake local weights')

    def tearDown(self):
        self.tmp.cleanup()

    def make_input(self, count):
        frames = []
        for i in range(count):
            name = f'{i}.png'
            path = self.source / name
            Image.new('RGB', (32, 32), (i, 0, 0)).save(path)
            frames.append({'file': name, 'sha256': stage.sha256(path)})
        manifest = {'schema': 'pwm.rgb-observation.v1', 'camera': {
            'format': 'RGB24', 'width': 32, 'height': 32, 'fov_degrees': 90, 'pose': 'unknown'},
            'frames': frames}
        (self.source / 'manifest.json').write_text(json.dumps(manifest))

    def test_single_frame_run_and_offline_check(self):
        self.make_input(1)
        provider = FakeProvider()
        output = self.root / 'out'
        stage.run(self.source, output, self.weights, 'cpu', provider)
        self.assertEqual(provider.names, ['0.png'])
        self.assertEqual(stage.check(output)['input']['frames'][0]['file'], '0.png')

    def test_multiframe_uses_manifest_order(self):
        self.make_input(3)
        provider = FakeProvider()
        output = self.root / 'out'
        stage.run(self.source, output, self.weights, 'cpu', provider)
        self.assertEqual(provider.names, ['0.png', '1.png', '2.png'])
        with np.load(output / 'prediction.npz') as data:
            self.assertEqual(data['depth'].shape, (3, 32, 32))

    def test_input_and_npz_hash_tampering_are_rejected(self):
        self.make_input(1)
        output = self.root / 'out'
        stage.run(self.source, output, self.weights, 'cpu', FakeProvider())
        (output / 'inputs/0.png').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            stage.check(output)
        # Restore an independent valid run to exercise output digest checking.
        output2 = self.root / 'out2'
        stage.run(self.source, output2, self.weights, 'cpu', FakeProvider())
        with (output2 / 'prediction.npz').open('ab') as stream:
            stream.write(b'x')
        with self.assertRaisesRegex(ValueError, 'NPZ hash mismatch'):
            stage.check(output2)

    def test_nonmetric_prediction_fails_explicitly(self):
        self.make_input(1)
        output = self.root / 'out'
        with self.assertRaisesRegex(ValueError, 'not explicitly metric'):
            stage.run(self.source, output, self.weights, 'cpu', FakeProvider(metric=False))
        record = json.loads((output / 'run.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['phase'], 'prediction_validation')
        self.assertIn('scale', record['failure']['reason'])

    def test_missing_local_weights_fail_without_model_download(self):
        self.make_input(1)
        empty_weights = self.root / 'empty_weights'
        empty_weights.mkdir()
        output = self.root / 'out'
        with self.assertRaisesRegex(ValueError, 'local weights required'):
            stage.run(self.source, output, empty_weights, 'cpu', FakeProvider())
        record = json.loads((output / 'run.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['phase'], 'input_validation')

    def test_nonempty_output_is_rejected_without_overwrite(self):
        self.make_input(1)
        output = self.root / 'out'
        output.mkdir()
        sentinel = output / 'keep'
        sentinel.write_text('existing')
        with self.assertRaisesRegex(ValueError, 'must be empty'):
            stage.run(self.source, output, self.weights, 'cpu', FakeProvider())
        self.assertEqual(sentinel.read_text(), 'existing')


if __name__ == '__main__':
    unittest.main()
