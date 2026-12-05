import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import da3_observation as stage


class Prediction:
    def __init__(self, count, width, height, metric=True, extrinsics=None,
                 conf=None, processed_images=None):
        self.depth = np.ones((count, height, width), dtype=np.float32) * 2
        self.intrinsics = np.repeat(np.eye(3)[None], count, axis=0)
        self.extrinsics = np.repeat(np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)[None], count, axis=0)
        if extrinsics is not None:
            self.extrinsics = extrinsics
        self.conf = conf
        self.processed_images = processed_images
        self.is_metric = metric


class FakeProvider:
    def __init__(self, metric=True, extrinsics=None, conf=None, processed_images=None):
        self.metric = metric
        self.extrinsics = extrinsics
        self.conf = conf
        self.processed_images = processed_images
        self.names = None

    def __call__(self, frames, weights, device):
        self.names = [p.name for p in frames]
        return Prediction(len(frames), 32, 32, self.metric, self.extrinsics,
                          self.conf, self.processed_images), .01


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
        arrays = stage.check(output)['outputs']['prediction.npz']['arrays']
        self.assertEqual(arrays['conf'], {'present': False})
        self.assertEqual(arrays['processed_images'], {'present': False})

    def test_confidence_and_aligned_processed_rgb_are_preserved(self):
        self.make_input(2)
        conf = np.full((2, 32, 32), .75, dtype=np.float32)
        processed = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        processed[1, :, :, 0] = 127
        output = self.root / 'out'
        stage.run(self.source, output, self.weights, 'cpu',
                  FakeProvider(conf=conf, processed_images=processed))
        with np.load(output / 'prediction.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['conf'], conf)
            np.testing.assert_array_equal(data['processed_images'], processed)
        summaries = stage.check(output)['outputs']['prediction.npz']['arrays']
        self.assertEqual(summaries['conf'], {
            'present': True, 'shape': [2, 32, 32], 'dtype': 'float32', 'finite': True})
        self.assertEqual(summaries['processed_images'], {
            'present': True, 'shape': [2, 32, 32, 3], 'dtype': 'uint8', 'finite': True})

    def test_optional_da3_arrays_enforce_shape_finiteness_and_dtype(self):
        self.make_input(1)
        cases = [
            (FakeProvider(conf=np.ones((1, 31, 32), dtype=np.float32)), 'confidence shape'),
            (FakeProvider(conf=np.full((1, 32, 32), np.nan, dtype=np.float32)), 'confidence must'),
            (FakeProvider(conf=np.ones((1, 32, 32), dtype=np.int32)), 'confidence must'),
            (FakeProvider(processed_images=np.ones((1, 32, 31, 3), dtype=np.uint8)), 'processed_images shape'),
            (FakeProvider(processed_images=np.full((1, 32, 32, 3), np.inf, dtype=np.float32)), 'processed_images must'),
            (FakeProvider(processed_images=np.ones((1, 32, 32, 3), dtype=np.int16)), 'processed_images must'),
        ]
        for index, (provider, error) in enumerate(cases):
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    stage.run(self.source, self.root / f'bad-{index}', self.weights, 'cpu', provider)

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

    def test_check_revalidates_original_manifest_and_frames(self):
        self.make_input(1)
        output = self.root / 'out'
        stage.run(self.source, output, self.weights, 'cpu', FakeProvider())
        manifest_path = self.source / 'manifest.json'
        manifest_path.write_text(manifest_path.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'original RGB observation manifest hash mismatch'):
            stage.check(output)

        self.make_input(1)
        output2 = self.root / 'out2'
        stage.run(self.source, output2, self.weights, 'cpu', FakeProvider())
        (self.source / '0.png').write_bytes(b'changed original frame')
        with self.assertRaisesRegex(ValueError, 'RGB frame hash mismatch'):
            stage.check(output2)

        self.make_input(1)
        output3 = self.root / 'out3'
        stage.run(self.source, output3, self.weights, 'cpu', FakeProvider())
        (self.source / '0.png').unlink()
        with self.assertRaisesRegex(ValueError, 'missing frame'):
            stage.check(output3)

    def test_input_manifest_and_frame_symlinks_are_rejected(self):
        self.make_input(1)
        real_manifest = self.root / 'real-manifest.json'
        (self.source / 'manifest.json').rename(real_manifest)
        (self.source / 'manifest.json').symlink_to(real_manifest)
        with self.assertRaisesRegex(ValueError, 'manifest must not be a symlink'):
            stage._read_inputs(self.source)

        (self.source / 'manifest.json').unlink()
        shutil_manifest = json.loads(real_manifest.read_text())
        (self.source / 'manifest.json').write_text(json.dumps(shutil_manifest))
        external_frame = self.root / 'external.png'
        (self.source / '0.png').rename(external_frame)
        (self.source / '0.png').symlink_to(external_frame)
        with self.assertRaisesRegex(ValueError, 'frame must not be a symlink'):
            stage._read_inputs(self.source)

    def test_nonmetric_prediction_fails_explicitly(self):
        self.make_input(1)
        output = self.root / 'out'
        with self.assertRaisesRegex(ValueError, 'not explicitly metric'):
            stage.run(self.source, output, self.weights, 'cpu', FakeProvider(metric=False))
        record = json.loads((output / 'run.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['phase'], 'prediction_validation')
        self.assertIn('scale', record['failure']['reason'])

    def test_integer_metric_flag_matches_da3_prediction_contract(self):
        self.make_input(1)
        output = self.root / 'out'
        stage.run(self.source, output, self.weights, 'cpu', FakeProvider(metric=1))
        stage.check(output)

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

    def test_nonrigid_or_left_handed_extrinsics_are_rejected(self):
        self.make_input(1)
        scaled = np.concatenate([np.diag([2., 1., 1.]), np.zeros((3, 1))], axis=1)[None]
        output = self.root / 'scaled'
        with self.assertRaisesRegex(ValueError, 'not orthonormal'):
            stage.run(self.source, output, self.weights, 'cpu', FakeProvider(extrinsics=scaled))
        reflected = np.concatenate([np.diag([-1., 1., 1.]), np.zeros((3, 1))], axis=1)[None]
        output2 = self.root / 'reflected'
        with self.assertRaisesRegex(ValueError, 'not right-handed'):
            stage.run(self.source, output2, self.weights, 'cpu', FakeProvider(extrinsics=reflected))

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
