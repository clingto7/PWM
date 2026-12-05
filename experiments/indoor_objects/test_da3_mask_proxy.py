import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import numpy as np
from PIL import Image

from da3_mask_proxy import (
    _processed_rgb, _proxy, align_mask, check, preprocess_rgb,
)


def _fixture_cv_resize(array, size, interpolation):
    resample = {0: Image.Resampling.NEAREST, 2: Image.Resampling.BICUBIC,
                3: Image.Resampling.BOX}[interpolation]
    return np.asarray(Image.fromarray(array).resize(size, resample=resample))


class DA3MaskProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cv_patch = mock.patch('da3_mask_proxy.cv2', SimpleNamespace(
            INTER_NEAREST=0, INTER_CUBIC=2, INTER_AREA=3, resize=_fixture_cv_resize))
        self.cv_patch.start()

    def tearDown(self):
        self.cv_patch.stop()
        self.temp.cleanup()

    def test_processed_rgb_and_sam_mask_share_exact_spatial_transform(self):
        source = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        processed, first, final = preprocess_rgb(source)
        mask = np.zeros((240, 320), dtype=bool)
        mask[80:160, 100:180] = True
        aligned = align_mask(mask, first, final)
        self.assertEqual(processed.shape[:2], aligned.shape)
        self.assertGreater(aligned.sum(), 0)
        self.assertEqual(first, (504, 378))
        self.assertEqual(final, (504, 378))

        run = self.root / 'matched-da3'
        (run / 'inputs').mkdir(parents=True)
        Image.fromarray(source).save(run / 'inputs' / '00001.png')
        np.savez_compressed(run / 'prediction.npz', processed_images=processed[None],
                            depth=np.ones((1, *processed.shape[:2])))
        recovered, depth, recovered_first, recovered_final = _processed_rgb(run, '00001.png', 504)
        np.testing.assert_array_equal(recovered, source)
        self.assertEqual(depth.shape, processed.shape[:2])
        self.assertEqual((recovered_first, recovered_final), (first, final))

    def test_processed_image_mismatch_rejected(self):
        source_dir = self.root / 'da3' / 'inputs'
        source_dir.mkdir(parents=True)
        source = np.random.default_rng(3).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        Image.fromarray(source).save(source_dir / '00001.png')
        processed, _, _ = preprocess_rgb(source)
        processed[0, 0, 0] ^= 1
        np.savez_compressed(self.root / 'da3' / 'prediction.npz',
                            processed_images=processed[None], depth=np.ones((1, *processed.shape[:2])))
        with self.assertRaisesRegex(ValueError, 'processed RGB differs'):
            _processed_rgb(self.root / 'da3', '00001.png', 504)

    def test_depth_proxy_is_above_floor_and_clear_of_static_occupancy(self):
        height = width = 40
        mask = np.zeros((height, width), dtype=bool)
        mask[5:35, 5:35] = True
        cols = np.arange(width, dtype=np.float64)[None, :]
        depth = np.broadcast_to(1.7 + 0.01 * cols, (height, width)).copy()
        k = np.array([[40., 0, 20.], [0, 40., 20.], [0, 0, 1.]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)
        proxy = _proxy(mask, depth, k, extrinsics, np.array([0., 1., 0., 0.]), set(), .1)
        self.assertTrue(proxy['movable'])
        self.assertGreater(proxy['dimensions_m'][1], .1)
        self.assertGreater(proxy['floor_support_fraction'], .12)
        blocked = _proxy(mask, depth, k, extrinsics, np.array([0., 1., 0., 0.]),
                         {(0, 20, 0)}, .1)
        self.assertFalse(blocked['movable'])

    def test_static_floor_mask_does_not_become_object_proxy(self):
        h = w = 48
        rows, cols = np.indices((h, w))
        mask = (rows >= 21) & (rows < 42) & (cols >= 8) & (cols < 40)
        depth = np.ones((h, w), dtype=np.float64)
        depth[mask] = 1.6 * 40.0 / (rows[mask] - 20)
        k = np.array([[40., 0, 24.], [0, 40., 20.], [0, 0, 1.]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)
        with self.assertRaisesRegex(ValueError, 'no separable above-floor'):
            _proxy(mask, depth, k, extrinsics, np.array([0., 1., 0., 1.6]), set(), .1)

    def test_checker_detects_artifact_tampering(self):
        path = self.root / 'proxy.json'
        artifact = {'schema': 'pwm.da3-sam-object-proxy.v1', 'evidence': 'fixture'}
        path.write_text(json.dumps(artifact))
        with mock.patch('da3_mask_proxy.build', return_value=artifact):
            self.assertTrue(check(path, 'object-run', 'da3-run', 'scene.json')['checks']['recomputed'])
        artifact['evidence'] = 'tampered'
        path.write_text(json.dumps(artifact))
        with mock.patch('da3_mask_proxy.build', return_value={
                'schema': 'pwm.da3-sam-object-proxy.v1', 'evidence': 'fixture'}):
            report = check(path, 'object-run', 'da3-run', 'scene.json')
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['checks']['recomputed'])


if __name__ == '__main__':
    unittest.main()
