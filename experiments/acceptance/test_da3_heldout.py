import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from da3_heldout import _frames, fit_similarity


class DA3HeldoutGeometryTests(unittest.TestCase):
    def test_proper_similarity_recovers_scale_and_translation(self):
        source = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1]], dtype=float)
        angle = 0.37
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        target = 0.0328856 * source @ rotation + np.array([1.2, -0.7])
        fit = fit_similarity(source, target)
        self.assertAlmostEqual(fit['scale'], 0.0328856, places=8)
        self.assertLess(fit['rms_m'], 1e-10)
        self.assertGreater(np.linalg.det(fit['rotation']), 0.999999)

    def test_rejects_collinear_source_calibration(self):
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            fit_similarity([[0, 0], [1, 0], [2, 0]], [[0, 0], [1, 1], [2, 2]])

    def test_calibration_fit_is_source_only_and_not_reflected(self):
        src = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], dtype=float)
        reflected = src * [-1, 1]
        fit = fit_similarity(src, reflected)
        # A proper rotation cannot silently accept the reflection as an exact fit.
        self.assertGreater(np.linalg.det(fit['rotation']), 0)
        self.assertGreater(fit['rms_m'], 0.1)

    def test_frame_hash_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            image = base / 'frame.ppm'
            image.write_bytes(b'P6\n1 1\n255\nabc')
            row = {'tic': 5, 'file': image.name, 'sha256': hashlib.sha256(image.read_bytes()).hexdigest()}
            self.assertEqual(list(_frames({'frames': [row]}, base, 'test')), [5])
            image.write_bytes(b'P6\n1 1\n255\nxyz')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                _frames({'frames': [row]}, base, 'test')


if __name__ == '__main__':
    unittest.main()
