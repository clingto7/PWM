import sys
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.indoor_static.da3_window_pose import (fit_similarity_2d, plan_windows,
    select_indices, verify_window_lineage)


class WindowPlanningTests(unittest.TestCase):
    def test_stride_includes_final_and_windows_cover_with_exact_overlap(self):
        chosen = select_indices(47)
        self.assertEqual(chosen, list(range(0, 47, 5)) + [46])
        windows = plan_windows(chosen)
        self.assertEqual(sorted(set(i for w in windows for i in w)), chosen)
        self.assertTrue(all(1 <= len(w) <= 12 for w in windows))
        for left, right in zip(windows, windows[1:]):
            self.assertEqual(left[-4:], right[:4])

    def test_short_route_is_one_window(self):
        self.assertEqual(plan_windows(list(range(10))), [list(range(10))])

    def test_tampered_window_lineage_is_rejected(self):
        raw = b'P6\n1 1\n255\n' + bytes([1, 2, 3])
        frame = {'tic': 7, 'rgb_sha256': hashlib.sha256(bytes([1, 2, 3])).hexdigest()}
        entry = {'source_index': 0, 'tic': 7, 'source_rgb_sha256': frame['rgb_sha256'],
                 'file': '00000.ppm', 'sha256': hashlib.sha256(raw).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / entry['file']
            path.write_bytes(raw)
            manifest = {'frames': [entry]}
            verify_window_lineage(Path(tmp), manifest, [0], [frame], [bytes([1, 2, 3])])
            tampered = dict(entry, tic=8)
            with self.assertRaisesRegex(ValueError, 'lineage'):
                verify_window_lineage(Path(tmp), {'frames': [tampered]}, [0], [frame], [bytes([1, 2, 3])])


class SimilarityTests(unittest.TestCase):
    def test_recovers_proper_similarity(self):
        theta, scale = 0.37, 1.4
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]])
        source = np.array([[0., 0.], [1., 0.], [0., 2.], [1.5, 1.], [2., -1.]])
        target = scale * source @ rotation + np.array([3., -2.])
        result = fit_similarity_2d(source, target)
        self.assertEqual(result['status'], 'aligned')
        self.assertAlmostEqual(result['scale'], scale, places=10)
        self.assertAlmostEqual(result['determinant'], 1.0, places=10)
        self.assertLess(result['residual_rms_m'], 1e-10)

    def test_turn_only_overlap_abstains(self):
        source = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
        result = fit_similarity_2d(source, source + [10., 4.])
        self.assertEqual(result['status'], 'abstained')
        self.assertEqual(result['reason'], 'degenerate_overlap_geometry')


if __name__ == '__main__':
    unittest.main()
