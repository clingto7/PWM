"""Source-only retrieval checks; A800 runs exercise the OpenCV gate."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.indoor_static import room_video_sift_loops as loops


class LoopRetrievalTest(unittest.TestCase):
    def test_sift_orientations_at_one_pixel_count_once(self):
        left = [SimpleNamespace(pt=p) for p in ((10, 20), (10, 20), (80, 90))]
        right = [SimpleNamespace(pt=p) for p in ((11, 20), (11, 20), (81, 90))]
        matches = [SimpleNamespace(queryIdx=i, trainIdx=i, distance=float(i))
                   for i in range(3)]
        a, b = loops.distinct_correspondences(left, right, matches)
        self.assertEqual(len(a), 2)
        self.assertEqual(len(b), 2)

    def test_checker_rejects_bool_for_numeric_field(self):
        expected = {'source_path': '/test', 'frames': [{'index': 0}]}
        with tempfile.TemporaryDirectory() as temporary, patch.object(
                loops, 'compute', return_value=expected):
            artifact = Path(temporary) / 'artifact.json'
            artifact.write_text(json.dumps(expected, sort_keys=True))
            self.assertTrue(loops.check(artifact))
            changed = {'source_path': '/test', 'frames': [{'index': False}]}
            artifact.write_text(json.dumps(changed, sort_keys=True))
            self.assertFalse(loops.check(artifact))

    def test_distant_revisit_survives_coarse_to_fine_selection(self):
        rng = np.random.default_rng(42)
        images = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8).tobytes()
                  for _ in range(46)]
        images[45] = images[0]
        pairs, _ = loops.retrieval(images)
        self.assertIn((0, 45), {(p['i'], p['j']) for p in pairs})
        self.assertTrue(all(p['j'] - p['i'] >= loops.GATES['minimum_frame_gap']
                            for p in pairs))


if __name__ == '__main__':
    unittest.main()
