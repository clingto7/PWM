import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.indoor_objects.da3_multiview_association import (
    associate_candidates,
    candidate_eligibility,
    check,
    robust_geometry,
)


class RobustGeometryTests(unittest.TestCase):
    def test_candidate_eligibility_rejects_high_wall_texture_and_accepts_grounded_prop(self):
        wall = np.zeros((100, 120), dtype=bool)
        wall[12:46, 8:112] = True
        result = candidate_eligibility(wall)
        self.assertFalse(result['eligible'])
        self.assertIn('bbox_too_wide_for_compact_candidate', result['abstention_reasons'])
        self.assertIn('candidate_not_grounded_in_lower_image', result['abstention_reasons'])

        prop = np.zeros_like(wall)
        prop[60:84, 48:70] = True
        result = candidate_eligibility(prop)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['abstention_reasons'], [])
        self.assertEqual(result['measurements']['bottom_fraction'], 0.84)

    def test_checker_recomputes_artifact_and_rejects_tampering(self):
        artifact = {'schema': 'synthetic', 'frames': [], 'status': 'abstained',
                    'selected': None, 'policy': {'candidate_eligibility': True}}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'association.json').write_text(json.dumps(artifact))
            with patch('experiments.indoor_objects.da3_multiview_association.compute', return_value=artifact):
                result = check(output, Path(tmp), Path(tmp), Path(tmp))
                self.assertTrue(result['passed'])
                artifact['policy']['candidate_eligibility'] = False
                with self.assertRaisesRegex(ValueError, 'deterministic recomputation'):
                    check(output, Path(tmp), Path(tmp), Path(tmp))

    def test_backprojects_metric_mask_to_shared_world_bounds(self):
        mask = np.zeros((12, 16), dtype=bool)
        mask[3:9, 5:11] = True
        depth = np.full(mask.shape, 2.0, dtype=np.float32)
        intrinsics = np.array([[10.0, 0.0, 8.0], [0.0, 10.0, 6.0], [0.0, 0.0, 1.0]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)[None]

        result = robust_geometry(mask, depth, intrinsics, extrinsics, frame_index=0)

        self.assertEqual(result['point_count'], int(mask.sum()))
        self.assertEqual(result['centroid_world'][2], 2.0)
        self.assertAlmostEqual(result['centroid_world'][1], 0.1)
        self.assertEqual(len(result['world_points_sample']), 32)
        self.assertTrue(np.all(np.asarray(result['bounds_world'])[0] <=
                               np.asarray(result['bounds_world'])[1]))

    def test_rejects_too_few_depth_samples_and_discontinuity(self):
        mask = np.ones((4, 4), dtype=bool)
        intrinsics = np.array([[10.0, 0.0, 2.0], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)[None]
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            robust_geometry(mask, np.full((4, 4), np.nan), intrinsics, extrinsics, frame_index=0)

        depth = np.full((4, 4), 4.0, dtype=np.float64)
        depth[0, :] = 1.0
        depth[1, :3] = 1.0
        with self.assertRaisesRegex(ValueError, 'discontinuous'):
            robust_geometry(mask, depth, intrinsics, extrinsics, frame_index=0)

    def test_translated_cameras_share_frame_zero_world_coordinates(self):
        height, width = 12, 16
        first_mask = np.zeros((height, width), dtype=bool)
        second_mask = np.zeros_like(first_mask)
        first_mask[3:9, 5:11] = True
        second_mask[3:9, 2:8] = True
        depth = np.full((height, width), 3.0, dtype=np.float64)
        intrinsics = np.array([[10.0, 0.0, 8.0], [0.0, 10.0, 6.0], [0.0, 0.0, 1.0]])
        frame_zero = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)
        translated = np.concatenate((np.eye(3), np.array([[-0.9], [0.0], [0.0]])), axis=1)
        extrinsics = np.stack((frame_zero, translated))

        first = robust_geometry(first_mask, depth, intrinsics, extrinsics, frame_index=0)
        second = robust_geometry(second_mask, depth, intrinsics, extrinsics, frame_index=1)

        np.testing.assert_allclose(first['centroid_world'], second['centroid_world'], atol=1e-12)

    def test_rejects_non_compact_wall_sized_bounds(self):
        mask = np.ones((12, 40), dtype=bool)
        depth = np.full(mask.shape, 2.0, dtype=np.float64)
        intrinsics = np.array([[10.0, 0.0, 20.0], [0.0, 10.0, 6.0], [0.0, 0.0, 1.0]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)[None]
        with self.assertRaisesRegex(ValueError, 'compact-object extent limit'):
            robust_geometry(mask, depth, intrinsics, extrinsics, frame_index=0)

    def test_association_requires_three_independent_consistent_views(self):
        frames = []
        for index in range(4):
            frames.append({'candidates': [{'status': 'candidate', 'proposal_index': index,
                                           'mask_sha256': str(index), 'sam2_iou_score': 0.95,
                                           'centroid_world': [1.0 + index * 0.01, 0.5, 2.0],
                                           'bounds_world': [[0.8, 0.3, 1.8], [1.2, 0.7, 2.2]],
                                           'world_points_sample': [[1.0, 0.5, 2.0]]}]})

        result = associate_candidates(frames)

        self.assertIsNotNone(result['selected'])
        self.assertEqual(result['selected']['independent_view_support'], 4)
        self.assertGreaterEqual(result['selected']['confidence'], 0.78)

        result = associate_candidates(frames[:2])
        self.assertIsNone(result['selected'])


if __name__ == '__main__':
    unittest.main()
