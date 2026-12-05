import unittest

import numpy as np

from experiments.indoor_objects.da3_multiview_association import robust_geometry


class RobustGeometryTests(unittest.TestCase):
    def test_backprojects_metric_mask_to_shared_world_bounds(self):
        mask = np.zeros((12, 16), dtype=bool)
        mask[3:9, 5:11] = True
        depth = np.full(mask.shape, 2.0, dtype=np.float32)
        intrinsics = np.array([[10.0, 0.0, 8.0], [0.0, 10.0, 6.0], [0.0, 0.0, 1.0]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)

        result = robust_geometry(mask, depth, intrinsics, extrinsics)

        self.assertEqual(result['point_count'], int(mask.sum()))
        self.assertEqual(result['centroid_world'][2], 2.0)
        self.assertAlmostEqual(result['centroid_world'][1], 0.1)
        self.assertEqual(len(result['world_points_sample']), 32)
        self.assertTrue(np.all(np.asarray(result['bounds_world'])[0] <=
                               np.asarray(result['bounds_world'])[1]))

    def test_rejects_too_few_depth_samples_and_discontinuity(self):
        mask = np.ones((4, 4), dtype=bool)
        intrinsics = np.array([[10.0, 0.0, 2.0], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]])
        extrinsics = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            robust_geometry(mask, np.full((4, 4), np.nan), intrinsics, extrinsics)

        depth = np.full((4, 4), 4.0, dtype=np.float64)
        depth[0, :] = 1.0
        depth[1, :3] = 1.0
        with self.assertRaisesRegex(ValueError, 'discontinuous'):
            robust_geometry(mask, depth, intrinsics, extrinsics)


if __name__ == '__main__':
    unittest.main()
