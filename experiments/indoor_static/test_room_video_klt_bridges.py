import unittest

import numpy as np

from experiments.indoor_static.room_video_klt_bridges import _patch, epipolar_error
from experiments.indoor_static.room_video_track_ba import project


class KltBridgeTests(unittest.TestCase):
    def test_epipolar_error_detects_changed_correspondence(self):
        cameras = np.array([[0., 0., 0.], [.2, 0., 0.]])
        points = np.array([[x, y, z] for x in (-.5, 0., .5)
                           for y in (-.3, .2) for z in (2., 3.)])
        k = np.array([160., 160., 160., 120.])
        pi = np.arange(len(points))
        left, _ = project(cameras, points, np.zeros(len(points), int), pi, k)
        right, _ = project(cameras, points, np.ones(len(points), int), pi, k)
        translation = np.array([[-.2, 0., 0.]])
        essential = np.array([[0., -translation[0, 2], translation[0, 1]],
                              [translation[0, 2], 0., -translation[0, 0]],
                              [-translation[0, 1], translation[0, 0], 0.]])
        self.assertLess(float(np.max(epipolar_error(essential, left, right))), 1e-8)
        altered = right.copy()
        altered[:, 1] += 5
        self.assertGreater(float(np.median(epipolar_error(essential, left, altered))), 4.)

    def test_patch_rejects_flat_and_normalizes_texture(self):
        image = np.zeros((30, 30), np.uint8)
        self.assertIsNone(_patch(image, np.array([15., 15.])))
        image[13:17, 13:17] = 255
        patch = _patch(image, np.array([15., 15.]))
        self.assertAlmostEqual(float(np.sum(patch * patch)), 1.)


if __name__ == '__main__':
    unittest.main()
