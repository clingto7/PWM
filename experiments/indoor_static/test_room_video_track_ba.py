import unittest

import numpy as np

from experiments.indoor_static.room_video_track_ba import (
    Problem, _relative_steps, evaluate, optimize, project)


class TrackBundleAdjustmentTests(unittest.TestCase):
    def test_synthetic_upright_poses_reduce_reprojection_error(self):
        true_cameras = np.array([[0., 0., 0.], [.2, 0., .02], [.4, .04, .03]])
        points = np.array([[x, y, z] for x in (-1., -.4, .3, .9)
                           for y in (-.6, .2) for z in (2.5, 3.5)])
        ci = np.repeat(np.arange(3), len(points))
        pi = np.tile(np.arange(len(points)), 3)
        intrinsics = np.array([160., 160., 160., 120.])
        pixels, _ = project(true_cameras, points, ci, pi, intrinsics)
        initial = true_cameras.copy()
        initial[1:, 0] += .08
        initial[1:, 2] += .04
        problem = Problem(initial, points.copy(), ci, pi, pixels, intrinsics)
        before, _ = project(initial, points, ci, pi, intrinsics)
        result = optimize(problem, max_nfev=25)
        after, _ = project(result['cameras'], result['points'], ci, pi, intrinsics)
        self.assertLess(np.median(np.linalg.norm(after - pixels, axis=1)),
                        np.median(np.linalg.norm(before - pixels, axis=1)))
        self.assertTrue(np.allclose(result['cameras'][0], true_cameras[0]))
        self.assertEqual(result['cheirality_fraction'], 1.0)

    def test_heldout_track_is_triangulated_from_two_views(self):
        cameras = np.array([[0., 0., 0.], [.2, 0., 0.], [.5, 0., 0.],
                            [.8, 0., 0.]])
        point = np.array([[.4, -.3, 3.]])
        intrinsics = np.array([160., 160., 160., 120.])
        pixels, _ = project(cameras, point, np.arange(4), np.zeros(4, int), intrinsics)
        track = (5, np.array([99., 99., 99.]), list(zip(range(4), pixels)))
        result = evaluate(cameras, [track], intrinsics)
        self.assertEqual(result['valid_tracks'], 1)
        self.assertLess(result['reprojection_p90_px'], 1e-8)

    def test_relative_step_detects_direction_change_at_equal_speed(self):
        forward = np.array([[0., 0., 0.], [1., 0., 0.]])
        sideways = np.array([[0., 0., 0.], [0., 1., 0.]])
        self.assertAlmostEqual(np.linalg.norm(np.diff(forward[:, :2], axis=0)),
                               np.linalg.norm(np.diff(sideways[:, :2], axis=0)))
        self.assertGreater(np.linalg.norm(_relative_steps(forward)
                                          - _relative_steps(sideways)), 1.)


if __name__ == '__main__':
    unittest.main()
