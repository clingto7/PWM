"""Online camera motion stays deterministic and inside its follow limit."""
import unittest

import numpy as np

from camera_motion import OrbitFollowCamera


class OrbitFollowCameraTest(unittest.TestCase):
    def test_source_pose_and_bounded_follow(self):
        scene_camera = {'position_m': [0, -5, 1],
                        'forward': [0, 1, 0], 'up': [0, 0, 1]}
        controller = OrbitFollowCamera(scene_camera, [0, 0, 0], arc_deg=0,
                                       follow_time_s=0, follow_limit_m=.5)
        source = controller.update([0, 0, 0], 1 / 30)
        moved = controller.update([10, 0, 0], 1 / 30)
        self.assertEqual(source['position_m'], [0, -5, 1])
        np.testing.assert_allclose(moved['position_m'], [.5, -5, 1])
        self.assertEqual(source['time_s'], 1 / 30)
        self.assertEqual(moved['time_s'], 2 / 30)

    def test_repeatable_orbit_without_wall_clock_time(self):
        camera = {'position_m': [0, -5, 0],
                  'forward': [0, 1, 0], 'up': [0, 0, 1]}
        def rollout():
            controller = OrbitFollowCamera(camera, [0, 0, 0],
                                           arc_deg=12, period_s=2)
            return [controller.update([0, 0, 0], 1 / 30) for _ in range(31)]
        poses = rollout()
        self.assertEqual(poses, rollout())
        self.assertGreater(poses[15]['position_m'][0], .5)
        self.assertAlmostEqual(poses[30]['orbit_yaw_deg'], 0)


if __name__ == '__main__':
    unittest.main()
