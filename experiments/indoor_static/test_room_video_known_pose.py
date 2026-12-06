import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.indoor_static.room_video_floor_vo import frame_lineage
from experiments.indoor_static.room_video_known_pose import spatial_pose, vo_camera_poses


class KnownPoseTests(unittest.TestCase):
    def test_planar_pose_lifts_to_upright_camera_axes(self):
        planar = np.array([[0., -1., 2.], [1., 0., -3.], [0., 0., 1.]])
        actual = spatial_pose(planar)
        self.assertTrue(np.allclose(actual, [[0, 0, -1, 2], [0, 1, 0, 0],
                                             [1, 0, 0, -3]]))
        self.assertAlmostEqual(np.linalg.det(actual[:, :3]), 1.0)
        for invalid in (np.zeros((3, 3)), np.diag([2., 1., 1.]),
                        np.diag([-1., 1., 1.]), np.full((3, 3), np.nan)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                spatial_pose(invalid)

    def test_vo_chain_must_match_declared_center_and_frame_lineage(self):
        frames = [{'file': f'{i:04d}.ppm', 'rgb_sha256': str(i),
                   'tic': i + 1, 'time_seconds': float(i)} for i in range(2)]
        record = {'outcome': 'pose_diagnostic_complete', 'frames': frame_lineage(frames),
                  'edges': [{'from_index': 0, 'to_index': 1, 'status': 'fit',
                             'camera_center_m': [0.2, 0.3],
                             'chained_world_to_camera': [[1., 0., -.2],
                                                         [0., 1., -.3], [0., 0., 1.]]}]}
        poses = vo_camera_poses(record, frames)
        self.assertEqual(len(poses), 2)
        self.assertTrue(np.allclose(poses[1][:, 3], [-.2, 0, -.3]))
        changed = {**record, 'edges': [{**record['edges'][0], 'camera_center_m': [3., 4.]}]}
        with self.assertRaisesRegex(ValueError, 'center'):
            vo_camera_poses(changed, frames)
        changed = {**record, 'frames': record['frames'][::-1]}
        with self.assertRaisesRegex(ValueError, 'lineage'):
            vo_camera_poses(changed, frames)


if __name__ == '__main__':
    unittest.main()
