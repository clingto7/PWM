"""Synthetic contracts for the DA3 depth/camera coordinate adapter."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from .da3_geometry import (
        adapt_prediction,
        backproject_depth,
        camera_centers_shared_world,
        camera_to_shared_world,
        load_prediction,
    )
except ImportError:  # unittest discovery with -s experiments/indoor_static
    from da3_geometry import (
        adapt_prediction,
        backproject_depth,
        camera_centers_shared_world,
        camera_to_shared_world,
        load_prediction,
    )


def _w2c(rotation, center):
    matrix = np.zeros((3, 4), dtype=np.float64)
    matrix[:, :3] = rotation
    matrix[:, 3] = -rotation @ center
    return matrix


class DA3GeometryTest(unittest.TestCase):
    def test_backproject_uses_optical_z_and_inverse_intrinsics(self):
        depth = np.array([[2.0]])
        intrinsics = np.array([[2.0, 0.25, 0.5], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
        points, valid = backproject_depth(depth, intrinsics)
        np.testing.assert_array_equal(valid, [[True]])
        np.testing.assert_allclose(points, [[-0.5, 0.0, 2.0]])

        off_center, _ = backproject_depth(np.array([[2.0, 2.0]]), intrinsics)
        np.testing.assert_allclose(off_center[1], [0.5, 0.0, 2.0])
        depth_grid = np.array([[2.0, 3.0], [4.0, 5.0]])
        grid_points, grid_valid = backproject_depth(depth_grid, intrinsics)
        np.testing.assert_allclose(grid_points[:, 2], depth_grid[grid_valid])

    def test_two_camera_pose_round_trip_into_first_camera_anchor(self):
        angle = np.deg2rad(90.0)
        # Camera 1 is rotated +90 degrees around y in the anchor camera frame.
        camera_to_anchor_rotation = np.array([
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ])
        center = np.array([1.0, 0.25, -0.5])
        extrinsics = np.stack((
            _w2c(np.eye(3), np.zeros(3)),
            _w2c(camera_to_anchor_rotation.T, center),
        ))
        anchor_point = np.array([2.0, 0.5, 4.0])
        camera_point_1 = camera_to_anchor_rotation.T @ (anchor_point - center)
        points_camera = np.stack((anchor_point, camera_point_1))[:, None, :]

        shared = camera_to_shared_world(points_camera, extrinsics)
        expected = np.array([anchor_point[0], -anchor_point[1], anchor_point[2]])
        np.testing.assert_allclose(shared[:, 0, :], np.stack((expected, expected)), atol=1e-12)
        np.testing.assert_allclose(
            camera_centers_shared_world(extrinsics),
            [[0.0, 0.0, 0.0], [center[0], -center[1], center[2]]],
            atol=1e-12,
        )

    def test_single_frame_anchor_and_strict_homogeneous_pose(self):
        pose = np.eye(4)[None, ...]
        points = np.array([[[1.0, 2.0, 3.0]]])
        shared = camera_to_shared_world(points, pose)
        np.testing.assert_allclose(shared, [[[1.0, -2.0, 3.0]]])

        prediction = load_prediction_from_arrays(
            np.ones((1, 1, 1)), np.eye(3)[None, ...], pose
        )
        np.testing.assert_equal(prediction.extrinsics.shape, (1, 3, 4))

    def test_invalid_intrinsics_and_rigid_transforms_are_rejected(self):
        depth = np.ones((1, 2, 2))
        good_k = np.eye(3)[None, ...]
        good_pose = np.eye(4)[None, ...]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "prediction.npz"
            np.savez(path, depth=depth, intrinsics=np.zeros_like(good_k), extrinsics=good_pose)
            with self.assertRaisesRegex(ValueError, "invertible"):
                load_prediction(path)

            nonstandard_k = good_k.copy()
            nonstandard_k[0, 2, 0] = 0.1
            np.savez(path, depth=depth, intrinsics=nonstandard_k, extrinsics=good_pose)
            with self.assertRaisesRegex(ValueError, "bottom row \[0,0,1\]"):
                load_prediction(path)

            negative_focal_k = good_k.copy()
            negative_focal_k[0, 0, 0] = -1.0
            np.savez(path, depth=depth, intrinsics=negative_focal_k, extrinsics=good_pose)
            with self.assertRaisesRegex(ValueError, "focal lengths fx and fy must be positive"):
                load_prediction(path)

            bad_pose = good_pose.copy()
            bad_pose[0, 0, 0] = 2.0
            np.savez(path, depth=depth, intrinsics=good_k, extrinsics=bad_pose)
            with self.assertRaisesRegex(ValueError, "orthonormal"):
                load_prediction(path)

            reflected_pose = good_pose.copy()
            reflected_pose[0, 0, 0] = -1.0
            np.savez(path, depth=depth, intrinsics=good_k, extrinsics=reflected_pose)
            with self.assertRaisesRegex(ValueError, "right-handed"):
                load_prediction(path)

            bad_bottom_row = good_pose.copy()
            bad_bottom_row[0, 3, 0] = 0.1
            np.savez(path, depth=depth, intrinsics=good_k, extrinsics=bad_bottom_row)
            with self.assertRaisesRegex(ValueError, "bottom row"):
                load_prediction(path)

    def test_saved_racing_prediction_structure_smoke(self):
        path = (Path(__file__).parents[1] / "first_image" / "da3nested_output"
                / "prediction.npz")
        result = adapt_prediction(path)
        self.assertEqual(result["coordinate_convention"]["anchor_frame"], 0)
        self.assertEqual(result["coordinate_convention"]["depth"], "optical_axis_z")
        self.assertEqual(len(result["frames"]), 1)
        frame = result["frames"][0]
        self.assertGreater(frame["valid_point_count"], 0)
        self.assertEqual(frame["total_pixel_count"], 280 * 504)
        self.assertEqual(frame["points_shared_world"].shape,
                         (frame["valid_point_count"], 3))
        np.testing.assert_allclose(frame["camera_center_shared_world"], [0, 0, 0], atol=1e-8)


def load_prediction_from_arrays(depth, intrinsics, extrinsics):
    """Use the file loader contract while keeping test fixture arrays temporary."""
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "prediction.npz"
        np.savez(path, depth=depth, intrinsics=intrinsics, extrinsics=extrinsics)
        return load_prediction(path)


if __name__ == "__main__":
    unittest.main()
