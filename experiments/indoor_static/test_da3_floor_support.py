"""Synthetic floor fitting contracts without a model or game diagnostics."""

import unittest

import numpy as np

try:
    from .da3_floor_support import fit_floor_support
except ImportError:
    from da3_floor_support import fit_floor_support


def _depth_for_plane(normal, offset, height=48, width=64, camera_to_anchor=None, center=None):
    """Render optical-z intersections for camera looking level at a floor."""
    k = np.array([[45.0, 0, width / 2], [0, 45.0, height / 2], [0, 0, 1]])
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    rays_camera = np.stack(((cols - width / 2) / 45, (rows - height / 2) / 45,
                            np.ones_like(cols)), axis=-1)
    camera_to_anchor = np.eye(3) if camera_to_anchor is None else camera_to_anchor
    center = np.zeros(3) if center is None else center
    flip_y = np.diag([1.0, -1.0, 1.0])
    rays_world = rays_camera @ (flip_y @ camera_to_anchor).T
    origin = flip_y @ center
    denom = rays_world @ normal
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        distance = -(normal @ origin + offset) / denom
    depth = np.where((distance > 0) & (np.abs(denom) > 1e-6), distance, 8.0)
    depth = np.where(np.isfinite(depth), depth, 8.0)
    # Noise and foreground clutter exercise robust fitting.
    depth = depth.astype(float)
    depth[8:15, 20:40] = 2.0
    depth[:, :3] = 1.0  # foreground wall strip
    rotation_w2c = camera_to_anchor.T
    pose = np.eye(4)
    pose[:3, :3] = rotation_w2c
    pose[:3, 3] = -rotation_w2c @ center
    return depth[None], k[None], pose[None]


class DA3FloorSupportTest(unittest.TestCase):
    def test_horizontal_floor_with_wall_and_object_clutter(self):
        depth, k, pose = _depth_for_plane(np.array([0.0, 1.0, 0.0]), 1.6)
        result = fit_floor_support(depth, k, pose)
        self.assertGreater(result.inlier_count, 30)
        self.assertAlmostEqual(result.scale, 1.0, delta=0.25)
        self.assertTrue(result.frames[0]["observed_floor_sample_xz"])
        self.assertEqual(result.frames[0]["source"], "da3_depth_lower_image_plane_inliers")

    def test_sloped_floor_is_accepted_and_no_floor_is_rejected(self):
        normal = np.array([0.15, np.sqrt(1 - 0.15**2), 0.0])
        depth, k, pose = _depth_for_plane(normal, 1.6 * normal[1])
        result = fit_floor_support(depth, k, pose)
        self.assertGreater(result.inlier_count, 30)
        with self.assertRaisesRegex(ValueError, "no trustworthy floor"):
            fit_floor_support(np.full_like(depth, 8.0), k, pose)

    def test_two_frames_share_first_camera_anchor_for_plane_and_grid(self):
        normal = np.array([0.0, 1.0, 0.0])
        offset = 1.6
        first, k, pose0 = _depth_for_plane(normal, offset)
        angle = np.deg2rad(10)
        camera_to_anchor = np.array([
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ])
        second, _, pose1 = _depth_for_plane(
            normal, offset, camera_to_anchor=camera_to_anchor,
            center=np.array([0.3, 0.0, 0.2]),
        )
        result = fit_floor_support(
            np.concatenate((first, second)), np.concatenate((k, k)),
            np.concatenate((pose0, pose1)),
        )
        np.testing.assert_allclose(result.plane, [0.0, 1.0, 0.0, 1.6], atol=1e-8)
        self.assertTrue(result.frames[0]["supported_grid_xz"])
        self.assertTrue(result.frames[1]["supported_grid_xz"])
        shared_cells = {tuple(cell) for cell in result.frames[0]["supported_grid_xz"]} & {
            tuple(cell) for cell in result.frames[1]["supported_grid_xz"]
        }
        self.assertTrue(shared_cells)


if __name__ == "__main__":
    unittest.main()
