"""Synthetic contracts for conservative metric DA3 scene construction."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import shutil

import numpy as np

try:
    from .da3_scene_builder import SCHEMA, build, check as check_scene, run as run_scene
except ImportError:
    from da3_scene_builder import SCHEMA, build, check as check_scene, run as run_scene


def _prediction(camera_centers=((0.0, 0.0, 0.0),)):
    height, width = 64, 80
    fx = fy = 70.0
    cx, cy = width / 2, height / 2
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    # Camera is at y=1.6 m and looks along +z. Pixels below the horizon hit the
    # floor. A measured vertical panel at z=3 m occupies a small image patch.
    yray = -(rows - cy) / fy
    depths = []
    poses = []
    for center_x, _, center_z in camera_centers:
        with np.errstate(divide="ignore", invalid="ignore"):
            floor_depth = 1.6 / -yray
        depth = np.where(yray < -0.02, floor_depth, 8.0)
        depth = np.where(np.isfinite(depth), depth, 8.0)
        z_panel = 3.0 - center_z
        column_shift = round(fx * center_x / z_panel)
        panel = ((rows >= 17) & (rows <= 30) &
                 (cols >= 32 - column_shift) & (cols <= 46 - column_shift))
        depth[panel] = z_panel
        depths.append(depth)
        pose = np.eye(4)
        pose[:3, 3] = [-center_x, 0.0, -center_z]
        poses.append(pose)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "prediction.npz"
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)[None]
        intrinsics = np.repeat(k, len(depths), axis=0)
        np.savez(path, depth=np.stack(depths).astype(float), intrinsics=intrinsics,
                 extrinsics=np.stack(poses))
        yield path, temp


class DA3SceneBuilderTest(unittest.TestCase):
    def test_metric_floor_and_observed_panel_produce_scene_and_collision(self):
        context = _prediction()
        path, temp = next(context)
        try:
            output = Path(temp) / "scene"
            scene = build(path, output)
            self.assertEqual(scene["schema"], SCHEMA)
            self.assertEqual(scene["coordinate_convention"]["units"], "meters")
            self.assertGreater(scene["floor"]["observed_cell_count"], 10)
            self.assertGreater(scene["static_geometry"]["observed_occupancy_voxel_count"], 0)
            self.assertTrue((output / "visual.obj").is_file())
            self.assertTrue((output / "collision.obj").is_file())
            self.assertIn("unobserved space is unknown and not traversable", scene["limitations"])
            collision = (output / "collision.obj").read_text()
            self.assertIn("f ", collision)
        finally:
            context.close()

    def test_eye_height_prior_calibrates_model_scale_and_scene_geometry(self):
        context = _prediction()
        path, temp = next(context)
        try:
            with np.load(path, allow_pickle=False) as data:
                depth = data["depth"] * 0.5
                intrinsics = data["intrinsics"].copy()
                extrinsics = data["extrinsics"].copy()
            np.savez(path, depth=depth, intrinsics=intrinsics, extrinsics=extrinsics)
            scene = build(path, Path(temp) / "calibrated")
            calibration = scene["source"]["eye_height_calibration"]
            self.assertAlmostEqual(calibration["raw_model_eye_height_m"], 0.8, delta=0.1)
            self.assertAlmostEqual(calibration["depth_to_scene_scale"], 2.0, delta=0.2)
            self.assertAlmostEqual(scene["floor"]["plane"][3], 1.6, delta=0.1)
        finally:
            context.close()

    def test_aligned_mask_pixels_are_removed_from_floor_and_static_voxels(self):
        context = _prediction()
        path, temp = next(context)
        try:
            mask = np.zeros((64, 80), dtype=bool)
            mask[17:31, 32:47] = True  # observed synthetic vertical panel
            provenance = {"selected_mask_pixels_sha256": "a" * 64,
                          "source_run_hashes": {"object_replay_sha256": "b" * 64}}
            scene = build(path, Path(temp) / "excluded", exclude_aligned_mask=mask,
                          exclusion_provenance=provenance)
            baseline = build(path, Path(temp) / "baseline")
            self.assertGreater(baseline["static_geometry"]["observed_occupancy_voxel_count"], 0)
            self.assertEqual(scene["static_geometry"]["observed_occupancy_voxel_count"], 0)
            self.assertEqual(scene["object_mask_exclusion"], provenance)
            self.assertEqual(scene["static_geometry"]["excluded_object_mask_sha256"],
                             provenance["selected_mask_pixels_sha256"])
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                build(path, Path(temp) / "orphaned-provenance", exclusion_provenance=provenance)
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                build(path, Path(temp) / "orphaned-mask", exclude_aligned_mask=mask)
        finally:
            context.close()

    def test_mask_removing_floor_support_fails_closed(self):
        context = _prediction()
        path, temp = next(context)
        try:
            mask = np.zeros((64, 80), dtype=bool)
            mask[35:, :] = True
            provenance = {"selected_mask_pixels_sha256": "a" * 64}
            with self.assertRaisesRegex(ValueError, "trustworthy floor"):
                build(path, Path(temp) / "insufficient", exclude_aligned_mask=mask,
                      exclusion_provenance=provenance)
        finally:
            context.close()

    def test_nonempty_output_rejected(self):
        context = _prediction()
        path, temp = next(context)
        try:
            output = Path(temp) / "scene"
            output.mkdir()
            (output / "keep").touch()
            with self.assertRaisesRegex(ValueError, "must be empty"):
                build(path, output)
        finally:
            context.close()

    def test_translated_two_frame_scene_uses_frame_zero_world_anchor(self):
        context = _prediction(((0.0, 0.0, 0.0), (0.3, 0.0, 0.2)))
        path, temp = next(context)
        single_context = _prediction()
        single_path, single_temp = next(single_context)
        try:
            output = Path(temp) / "scene"
            scene = build(path, output)
            x_indices = [x for x, _ in scene["floor"]["cells_xz"]]
            z_indices = [z for _, z in scene["floor"]["cells_xz"]]
            single = build(single_path, Path(single_temp) / "single")
            single_x = [x for x, _ in single["floor"]["cells_xz"]]
            single_z = [z for _, z in single["floor"]["cells_xz"]]
            # The second camera's positive x/z translation must extend the
            # observed patch in the shared frame. A per-frame local transform
            # would collapse both views onto the first camera's extent.
            self.assertGreater(max(x_indices), max(single_x) + 1)
            self.assertGreaterEqual(max(z_indices), max(single_z) + 1)
            self.assertGreater(scene["floor"]["observed_cell_count"], 250)
        finally:
            context.close()
            single_context.close()

    def test_run_records_lineage_and_checker_rejects_prediction_change(self):
        context = _prediction()
        path, temp = next(context)
        try:
            observation = Path(temp) / "observation"
            observation.mkdir()
            shutil.copyfile(path, observation / "prediction.npz")
            (observation / "run.json").write_text('{"status":"complete"}\n')
            trusted = {"input": {"manifest_sha256": "a" * 64}}
            with patch("da3_observation.check", return_value=trusted):
                output = Path(temp) / "run"
                record = run_scene(observation, output)
                self.assertEqual(record["observation_manifest_sha256"], "a" * 64)
                self.assertEqual(json.loads((output / "scene.json").read_text())["schema"], SCHEMA)
                self.assertEqual(check_scene(output), record)
                (observation / "prediction.npz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "lineage hash mismatch"):
                    check_scene(output)
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
