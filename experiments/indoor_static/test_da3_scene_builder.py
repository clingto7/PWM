"""Synthetic contracts for conservative metric DA3 scene construction."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import shutil
from PIL import Image

import numpy as np

try:
    from .da3_scene_builder import (SCHEMA, build, check as check_scene, run as run_scene,
                                    _association_mask_binding)
except ImportError:
    from da3_scene_builder import (SCHEMA, build, check as check_scene, run as run_scene,
                                   _association_mask_binding)

OBSERVATION_MODULE = (run_scene.__module__.rsplit(".", 1)[0] + ".da3_observation"
                      if "." in run_scene.__module__ else "da3_observation")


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

    def test_floor_depth_residual_does_not_create_knee_high_collision(self):
        context = _prediction()
        path, temp = next(context)
        try:
            with np.load(path, allow_pickle=False) as data:
                depth = data["depth"].copy()
                intrinsics = data["intrinsics"].copy()
                extrinsics = data["extrinsics"].copy()
            depth[0, 48:58, 25:45] *= 0.96  # roughly 6 cm above the floor
            np.savez(path, depth=depth, intrinsics=intrinsics, extrinsics=extrinsics)
            scene = build(path, Path(temp) / "noisy_floor")
            self.assertGreater(scene["static_geometry"]["observed_occupancy_voxel_count"], 0)
            self.assertTrue(all(h >= 1 for _, _, h in scene["static_geometry"]["voxels_xzh"]))
            self.assertEqual(scene["static_geometry"]["minimum_obstacle_height_m"], 0.1)
        finally:
            context.close()

    def test_aligned_mask_pixels_are_removed_from_floor_and_static_voxels(self):
        context = _prediction()
        path, temp = next(context)
        try:
            mask = np.zeros((1, 64, 80), dtype=bool)
            mask[0, 17:31, 32:47] = True  # observed synthetic vertical panel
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
            mask = np.zeros((1, 64, 80), dtype=bool)
            mask[0, 35:, :] = True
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
            with patch(f"{OBSERVATION_MODULE}.check", return_value=trusted):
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

    def test_association_binding_aligns_selected_per_frame_masks_and_rejects_tamper(self):
        context = _prediction(((0.0, 0.0, 0.0), (0.3, 0.0, 0.2)))
        prediction, temp = next(context)
        try:
            from experiments.indoor_objects import da3_multiview_association as association
            root = Path(temp)
            da3_dir, proposals_dir, rgb_dir, assoc_dir = [root / name for name in
                ("da3", "proposals", "rgb", "association")]
            for path in (da3_dir, proposals_dir, rgb_dir, assoc_dir):
                path.mkdir()
            with np.load(prediction, allow_pickle=False) as arrays:
                depth, intrinsics, extrinsics = arrays["depth"], arrays["intrinsics"], arrays["extrinsics"]
            processed_images = np.zeros((2, 64, 80, 3), dtype=np.uint8)
            np.savez(da3_dir / "prediction.npz", depth=depth, intrinsics=intrinsics,
                     extrinsics=extrinsics, processed_images=processed_images)
            (da3_dir / "run.json").write_text('{"synthetic":true}\n')
            proposal_masks = []
            for i in range(2):
                mask = np.zeros((64, 80), dtype=bool)
                shift = round(70 * (0.3 if i else 0.0) / (3.0 - (0.2 if i else 0.0)))
                mask[17:31, 32 - shift:47 - shift] = True
                proposal_masks.append(mask)
                np.savez(proposals_dir / f"frame-{i:02d}.npz", masks=mask[None],
                         scores=np.array([0.95]), points_xy=np.array([[39., 24.]]))
            manifest = {"source_frame_order": [{"file": f"rgb-{i}.png", "sha256": "b" * 64}
                                      for i in range(2)],
                        "frames": [{"source_file": f"rgb-{i}.png",
                                     "source_sha256": "b" * 64, "file": f"frame-{i:02d}.npz",
                                     "sha256": "a" * 64} for i in range(2)]}
            (proposals_dir / "manifest.json").write_text(json.dumps(manifest))
            for i in range(2):
                Image.fromarray(processed_images[i]).save(rgb_dir / f"rgb-{i}.png")
            (rgb_dir / "manifest.json").write_text(json.dumps({"frames": [
                {"file": f"rgb-{i}.png", "sha256": "b" * 64} for i in range(2)]}))
            members = [{"frame_index": i, "proposal_index": 0,
                        "mask_sha256": association.mask_sha(np.roll(proposal_masks[i], 1, axis=1))}
                       for i in range(2)]
            selected = {"members": members, "independent_view_support": 2}
            artifact = {"schema": association.SCHEMA, "status": "associated", "selected": selected,
                        "frames": [{}, {}]}
            (assoc_dir / "association.json").write_text(json.dumps(artifact))
            fake_obs = {"input": {"frames": [{"file": f"rgb-{i}.png", "sha256": "b" * 64}
                                               for i in range(2)]}}
            with patch.object(association, "check", return_value={"passed": True}), \
                 patch("experiments.indoor_static.da3_observation.check",
                       return_value={"parameters": {"process_res": 504}}), \
                 patch("experiments.indoor_objects.multiview_proposals", create=True):
                # The actual data binding only needs deterministic preprocessing,
                # proposal arrays, and the authenticated selected membership.
                from experiments.indoor_objects import da3_mask_proxy
                with patch.object(da3_mask_proxy, "preprocess_rgb",
                                  side_effect=lambda rgb, _: (rgb, (80, 64), (80, 64))), \
                     patch.object(da3_mask_proxy, "align_mask", side_effect=lambda mask, *_: np.roll(mask, 1, axis=1)):
                    aligned, provenance = _association_mask_binding(
                        assoc_dir, proposals_dir, rgb_dir, da3_dir, fake_obs)
                    self.assertEqual(aligned.shape, (2, 64, 80))
                    self.assertEqual(int(aligned.sum()), 2 * 14 * 15)
                    self.assertEqual(len(provenance["selected_members"]), 2)
                    scene = build(da3_dir / "prediction.npz", root / "scene",
                                  exclude_aligned_mask=aligned, exclusion_provenance=provenance)
                    baseline = build(da3_dir / "prediction.npz", root / "baseline")
                    self.assertLess(scene["static_geometry"]["observed_occupancy_voxel_count"],
                                    baseline["static_geometry"]["observed_occupancy_voxel_count"])
                    self.assertEqual(len(scene["object_mask_exclusion"]["selected_members"]), 2)
                    members[0]["mask_sha256"] = "0" * 64
                    artifact["selected"] = selected
                    (assoc_dir / "association.json").write_text(json.dumps(artifact))
                    with self.assertRaisesRegex(ValueError, "mask hash differs"):
                        _association_mask_binding(assoc_dir, proposals_dir, rgb_dir, da3_dir, fake_obs)
        finally:
            context.close()

    def test_single_and_multiview_exclusion_modes_are_mutually_exclusive(self):
        context = _prediction()
        path, temp = next(context)
        try:
            observation = Path(temp) / "observation"
            observation.mkdir()
            shutil.copyfile(path, observation / "prediction.npz")
            (observation / "run.json").write_text('{"status":"complete"}\n')
            with patch(f"{OBSERVATION_MODULE}.check", create=True):
                with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                    run_scene(observation, Path(temp) / "both", object_run=Path("object"),
                              association_run=Path("association"), proposal_run=Path("proposals"),
                              rgb_source=Path("rgb"))
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
