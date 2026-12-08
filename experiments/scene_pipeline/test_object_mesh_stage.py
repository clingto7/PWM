import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.scene_pipeline import object_mesh_stage as stage
from experiments.scene_pipeline.object_fit import Mesh
from experiments.scene_pipeline.contracts import sha256


class ObjectMeshStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = Mesh(np.array([
            [-.5, -.5, 2.5], [.5, -.5, 2.5], [.5, .5, 2.5], [-.5, .5, 2.5],
            [-.5, -.5, 3.5], [.5, -.5, 3.5], [.5, .5, 3.5], [-.5, .5, 3.5],
        ]), np.array([
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2],
        ]))
        self.k = np.array([[60., 0, 16], [0, 60., 16], [0, 0, 1.]])
        self.proxy = {"dimensions_m": [1, 1, 1], "center_world_m": [0, 0, 3],
                      "floor_support_fraction": .2, "footprint_floor_coverage": 1,
                      "static_clearance": True, "depth_samples": 100}

    def test_tiers_and_calibration_profile(self):
        self.assertEqual(stage._tiers(12000), [6000, 3000, 1500])
        profile = self.root / "profile.json"
        profile.write_text(json.dumps({
            "schema": stage.PROFILE_SCHEMA,
            "development_observation_sha256": ["a" * 64],
            "fit_limits": {"silhouette_iou_min": .8, "edge_f1_min": .8,
                           "depth_mae_max_m": .2, "support_gap_abs_max_m": .1,
                           "yaw_margin_min": .02, "overlap_pixels_min": 50},
            "simplification_limits": {"silhouette_iou_min": .95,
                                      "edge_f1_min": .9, "depth_mae_max_m": .05},
        }))
        limits, simplification, digest = stage._profile(profile)
        self.assertEqual(limits.yaw_margin_min, .02)
        self.assertEqual(simplification["depth_mae_max_m"], .05)
        self.assertEqual(len(digest), 64)

    def test_candidate_uses_aligned_scaled_depth_and_preserves_uncalibrated_state(self):
        source = self.root / "source.png"
        Image.new("RGB", (32, 32), (40, 50, 60)).save(source)

        def fake_provider(rgba, raw, weights):
            Path(raw).write_bytes(b"mock glb")
            return {"model_revision": "fixture"}

        def fake_decimate(path, target):
            return {"faces_after": target}

        def inspect_fit(raw, candidates, dimensions, center, k, mask, depth,
                        plane, yaw, *, fit_limits, simplification_limits):
            self.assertEqual(mask.shape, (32, 32))
            self.assertEqual(mask.sum(), 100)
            self.assertAlmostEqual(float(depth[mask].mean()), 3.0)
            self.assertIsNone(fit_limits)
            self.assertIsNone(simplification_limits)
            return {"status": "candidate", "failure_reason": "uncalibrated"}

        aligned = np.zeros((32, 32), dtype=bool)
        aligned[10:20, 10:20] = True
        with patch.object(stage.skeleton_mesh_bridge, "prepare_rgba",
                          return_value=(Image.new("RGBA", (32, 32)), {"box": [0, 0, 32, 32]})), \
             patch.object(stage, "_mesh", return_value=self.raw), \
             patch.object(stage.object_physics, "decimate_visual_glb", side_effect=fake_decimate), \
             patch.object(stage, "evaluate_object_meshes", side_effect=inspect_fit):
            result = stage._candidate(
                self.root / "object_000", rgb=source, mask=np.ones((32, 32), dtype=bool),
                aligned_mask=aligned, entry={"object_id": "object_000"}, proxy=self.proxy,
                floor_plane=np.array([0, 1, 0, .5]),
                optical_depth=np.full((32, 32), 2.), intrinsics=self.k, scale=1.5,
                weights=self.root, fit_limits=None, simplification_limits=None,
                provider=fake_provider)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["failure_reason"], "uncalibrated")
        self.assertGreaterEqual(len(result["tiers"]), 2)
        self.assertIn("decimation", result["timing_s"])
        fitted = {"status": "shape_verified", "failure_reason": None,
                  "selected_index": 0,
                  "fit": {"best": {"yaw_deg": 0}},
                  "lowpoly": {"status": "selected"}}
        with patch.object(stage.skeleton_mesh_bridge, "prepare_rgba",
                          return_value=(Image.new("RGBA", (32, 32)), {})), \
             patch.object(stage, "_mesh", return_value=self.raw), \
             patch.object(stage.object_physics, "decimate_visual_glb", side_effect=fake_decimate), \
             patch.object(stage, "evaluate_object_meshes", return_value=fitted):
            fixture = stage._candidate(
                self.root / "fixture", rgb=source, mask=np.ones((32, 32), dtype=bool),
                aligned_mask=aligned, entry={"object_id": "object_000"}, proxy=self.proxy,
                floor_plane=np.array([0, 1, 0, .5]),
                optical_depth=np.full((32, 32), 2.), intrinsics=self.k, scale=1.5,
                weights=self.root, fit_limits=None, simplification_limits=None,
                provider=fake_provider)
        self.assertEqual(fixture["status"], "candidate")
        self.assertIn("fixture", fixture["failure_reason"])

    def test_stage_binds_candidate_report_to_checked_sources(self):
        da3 = self.root / "da3"
        completion = self.root / "completion"
        (da3 / "inputs").mkdir(parents=True)
        (completion / "objects").mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(da3 / "inputs/frame.png")
        (da3 / "run.json").write_text(json.dumps({
            "input": {"frames": [{"file": "frame.png"}]}}))
        (da3 / "prediction.npz").write_bytes(b"checked prediction fixture")
        proposals = self.root / "proposals.npz"
        np.savez_compressed(proposals, masks=np.ones((1, 32, 32), dtype=bool),
                            scores=np.array([.95]))
        (completion / "run.json").write_text(json.dumps({
            "inputs": {"sam_proposals_sha256": sha256(proposals)}}))
        (completion / "scene.json").write_text(json.dumps({
            "floor": {"plane": [0, 1, 0, .5]},
            "source": {"eye_height_calibration": {"depth_to_scene_scale": 1.5}}}))
        (completion / "objects.json").write_text(json.dumps({"objects": [{
            "object_id": "object_000", "record": "objects/object_000.json"}]}))
        (completion / "objects/object_000.json").write_text(json.dumps({
            "inference": {"sam_proposal_index": 0}, "proxy": self.proxy}))
        prediction = SimpleNamespace(depth=np.ones((1, 32, 32)),
                                     intrinsics=self.k[None])

        def fake_candidate(output, **kwargs):
            output.mkdir()
            self.assertEqual(kwargs["scale"], 1.5)
            return {"object_id": "object_000", "status": "candidate", "stage_status": "complete",
                    "failure_reason": "uncalibrated"}

        out = self.root / "stage"
        with patch.object(stage.da3_observation, "check"), \
             patch.object(stage.da3_single_completion, "check"), \
             patch.object(stage, "load_prediction", return_value=prediction), \
             patch.object(stage.da3_mask_proxy, "preprocess_rgb",
                          return_value=(None, (32, 32), (32, 32))), \
             patch.object(stage.da3_mask_proxy, "align_mask", side_effect=lambda mask, *_: mask), \
             patch.object(stage, "_candidate", side_effect=fake_candidate):
            result = stage.run(da3, completion, proposals, self.root, out,
                               provider=lambda *_: None)
        self.assertEqual(result["objects"][0]["status"], "candidate")
        with patch.object(stage.da3_observation, "check"), \
             patch.object(stage.da3_single_completion, "check"):
            self.assertEqual(stage.check(out)["schema"], stage.SCHEMA)
            (out / "object_000/report.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                stage.check(out)


if __name__ == "__main__":
    unittest.main()
