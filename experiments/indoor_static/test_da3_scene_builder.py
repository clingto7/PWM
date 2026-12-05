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


def _prediction():
    height, width = 64, 80
    fx = fy = 70.0
    cx, cy = width / 2, height / 2
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    # Camera is at y=1.6 m and looks along +z. Pixels below the horizon hit the
    # floor. A measured vertical panel at z=3 m occupies a small image patch.
    xray = (cols - cx) / fx
    yray = -(rows - cy) / fy
    with np.errstate(divide="ignore", invalid="ignore"):
        floor_depth = 1.6 / -yray
    depth = np.where(yray < -0.02, floor_depth, 8.0)
    depth = np.where(np.isfinite(depth), depth, 8.0)
    panel = (rows >= 17) & (rows <= 30) & (cols >= 32) & (cols <= 46)
    depth[panel] = 3.0
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "prediction.npz"
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)[None]
        pose = np.eye(4)[None]
        np.savez(path, depth=depth[None].astype(float), intrinsics=k, extrinsics=pose)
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
