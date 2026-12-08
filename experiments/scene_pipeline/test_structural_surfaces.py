import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.scene_pipeline.structural_surfaces import (
    check_surfaces, run_checked_completion, visible_surfaces, write_surfaces,
)
from experiments.scene_pipeline.contracts import sha256


class StructuralSurfaceTests(unittest.TestCase):
    def test_floor_and_wall_from_metric_depth(self):
        height = width = 80
        fy = fx = 100.0
        cy = 25.0
        k = np.array([[fx, 0, 40], [0, fy, cy], [0, 0, 1]])
        depth = np.full((height, width), 3.0)
        floor = np.zeros_like(depth, dtype=bool)
        for row in range(55, height):
            depth[row] = 1.6 * fy / (row - cy)
            floor[row] = True
        vertices, faces, coverage = visible_surfaces(
            depth, k, floor, np.zeros_like(floor), max_depth_jump_m=0.25)
        self.assertEqual(vertices.shape, (height * width, 3))
        self.assertGreater(len(faces["floor"]), 100)
        self.assertGreater(len(faces["wall"]), 100)
        self.assertEqual(len(faces["ceiling"]), 0)
        self.assertTrue(np.all(coverage[56:] != 0))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "surfaces"
            write_surfaces(output, vertices, faces, coverage, observation_sha256="a" * 64)
            self.assertIn("floor", check_surfaces(output)["surfaces"])
            (output / "wall_observed.obj").write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                check_surfaces(output)

    def test_excluded_object_and_depth_edge_remain_unknown(self):
        depth = np.full((12, 12), 3.0)
        depth[:, 6:] = 5.0
        k = np.array([[30, 0, 6], [0, 30, 6], [0, 0, 1]])
        excluded = np.zeros_like(depth, dtype=bool)
        excluded[4:8, 2:5] = True
        vertices, faces, coverage = visible_surfaces(depth, k, np.zeros_like(excluded), excluded)
        self.assertGreater(len(faces["wall"]), 0)
        self.assertTrue(np.all(coverage[4:8, 2:5] == 0))
        self.assertTrue(all(np.ptp(vertices[triangle, 2]) == 0 for triangle in faces["wall"]))

    def test_write_only_supported_surfaces(self):
        depth = np.full((8, 8), 3.0)
        k = np.array([[30, 0, 4], [0, 30, 4], [0, 0, 1]])
        floor = np.zeros_like(depth, dtype=bool)
        vertices, faces, coverage = visible_surfaces(depth, k, floor, floor)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "surfaces"
            result = write_surfaces(output, vertices, faces, coverage,
                                    observation_sha256="a" * 64)
            self.assertEqual(set(result["surfaces"]), {"wall"})
            self.assertFalse((output / "ceiling_observed.obj").exists())
            self.assertEqual(json.loads((output / "surfaces.json").read_text())["coverage"]["shape_hw"], [8, 8])
            with self.assertRaisesRegex(ValueError, "requires observed floor"):
                check_surfaces(output)

    def test_checked_completion_supplies_object_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            da3, completion = root / "da3", root / "completion"
            (da3 / "inputs").mkdir(parents=True)
            completion.mkdir()
            height = width = 80
            depth = np.full((height, width), 3.0)
            for row in range(55, height):
                depth[row] = 160.0 / (row - 25)
            k = np.array([[100.0, 0, 40], [0, 100.0, 25], [0, 0, 1]])
            np.savez(da3 / "prediction.npz", depth=depth[None],
                     intrinsics=k[None], extrinsics=np.eye(4)[None])
            rgb_path = da3 / "inputs/frame.png"
            Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)).save(rgb_path)
            (da3 / "run.json").write_text("{}")
            mask = np.zeros((1, height, width), dtype=bool)
            mask[0, 20:30, 20:30] = True
            proposals = root / "proposals.npz"
            np.savez(proposals, masks=mask)
            (completion / "run.json").write_text(json.dumps({"inputs": {
                "da3_dir": str(da3), "sam_proposals_path": str(proposals),
                "sam_proposals_sha256": sha256(proposals)}}))
            (completion / "scene.json").write_text(json.dumps({
                "object_mask_exclusion": {"sam_indices": [0]}}))
            floor_pixels = [[x, y] for y in range(55, height) for x in range(width)]
            support = SimpleNamespace(scale=1.0, frames=[{"observed_pixel_xy": floor_pixels}])
            observation = {"input": {"frames": [{"file": "frame.png", "sha256": sha256(rgb_path)}]},
                           "parameters": {"process_res": 504}}
            with patch("experiments.indoor_static.da3_observation.check", return_value=observation), \
                 patch("experiments.indoor_static.da3_single_completion.check", return_value={"passed": True}), \
                 patch("experiments.indoor_objects.da3_mask_proxy.preprocess_rgb",
                       return_value=(np.zeros((height, width, 3), dtype=np.uint8),
                                     (width, height), (width, height))), \
                 patch("experiments.indoor_objects.da3_mask_proxy.align_mask", side_effect=lambda mask, *_: mask), \
                 patch("experiments.indoor_static.da3_floor_support.fit_floor_support", return_value=support):
                result = run_checked_completion(da3, completion, root / "surfaces")
            self.assertEqual(result["lineage"]["selected_sam_indices"], [0])
            self.assertGreater(result["surfaces"]["floor"]["triangles"], 100)
            self.assertTrue(np.all(np.load(root / "surfaces/coverage.npy")[20:30, 20:30] == 0))


if __name__ == "__main__":
    unittest.main()
