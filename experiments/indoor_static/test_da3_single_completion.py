import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.indoor_static.da3_single_completion import (
    combine_obj, complete_box_depth, infer_floor_cells,
    infer_occluded_floor_cells, discover_objects)


class SingleCompletionTest(unittest.TestCase):
    def test_discovers_all_gray_objects_and_rejects_wall_without_floor_contact(self):
        rgb = np.full((60, 80, 3), 100, dtype=np.uint8)
        masks = np.zeros((4, 60, 80), dtype=bool)
        masks[0, 12:45, 0:10] = True    # wall patch, no floor contact
        masks[1, 35:60, 20:35] = True  # first gray object, image-edge crop
        masks[2, 36:60, 20:35] = True  # duplicate instance proposal
        masks[3, 30:50, 50:65] = True  # second gray object
        prediction = SimpleNamespace(depth=np.zeros((1,60,80)),
            intrinsics=np.eye(3)[None],extrinsics=np.eye(4)[None])
        support = SimpleNamespace(plane=np.array([0,1,0,1.6]),scale=1.0)
        def proxy(mask, *args, **kwargs):
            return {"floor_support_fraction":0 if mask[:, :10].any() else .1,
                    "dimensions_m": [1, 1, 1]}
        with patch("experiments.indoor_static.da3_single_completion.da3_floor_support.fit_floor_support",return_value=support), \
             patch("experiments.indoor_static.da3_single_completion.da3_mask_proxy.preprocess_rgb",return_value=(rgb,(80,60),(80,60))), \
             patch("experiments.indoor_static.da3_single_completion.da3_mask_proxy.align_mask",side_effect=lambda mask,*_:mask), \
             patch("experiments.indoor_static.da3_single_completion.da3_mask_proxy._proxy",side_effect=proxy):
            selected = discover_objects(rgb,masks,np.array([.99,.9,.95,.9]),prediction,80)
        self.assertEqual([item["index"] for item in selected],[1,3])
        self.assertEqual(selected[0]["truncated_edges"],["bottom"])

    def test_tall_narrow_wall_fragment_is_not_a_movable_object(self):
        rgb = np.zeros((60, 80, 3), dtype=np.uint8)
        masks = np.zeros((2, 60, 80), dtype=bool)
        masks[0, 10:50, 5:15] = True
        masks[1, 30:55, 35:55] = True
        prediction = SimpleNamespace(depth=np.zeros((1, 60, 80)),
            intrinsics=np.eye(3)[None], extrinsics=np.eye(4)[None])
        support = SimpleNamespace(plane=np.array([0, 1, 0, 1.6]), scale=1.0)
        def proxy(mask, *args, **kwargs):
            return {"floor_support_fraction": .1,
                    "dimensions_m": [1.0, 3.7, 1.4] if mask[:, 5:15].any()
                                    else [1.6, .85, 1.8]}
        with patch("experiments.indoor_static.da3_single_completion.da3_floor_support.fit_floor_support", return_value=support), \
             patch("experiments.indoor_static.da3_single_completion.da3_mask_proxy.preprocess_rgb", return_value=(rgb, (80, 60), (80, 60))), \
             patch("experiments.indoor_static.da3_single_completion.da3_mask_proxy.align_mask", side_effect=lambda mask, *_: mask), \
             patch("experiments.indoor_static.da3_single_completion.da3_mask_proxy._proxy", side_effect=proxy):
            selected = discover_objects(rgb, masks, np.array([.97, .98]), prediction, 80)
        self.assertEqual([item["index"] for item in selected], [1])

    def test_floor_bridge_supports_camera_and_stops_before_far_room(self):
        observed = {(x, z) for x in range(-20, 21) for z in range(36, 44)}
        inferred, detail = infer_floor_cells(observed, set())
        self.assertIn((0, 0), inferred)
        self.assertIn((0, 20), inferred)
        self.assertNotIn((0, 60), inferred)
        self.assertEqual(detail["nearest_observed_floor_m"], 3.6)
        with self.assertRaisesRegex(ValueError, "bounded bridge distance"):
            infer_floor_cells({(x, 60) for x in range(-20, 21)}, set())

    def test_hidden_box_depth_prior_keeps_visible_front(self):
        measured = {"dimensions_m":[.8,.7,.3],"center_world_m":[0,-1.2,3.6]}
        completed = complete_box_depth(measured,{(x,z) for x in range(-5,5) for z in range(30,45)},set(),.1)
        self.assertAlmostEqual(completed["dimensions_m"][2],.7)
        self.assertAlmostEqual(completed["center_world_m"][2]-.7/2,3.6-.3/2)
        self.assertEqual(completed["footprint_floor_coverage"],1)
        self.assertEqual(completed["shape_completion"]["certainty"],"prior_not_observed")

    def test_combined_mesh_keeps_separate_object_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("floor", "object"):
                (root/f"{name}.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            combine_obj(root/"combined.obj",[("floor",root/"floor.obj"),("object",root/"object.obj")])
            result = (root/"combined.obj").read_text()
            self.assertIn("g object\n",result)
            self.assertIn("f 4 5 6\n",result)

    def test_object_shadow_fills_only_bracketed_floor_before_static_wall(self):
        observed = {(x,z) for z in range(40,81) for x in (-10,10)}
        proxy = {"center_world_m":[0,-1,3.8],"dimensions_m":[.8,.7,.7]}
        filled, detail = infer_occluded_floor_cells(observed,set(),{(0,60)},proxy)
        self.assertIn((0,50),filled)
        self.assertNotIn((0,60),filled)
        self.assertNotIn((0,70),filled)
        self.assertEqual(detail["stopped_by_static_wall_m"],6.0)
        one_side, _ = infer_occluded_floor_cells({(-10,z) for z in range(40,81)},set(),set(),proxy)
        self.assertFalse(one_side)


if __name__ == "__main__":
    unittest.main()
