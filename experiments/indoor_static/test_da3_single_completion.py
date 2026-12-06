import unittest
import tempfile
from pathlib import Path

import numpy as np

from experiments.indoor_static.da3_single_completion import (
    combine_obj, complete_box_depth, infer_floor_cells,
    infer_occluded_floor_cells, select_object)


class SingleCompletionTest(unittest.TestCase):
    def test_selects_entire_boundary_cropped_object_over_face_and_gray_wall(self):
        rgb = np.full((60, 80, 3), 100, dtype=np.uint8)
        rgb[37:60, 30:50] = [130, 20, 20]
        masks = np.zeros((3, 60, 80), dtype=bool)
        masks[0, 37:44, 30:50] = True  # more vivid visible top
        masks[1, 37:60, 30:50] = True  # complete visible object, cropped below
        masks[2, 20:50, 5:18] = True   # high-score gray wall strip
        selected = select_object(rgb, masks, np.array([.9, .85, .99]))
        self.assertEqual(selected["index"], 1)
        self.assertEqual(selected["truncated_edges"], ["bottom"])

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
