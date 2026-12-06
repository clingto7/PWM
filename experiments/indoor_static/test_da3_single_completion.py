import unittest

import numpy as np

from experiments.indoor_static.da3_single_completion import infer_floor_cells, select_object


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


if __name__ == "__main__":
    unittest.main()
