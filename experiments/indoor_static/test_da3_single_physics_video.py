import unittest

from experiments.indoor_static.da3_single_physics_video import floor_spans, floor_y


class PhysicsGeometryTest(unittest.TestCase):
    def test_floor_spans_preserve_gaps_and_each_supported_cell(self):
        cells = {(0,2),(1,2),(3,2),(-1,3)}
        spans = list(floor_spans(cells))
        self.assertEqual(spans,[(0,1,2),(3,3,2),(-1,-1,3)])
        recovered = {(x,z) for a,b,z in spans for x in range(a,b+1)}
        self.assertEqual(recovered,cells)

    def test_floor_height_follows_reconstructed_plane(self):
        self.assertAlmostEqual(floor_y([0,1,0,1.6],2,5),-1.6)
        self.assertAlmostEqual(floor_y([.01,1,-.02,1.6],2,5),-1.52)


if __name__ == "__main__":
    unittest.main()
