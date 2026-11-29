"""Saved scene support contract across reconstruction and physics adapters."""
import unittest
import numpy as np
from scene_support import classify_support, fitted_footprint_cells


class SupportContractTest(unittest.TestCase):
    def test_fitted_footprint_reaches_occluded_body_end(self):
        footprint = fitted_footprint_cells((12, 12), .5, -2.75,
                                           (0.0, 2.0), (1.0, 3.0), 0.0)
        self.assertTrue(footprint[1, 5])
        self.assertTrue(footprint[7, 5])
        self.assertFalse(footprint[0, 5])

    def test_fitted_body_can_complete_support_behind_visible_edge(self):
        observed = np.zeros((20, 40), bool)
        observed[5, 17:24] = True
        fitted = fitted_footprint_cells((20, 40), .5, -9.75,
                                        (0.0, 4.5), (2.0, 4.6), 0.0)
        codes, traversable, _ = classify_support(
            observed, fitted, np.ones_like(observed),
            np.full(observed.shape, 1.0), 1.0)
        self.assertEqual(codes[4, 20], 2)
        self.assertTrue(traversable[4, 20])

    def test_large_subject_footprint_has_no_interior_collision_hole(self):
        observed=np.zeros((15,15),bool)
        observed[2:13,2:13]=True
        occluded=np.zeros((15,15),bool)
        occluded[4:11,4:11]=True
        observed[occluded]=False
        codes,traversable,_=classify_support(observed,occluded,np.ones((15,15),bool),
                                             np.full((15,15),2.0),2.0)
        self.assertTrue(np.all(codes[occluded]==2))
        self.assertTrue(np.all(traversable[occluded]))

    def test_occlusion_without_visible_support_stays_unknown(self):
        observed=np.zeros((9,9),bool)
        occluded=np.zeros((9,9),bool)
        occluded[3:6,3:6]=True
        codes,traversable,_=classify_support(observed,occluded,np.ones((9,9),bool),
                                             np.full((9,9),2.0),2.0)
        self.assertFalse(np.any(codes[occluded]))
        self.assertFalse(np.any(traversable[occluded]))

    def test_unknown_is_not_traversable_and_occlusion_is_distinct(self):
        observed=np.zeros((7,7),bool)
        observed[2:5,2:5]=True
        occluded=np.zeros((7,7),bool)
        occluded[3,3]=True
        observed[3,3]=False
        possible=np.ones((7,7),bool)
        z=np.full((7,7),2.0)
        z[2,2]=2.2
        provenance, traversable, heights=classify_support(observed,occluded,possible,z,2.0)
        self.assertEqual(provenance[3,3],2)  # interpolated
        self.assertEqual(provenance[0,0],0)  # unknown
        self.assertFalse(traversable[0,0])
        self.assertTrue(traversable[3,3])
        self.assertGreater(heights[2,2],heights[2,3])


if __name__=='__main__': unittest.main()

class SupportHeightTest(unittest.TestCase):
    def test_isolated_depth_spike_is_removed_without_flattening_slope(self):
        from scene_support import regularize_support_heights
        y,x=np.indices((7,7))
        heights=1+.01*x+.02*y
        heights[3,3]+=.05
        observed=np.ones((7,7),bool)
        result=regularize_support_heights(heights,observed)
        self.assertAlmostEqual(result[3,3],1.09,places=2)
        self.assertAlmostEqual(result[1,1],1.03,places=3)
        self.assertAlmostEqual(result[5,5],1.15,places=3)
