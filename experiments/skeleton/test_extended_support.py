"""Behavioral checks for the experimental measured-support extension."""
import unittest

import numpy as np

from extended_support import extend_measured_support
from support_trial import connected_mesh_quads


class ExtendedSupportTest(unittest.TestCase):
    def test_connected_slope_extends_collision_evidence_beyond_core(self):
        # A ramp leaves a single global plane's narrow inlier band, yet each
        # one-meter step is shallow and directly observed.
        rows = np.repeat(np.arange(1, 16), 4)
        x = np.tile(np.array([-.04, -.01, .01, .04]), 15)
        y = rows.astype(float)
        z = .06 * y + np.tile([-.01, 0, 0, .01], 15)
        core = rows <= 3
        observed, heights, diagnostics = extend_measured_support(
            x, y, z, np.ones(len(y), bool), core,
            radius_m=20, cell_m=1, min_points=3)
        center = observed.shape[1] // 2
        self.assertTrue(np.all(observed[1:16, center]))
        self.assertAlmostEqual(heights[15, center], .9, places=2)
        self.assertGreater(diagnostics['promoted_cells'], 10)

    def test_missing_ground_and_raised_object_stop_promotion(self):
        rows = np.repeat(np.array([1, 2, 3, 4, 6, 7, 8]), 4)
        x = np.tile(np.array([-.04, -.01, .01, .04]), 7)
        y = rows.astype(float)
        z = np.where(rows == 4, 1.0, 0.0)
        core = rows <= 2
        observed, _, _ = extend_measured_support(
            x, y, z, np.ones(len(y), bool), core,
            radius_m=12, cell_m=1, min_points=3)
        center = observed.shape[1] // 2
        self.assertTrue(observed[3, center])
        self.assertFalse(observed[4, center])  # raised obstacle
        self.assertFalse(observed[6, center])  # no bridge across unknown row

    def test_depth_spread_rejects_mixed_surface_cell(self):
        rows = np.repeat(np.arange(1, 5), 4)
        x = np.tile(np.array([-.04, -.01, .01, .04]), 4)
        y = rows.astype(float)
        z = np.zeros(len(y))
        z[8:12] = [0, 0, 1, 1]
        observed, _, diagnostics = extend_measured_support(
            x, y, z, np.ones(len(y), bool), rows <= 2,
            radius_m=10, cell_m=1, min_points=3)
        center = observed.shape[1] // 2
        self.assertFalse(observed[3, center])
        self.assertFalse(observed[4, center])
        self.assertGreater(diagnostics['disconnected_or_steep_cells'], 0)

    def test_subject_anchor_drops_other_measured_islands(self):
        rows = np.repeat(np.array([1, 2, 3, 8, 9, 10]), 4)
        x = np.tile(np.array([-.04, -.01, .01, .04]), 6)
        observed, _, diagnostics = extend_measured_support(
            x, rows.astype(float), np.zeros(len(rows)),
            np.ones(len(rows), bool), (rows == 1) | (rows == 8),
            radius_m=12, cell_m=1, min_points=3, anchor_xy=(0, 1))
        center = observed.shape[1] // 2
        self.assertTrue(observed[3, center])
        self.assertFalse(observed[8, center])
        self.assertEqual(diagnostics['dropped_island_cells'], 3)

    def test_mesh_gate_requires_four_corners_and_shallow_edges(self):
        support = np.ones((5, 5), bool)
        heights = np.zeros((5, 5))
        heights[3:, :] = .4
        quads = connected_mesh_quads(support, .5, -1, (0, .5), heights, .18)
        self.assertTrue(quads[1, 2])
        self.assertFalse(quads[2, 2])
        self.assertFalse(quads[3, 2])


if __name__ == '__main__':
    unittest.main()
