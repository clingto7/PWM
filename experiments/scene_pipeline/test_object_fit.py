import json
import unittest

import numpy as np

from experiments.scene_pipeline.object_fit import (
    FitLimits, Mesh, compare_depth, evaluate_object_meshes, fit_original_view,
    place_like_reference, raster_depth, scaled_view_evidence, select_lowpoly,
)


def cube() -> Mesh:
    vertices = np.array([
        [-.5, -.5, 2.5], [.5, -.5, 2.5], [.5, .5, 2.5], [-.5, .5, 2.5],
        [-.5, -.5, 3.5], [.5, -.5, 3.5], [.5, .5, 3.5], [-.5, .5, 3.5],
    ])
    faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7],
        [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2],
    ])
    return Mesh(vertices, faces)


class ObjectFitTests(unittest.TestCase):
    def setUp(self):
        self.mesh = cube()
        self.k = np.array([[60., 0, 32], [0, 60., 32], [0, 0, 1.]])

    def test_rendered_metric_depth_and_original_view_fit(self):
        rendered = raster_depth(self.mesh, self.k, (64, 64))
        self.assertGreater(np.count_nonzero(np.isfinite(rendered)), 100)
        self.assertAlmostEqual(np.nanmin(rendered), 2.5)
        result = fit_original_view(self.mesh, [1, 1, 1], [0, 0, 3], self.k,
                                   np.isfinite(rendered), rendered,
                                   np.array([0, 1, 0, .5]), [0, .1, 30, 90])
        self.assertEqual(result["best"]["yaw_deg"], 0)
        self.assertGreater(result["best"]["silhouette_iou"], .99)
        self.assertFalse(result["orientation_verified"])
        self.assertAlmostEqual(result["best"]["support_gap_m"], 0)

    def test_symmetric_shape_abstains_on_orientation(self):
        rendered = raster_depth(self.mesh, self.k, (64, 64))
        limits = FitLimits(.9, .9, .05, .01, .01, 100)
        result = fit_original_view(self.mesh, [1, 1, 1], [0, 0, 3], self.k,
                                   np.isfinite(rendered), rendered,
                                   np.array([0, 1, 0, .5]), [0, 90], limits=limits)
        self.assertEqual(result["status"], "candidate")
        self.assertFalse(result["orientation_verified"])

    def test_selects_lightest_unchanged_shape_and_rejects_missing_front(self):
        raw = Mesh(self.mesh.vertices, np.vstack((self.mesh.faces, self.mesh.faces[:2])))
        changed = Mesh(self.mesh.vertices, self.mesh.faces[2:])
        result = select_lowpoly(raw, [changed, self.mesh, raw], self.k, (64, 64),
                                silhouette_iou_min=.98, edge_f1_min=.95,
                                depth_mae_max_m=.02)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_index"], 1)
        self.assertFalse(result["trials"][0]["passed"])
        self.assertEqual([trial["yaw_offset_deg"] for trial in result["trials"][1]["views"]],
                         [0, -20, 20])

    def test_fails_without_quality_preserving_candidate(self):
        changed = Mesh(self.mesh.vertices, self.mesh.faces[2:])
        result = select_lowpoly(self.mesh, [changed], self.k, (64, 64),
                                silhouette_iou_min=.99, edge_f1_min=.99,
                                depth_mae_max_m=.001)
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["selected_index"])

    def test_nonoverlap_is_finite_json_failure(self):
        rendered = raster_depth(self.mesh, self.k, (64, 64))
        metrics = compare_depth(rendered, np.full_like(rendered, np.inf))
        self.assertIsNone(metrics["depth_mae_m"])
        json.dumps(metrics, allow_nan=False)
        with self.assertRaises(ValueError):
            FitLimits(float("nan"), .9, .1, .1, .1, 10)
        with self.assertRaises(ValueError):
            fit_original_view(self.mesh, [1, 1, 1], [0, 0, 3], self.k,
                              np.isfinite(rendered), rendered,
                              np.array([0, 1, 0, .5]), [0, 360])
        failed = fit_original_view(self.mesh, [1, 1, 1], [0, 0, -3], self.k,
                                   np.isfinite(rendered), rendered,
                                   np.array([0, 1, 0, .5]), [0, 90],
                                   limits=FitLimits(.9, .9, .05, .01, .01, 100))
        self.assertEqual(failed["status"], "candidate")
        self.assertIsNone(failed["best"]["score"])
        self.assertEqual(failed["yaw_score_margin"], 0)
        json.dumps(failed, allow_nan=False)

    def test_depth_scale_and_intrinsics_resize_stay_aligned(self):
        mask = np.ones((64, 64), dtype=bool)
        depth = np.full((64, 64), 2.5)
        aligned, scaled_depth, k = scaled_view_evidence(mask, depth, self.k, 1.2,
                                                         max_width=32)
        self.assertEqual(aligned.shape, (32, 32))
        self.assertAlmostEqual(scaled_depth[15, 15], 3.0)
        self.assertAlmostEqual(k[0, 0], 30)
        self.assertAlmostEqual(k[0, 2], 16)
        with self.assertRaises(ValueError):
            scaled_view_evidence(mask, depth, self.k, 0)

    def test_decimated_candidate_uses_raw_metric_transform(self):
        enlarged = Mesh(self.mesh.vertices * [1.5, 1, 1], self.mesh.faces)
        placed = place_like_reference(enlarged, self.mesh, [1, 1, 1], [0, 0, 3], 0)
        self.assertAlmostEqual(np.ptp(placed.vertices[:, 0]), 1.5)
        rendered = raster_depth(self.mesh, self.k, (64, 64))
        raw = Mesh(self.mesh.vertices, np.vstack((self.mesh.faces, self.mesh.faces[:2])))
        limits = FitLimits(.9, .9, .05, .01, 0, 100)
        result = evaluate_object_meshes(
            raw, [enlarged, self.mesh], [1, 1, 1], [0, 0, 3], self.k,
            np.isfinite(rendered), rendered, [0, 1, 0, .5], [0, .1],
            fit_limits=limits,
            simplification_limits={"silhouette_iou_min": .98,
                                   "edge_f1_min": .95, "depth_mae_max_m": .02})
        self.assertEqual(result["status"], "shape_verified")
        self.assertEqual(result["selected_index"], 1)
        uncalibrated = evaluate_object_meshes(
            raw, [self.mesh], [1, 1, 1], [0, 0, 3], self.k,
            np.isfinite(rendered), rendered, [0, 1, 0, .5], [0, .1],
            fit_limits=None, simplification_limits=None)
        self.assertEqual(uncalibrated["status"], "candidate")
        self.assertIsNone(uncalibrated["selected_index"])


if __name__ == "__main__":
    unittest.main()
