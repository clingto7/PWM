"""Pure geometry and authenticated-artifact tests; OpenCV is lazy runtime input."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.indoor_static import room_video_floor_vo as vo


class FloorVOTest(unittest.TestCase):
    def test_loop_development_source_is_explicit_and_length_checked(self):
        for name, count in (('loop_dev', 517), ('loop_dev_v6', 519),
                            ('loop_dev_v7', 489)):
            with self.subTest(name=name):
                root = Path('/tmp') / name
                manifest = {'route': name, 'camera': {
                    'width': 320, 'height': 240, 'fov_degrees': 90}}
                images = [b''] * count
                frames = [{}] * count
                source = (root, manifest, root / 'rgb.mkv', images, frames)
                with patch.object(vo, 'read_source', return_value=source):
                    self.assertEqual(len(vo.authenticated_source(root)[3]), count)
                    with patch.object(vo, 'read_source', return_value=(*source[:3], images[:-1], frames[:-1])):
                        with self.assertRaises(ValueError):
                            vo.authenticated_source(root)
                    with patch.object(vo, 'read_source', return_value=(root, {**manifest, 'route': 'survey'},
                                                                       *source[2:])):
                        with self.assertRaises(ValueError):
                            vo.authenticated_source(root)

    def test_composition_uses_chronological_camera_steps(self):
        first = np.eye(3)
        first[0, 2] = -2
        turn = np.eye(3)
        turn[:2, :2] = [[0, -1], [1, 0]]
        chained = vo.compose_world_to_camera(first, turn)
        np.testing.assert_allclose(chained, turn @ first)
        self.assertFalse(np.allclose(chained, first @ turn))

    def test_quality_gate_and_floor_ray(self):
        pixels = np.array([[160, 200], [180, 200]])
        np.testing.assert_allclose(vo.ground_points(pixels), [[0, 3.2], [.4, 3.2]])
        x = np.array([[i / 10, j / 10] for i in range(8) for j in range(5)], float)
        y = x + [.1, -.02]
        affine = np.array([[1, 0, .1], [0, 1, -.02]])
        good = vo.assess_pair(affine, np.ones((40, 1)), x, y, 50)
        self.assertEqual(good['status'], 'fit')
        self.assertAlmostEqual(good['step_translation_m'], math.hypot(.1, -.02))
        scaled = np.array([[1.1, 0, .1], [0, 1.1, -.02]])
        scaled_fit = vo.assess_pair(scaled, np.ones(40), x,
                                    x @ scaled[:, :2].T + scaled[:, 2], 50)
        self.assertEqual(scaled_fit['status'], 'fit')
        self.assertLess(scaled_fit['median_inlier_residual_m'], 1e-10)
        self.assertGreater(scaled_fit['median_inlier_rigid_residual_m'], .01)
        bad = vo.assess_pair(affine, np.r_[np.ones(10), np.zeros(30)], x, y, 50)
        self.assertEqual(bad['reason'], 'insufficient_inliers')
        line = np.column_stack((np.linspace(0, 1, 40), np.zeros(40)))
        self.assertEqual(vo.assess_pair(affine, np.ones(40), line,
                                        line + [.1, -.02], 50)['reason'],
                         'degenerate_floor_geometry')
        self.assertEqual(vo.assess_pair(None, None, x[:5], y[:5], 5)['reason'],
                         'insufficient_tracks')

    def test_run_check_reauthenticates_and_recomputes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'room_video'
            root.mkdir()
            (root / 'manifest.json').write_text('{}')
            video = root / 'rgb.mkv'
            video.write_bytes(b'fake authenticated in test through read_source mock')
            manifest = {'route': 'survey', 'camera': {
                'width': 320, 'height': 240, 'fov_degrees': 90}}
            images = [bytes(320 * 240 * 3)] * 302
            frames = [{'tic': i + 1, 'time_seconds': (i + 1) / 35,
                       'file': f'{i:04d}.ppm', 'rgb_sha256': 'a' * 64}
                      for i in range(302)]
            source = (root, manifest, video, images, frames)
            step = np.eye(3)
            step[0, 2] = -.1
            fit = {'status': 'fit', 'step_world_to_camera': step.tolist(),
                   'inlier_count': 100, 'tracked_count': 110}
            output = Path(temporary) / 'output'
            with patch.object(vo, 'read_source', return_value=source), patch.object(
                    vo, 'fit_pair', return_value=fit):
                self.assertEqual(vo.run(root, output)['fitted_edges'], 301)
                checked = vo.check(output)
                self.assertTrue(checked['passed'], checked)
                record = json.loads((output / 'artifact.json').read_text())
                self.assertAlmostEqual(record['edges'][-1]['camera_center_m'][0], 30.1)
                record['frames'][0]['source_rgb_sha256'] = 'b' * 64
                (output / 'artifact.json').write_text(json.dumps(record))
                (output / 'manifest.json').write_text(json.dumps({
                    'schema': vo.SCHEMA, 'outputs_sha256': {
                        'artifact.json': vo.sha(output / 'artifact.json')}}))
                self.assertFalse(vo.check(output)['passed'])

    def test_unresolved_edge_abstains_and_breaks_trajectory(self):
        frame = bytes(320 * 240 * 3)
        fitted = {'status': 'fit', 'step_world_to_camera': np.eye(3).tolist()}
        failed = {'status': 'abstained', 'reason': 'insufficient_inliers'}
        with patch.object(vo, 'fit_pair', side_effect=[fitted, failed, fitted]):
            edges, outcome = vo.estimate_edges([frame] * 4)
        self.assertEqual(outcome, 'abstained_unresolved_edge')
        self.assertIsNotNone(edges[0]['camera_center_m'])
        self.assertIsNone(edges[1]['camera_center_m'])
        self.assertIsNone(edges[2]['camera_center_m'])


if __name__ == '__main__':
    unittest.main()
