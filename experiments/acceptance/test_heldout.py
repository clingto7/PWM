import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.acceptance.heldout import evaluate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HeldoutEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.capture = self.root / 'capture'
        (self.capture / 'diagnostics').mkdir(parents=True)
        (self.capture / 'observations' / 'held_out').mkdir(parents=True)
        self.wad = self.capture / 'diagnostics' / 'indoor.wad'
        self.wad.write_bytes(b'synthetic wad bytes')
        self.version = digest(self.wad)
        (self.root / 'anchor.ppm').write_bytes(b'anchor frame')
        held_dir = self.capture / 'observations' / 'held_out'
        (held_dir / 'h0.ppm').write_bytes(b'held frame 0')
        (held_dir / 'h1.ppm').write_bytes(b'held frame 1')
        self.engine = {'scene_sha256': self.version,
                       'routes': {'survey': [self.row(0, 0, 0), self.row(1, 0, 0)],
                                  'held_out': [self.row(0, -1, 0), self.row(1, 1, 0)]},
                       'evaluation_geometry': {'doorway': {'x': 0, 'y_min': -1, 'y_max': 1},
                                               'fixed_column': {'x': 40, 'y': -40}}}
        self.write(self.capture / 'diagnostics' / 'engine.json', self.engine)
        self.source = self.root / 'source.json'
        self.write(self.source, {'schema': 'pwm.rgb-observation.v1', 'scene_version': self.version,
                                 'route': 'decoded-video', 'frames': [{'file': 'anchor.ppm', 'tic': 0,
                                                                      'sha256': digest(self.root / 'anchor.ppm')}]})
        held_path = self.capture / 'observations' / 'held_out' / 'manifest.json'
        self.write(held_path, {'schema': 'pwm.rgb-observation.v1', 'scene_version': self.version,
                               'route': 'held_out', 'frames': [{'file': 'h0.ppm', 'tic': 0,
                                                               'sha256': digest(held_dir / 'h0.ppm')},
                                                               {'file': 'h1.ppm', 'tic': 1,
                                                                'sha256': digest(held_dir / 'h1.ppm')}]})
        self.scene = self.root / 'scene.json'
        poly = [[-2, -2], [3, -2], [3, 3], [-2, 3]]
        self.write(self.scene, {'evidence': {'anchor_view': 'anchor.ppm'},
                                'scale_prior': {'player_eye_height_m': 1.6},
                                'trusted_extent': {'polygon_xz_m': poly},
                                'static_collision': {'floor_polygon_xz_m': poly,
                                                     'wall_segments_m': [[[1, .9], [1, 1.1]]],
                                                     'floor_y_m': 0}})

    @staticmethod
    def row(tic, x, y):
        return {'tic': tic, 'x': x, 'y': y, 'z': 0, 'camera_z': 64,
                'camera_angle': 0, 'camera_x': x, 'camera_y': y}

    @staticmethod
    def write(path, obj):
        Path(path).write_text(json.dumps(obj))

    def tearDown(self):
        self.tmp.cleanup()

    def test_scores_valid_inputs_and_keeps_metrics(self):
        result = evaluate(self.scene, self.source, self.capture)
        self.assertTrue(result['valid'], result['errors'])
        self.assertEqual(result['evidence_counts']['held_out_route_samples'], 2)
        self.assertEqual(result['metrics']['supported_route_fraction'], 1.0)
        self.assertTrue(result['metrics']['fixed_column_in_trusted_extent'])
        self.assertTrue(result['metrics']['fixed_column_blocked_by_wall'])
        self.assertEqual(result['metrics']['doorway_sample_passability_fraction'], 1.0)
        self.assertEqual(result['evidence_counts']['held_out_doorway_crossings'], 1)
        self.assertIn('wad_sha256', result['hashes'])

    def test_requires_route_crossing_the_doorway(self):
        engine_path = self.capture / 'diagnostics' / 'engine.json'
        engine = json.loads(engine_path.read_text())
        engine['routes']['held_out'] = [self.row(0, -1, -3), self.row(1, 1, -3)]
        self.write(engine_path, engine)
        result = evaluate(self.scene, self.source, self.capture)
        self.assertFalse(result['valid'])
        self.assertIn('does not cross', result['errors'][0])

    def test_rejects_modified_held_out_frame(self):
        frame_path = self.capture / 'observations' / 'held_out' / 'h0.ppm'
        frame_path.write_bytes(b'changed held frame')
        result = evaluate(self.scene, self.source, self.capture)
        self.assertFalse(result['valid'])
        self.assertIn('frame hash mismatch', result['errors'][0])

    def test_rejects_mismatched_scene_version(self):
        source = json.loads(self.source.read_text())
        source['scene_version'] = '0' * 64
        self.write(self.source, source)
        result = evaluate(self.scene, self.source, self.capture)
        self.assertFalse(result['valid'])
        self.assertIn('scene_version mismatch', result['errors'][0])


if __name__ == '__main__':
    unittest.main()
