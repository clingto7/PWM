"""External behavior of the multiview indoor static-scene tracer bullet."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).with_name('run.py')


class IndoorStaticChainTest(unittest.TestCase):
    def test_registered_rgb_views_build_reloadable_bounded_scene(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observations = root / 'observations'
            observations.mkdir()
            height, width = 120, 160
            pixels = np.zeros((height, width, 3), dtype=np.uint8)
            pixels[:88] = (146, 78, 57)
            pixels[88:] = (86, 91, 77)
            rng = np.random.default_rng(42)
            pixels += rng.integers(0, 15, pixels.shape, dtype=np.uint8)
            Image.fromarray(pixels).save(observations / 'a.ppm')
            shifted = np.empty_like(pixels)
            shifted[:, :7] = pixels[:, :1]
            shifted[:, 7:] = pixels[:, :-7]
            Image.fromarray(shifted).save(observations / 'b.ppm')
            import hashlib
            frames = []
            for index, name in enumerate(('a.ppm', 'b.ppm')):
                path = observations / name
                frames.append({'file': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                               'tic': index + 1, 'time_seconds': index / 35})
            (observations / 'manifest.json').write_text(json.dumps({
                'schema': 'pwm.rgb-observation.v1', 'scene_version': 'synthetic',
                'camera': {'format': 'RGB24', 'width': width, 'height': height,
                           'fov_degrees': 90, 'pose': 'unknown'},
                'frames': frames, 'actions': [], 'route': 'survey', 'video': None,
            }))
            output = root / 'run'
            result = subprocess.run([sys.executable, SCRIPT, 'run', observations, output],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                    capture_output=True, text=True)
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertTrue(json.loads(report.stdout)['passed'])
            scene = json.loads((output / 'scene' / 'scene.json').read_text())
            self.assertEqual(scene['schema'], 'pwm.indoor-static-scene.v1')
            self.assertGreaterEqual(len(scene['evidence']['contributing_views']), 2)
            self.assertGreater(scene['trusted_extent']['area_m2'], 0)
            self.assertEqual(scene['camera']['pose_source'], 'eye_height_prior_and_rgb')
            self.assertTrue((output / 'scene' / 'visual.obj').is_file())
            self.assertTrue((output / 'proxy' / 'after.png').is_file())
            replay = json.loads((output / 'replay.json').read_text())
            self.assertTrue(replay['wall_blocked'])
            self.assertTrue(replay['floor_supported'])
            self.assertNotEqual(replay['initial']['position_m'], replay['after']['position_m'])
            self.assertEqual(json.loads((output / 'chain.json').read_text())['status'], 'complete')
            (output / 'scene' / 'visual.obj').write_text('tampered\n')
            damaged = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                     capture_output=True, text=True)
            self.assertNotEqual(damaged.returncode, 0)
            self.assertFalse(json.loads(damaged.stdout)['checks']['output_hashes'])

            # An unrelated frame with the same broad colors must not count as
            # corroborating geometry just because its floor seam looks alike.
            other = np.empty_like(pixels)
            other[:88] = (146, 78, 57)
            other[88:] = (86, 91, 77)
            other += np.random.default_rng(99).integers(0, 15, pixels.shape, dtype=np.uint8)
            Image.fromarray(other).save(observations / 'b.ppm')
            manifest = json.loads((observations / 'manifest.json').read_text())
            manifest['frames'][1]['sha256'] = hashlib.sha256((observations / 'b.ppm').read_bytes()).hexdigest()
            (observations / 'manifest.json').write_text(json.dumps(manifest))
            failed_output = root / 'unrelated_views'
            rejected = subprocess.run([sys.executable, SCRIPT, 'run', observations, failed_output],
                                      capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            failure = json.loads((failed_output / 'chain.json').read_text())
            self.assertEqual(failure['status'], 'failed')
            self.assertEqual(failure['failure']['stage'], 'scene')


if __name__ == '__main__':
    unittest.main()
