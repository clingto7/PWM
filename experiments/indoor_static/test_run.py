"""External behavior of the multiview indoor static-scene tracer bullet."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).with_name('run.py')
SINGLE_SCRIPT = Path(__file__).with_name('single_input.py')


class IndoorStaticChainTest(unittest.TestCase):
    def test_single_rgb_builds_conservative_scene_and_checker_reports_finite_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observations = root / 'observations'
            observations.mkdir()
            height, width = 120, 160
            pixels = np.zeros((height, width, 3), dtype=np.uint8)
            pixels[:78] = (142, 76, 52)
            pixels[78:] = (83, 91, 73)
            pixels += np.random.default_rng(42).integers(0, 12, pixels.shape, dtype=np.uint8)
            frame = observations / 'single.ppm'
            Image.fromarray(pixels).save(frame)
            import hashlib
            (observations / 'manifest.json').write_text(json.dumps({
                'schema': 'pwm.rgb-observation.v1', 'scene_version': 'single-view',
                'camera': {'format': 'RGB24', 'width': width, 'height': height,
                           'fov_degrees': 90, 'pose': 'unknown'},
                'frames': [{'file': frame.name, 'sha256': hashlib.sha256(frame.read_bytes()).hexdigest(),
                            'tic': 1, 'time_seconds': 0}],
                'actions': [], 'route': 'single', 'video': None,
            }))
            output = root / 'single-run'
            result = subprocess.run([sys.executable, SCRIPT, 'run', observations, output],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            scene = json.loads((output / 'scene' / 'scene.json').read_text())
            self.assertEqual(scene['trusted_extent']['source'], 'single_rgb_floor_seam')
            self.assertEqual(len(scene['evidence']['contributing_views']), 1)
            self.assertIn('single-view walls are not collision-certified', scene['evidence']['limitations'])
            self.assertEqual(scene['static_collision']['wall_segments_m'], [])
            self.assertLessEqual(max(math.hypot(ray['x_m'], ray['z_m'])
                                     for ray in scene['evidence']['boundary_rays']), 3.20001)
            replay = json.loads((output / 'replay.json').read_text())
            self.assertEqual(replay['outcome'], 'finite_success')
            report = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                    capture_output=True, text=True)
            self.assertEqual(report.returncode, 0, report.stdout + report.stderr)
            checked = json.loads(report.stdout)
            self.assertTrue(checked['passed'])
            self.assertEqual(checked['outcome'], 'finite_success')
            self.assertTrue(checked['checks']['floor_support'])
            self.assertEqual(checked['evidence']['wall_collision'], 'not_certified_single_view')
            actions = root / 'semantic-actions.json'
            actions.write_text(json.dumps({'initial_position_m': [0, 0, 0.8], 'actions': [
                {'move': {'forward': 0.2}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': 0.1}]}))
            combined_output = root / 'combined'
            combined = subprocess.run([sys.executable, SINGLE_SCRIPT, 'run', observations, actions, combined_output],
                                      capture_output=True, text=True)
            self.assertEqual(combined.returncode, 0, combined.stdout + combined.stderr)
            combined_report = subprocess.run([sys.executable, SINGLE_SCRIPT, 'check', combined_output],
                                             capture_output=True, text=True)
            self.assertEqual(combined_report.returncode, 0, combined_report.stdout + combined_report.stderr)
            combined_manifest_path = combined_output / 'manifest.json'
            combined_manifest = json.loads(combined_manifest_path.read_text())
            self.assertEqual(combined_manifest['actions_sha256'], hashlib.sha256(actions.read_bytes()).hexdigest())
            self.assertTrue(json.loads(combined_report.stdout)['checks']['chain_hash_link'])
            combined_manifest['actions_sha256'] = 'forged'
            combined_manifest_path.write_text(json.dumps(combined_manifest))
            forged_combined = subprocess.run([sys.executable, SINGLE_SCRIPT, 'check', combined_output],
                                             capture_output=True, text=True)
            self.assertEqual(forged_combined.returncode, 1)
            self.assertFalse(json.loads(forged_combined.stdout)['checks']['script_hash_link'])
            chain_path = output / 'chain.json'
            original_chain = chain_path.read_text()
            chain = json.loads(chain_path.read_text())
            chain.update(status='failed', stage='replay',
                         failure={'stage': 'replay', 'error_type': 'ValueError',
                                  'reason': 'finite action contacted trusted extent'})
            chain_path.write_text(json.dumps(chain))
            failed = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                    capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(json.loads(failed.stdout)['outcome'], 'unverified')
            self.assertIsNone(json.loads(failed.stdout)['verified_failure_stage'])
            chain.update(status='failed', stage='scene',
                         failure={'stage': 'scene', 'error_type': 'ValueError',
                                  'reason': 'no supported seam'})
            chain_path.write_text(json.dumps(chain))
            failed_scene = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                          capture_output=True, text=True)
            self.assertEqual(failed_scene.returncode, 1)
            self.assertEqual(json.loads(failed_scene.stdout)['outcome'], 'unverified')
            self.assertIsNone(json.loads(failed_scene.stdout)['verified_failure_stage'])
            chain_path.write_text(original_chain)
            scene_path = output / 'scene' / 'scene.json'
            original_scene = scene_path.read_text()
            scene_path.write_text('{broken json')
            chain = json.loads(original_chain)
            chain.update(status='failed', stage='replay',
                         failure={'stage': 'replay', 'error_type': 'ValueError', 'reason': 'forged'})
            chain_path.write_text(json.dumps(chain))
            corrupt_scene = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                           capture_output=True, text=True)
            self.assertEqual(corrupt_scene.returncode, 1)
            self.assertEqual(json.loads(corrupt_scene.stdout)['outcome'], 'unverified')
            scene_path.write_text(original_scene)
            chain_path.write_text(original_chain)

            # Genuine scene failure is recomputed from the hashed RGB package.
            genuine_scene_obs = root / 'genuine-scene-failure'
            genuine_scene_obs.mkdir()
            bad = np.zeros((height, width, 3), dtype=np.uint8)
            bad_frame = genuine_scene_obs / 'bad.ppm'
            Image.fromarray(bad).save(bad_frame)
            (genuine_scene_obs / 'manifest.json').write_text(json.dumps({
                'schema': 'pwm.rgb-observation.v1', 'scene_version': 'bad-scene',
                'camera': {'format': 'RGB24', 'width': width, 'height': height,
                           'fov_degrees': 90, 'pose': 'unknown'},
                'frames': [{'file': bad_frame.name, 'sha256': hashlib.sha256(bad_frame.read_bytes()).hexdigest(),
                            'tic': 1, 'time_seconds': 0}],
                'actions': [], 'route': 'bad', 'video': None,
            }))
            genuine_scene_output = root / 'genuine-scene-output'
            failed_run = subprocess.run([sys.executable, SCRIPT, 'run', genuine_scene_obs, genuine_scene_output],
                                        capture_output=True, text=True)
            self.assertNotEqual(failed_run.returncode, 0)
            genuine_scene_check = subprocess.run([sys.executable, SCRIPT, 'check', genuine_scene_output],
                                                 capture_output=True, text=True)
            self.assertEqual(genuine_scene_check.returncode, 1, genuine_scene_check.stderr)
            self.assertEqual(json.loads(genuine_scene_check.stdout)['outcome'], 'scene_failure')

            chain_path.write_text(original_chain)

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
            shifted[20:50, 70:100] = (20, 170, 140)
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
            self.assertEqual(json.loads(report.stdout)['evidence']['wall_collision'], 'verified')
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
            chain_path = output / 'chain.json'
            original_chain = chain_path.read_text()
            for broken_inputs in ([], {'files_sha256': []}):
                malformed_chain = json.loads(original_chain)
                malformed_chain['inputs'] = broken_inputs
                chain_path.write_text(json.dumps(malformed_chain))
                malformed_check = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                                 capture_output=True, text=True)
                self.assertEqual(malformed_check.returncode, 1, malformed_check.stderr)
                self.assertFalse(json.loads(malformed_check.stdout)['checks']['input_hashes'])
            chain_path.write_text(original_chain)

            incomplete_chain = json.loads(original_chain)
            del incomplete_chain['inputs']['files_sha256']['b.ppm']
            chain_path.write_text(json.dumps(incomplete_chain))
            incomplete_check = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                              capture_output=True, text=True)
            self.assertEqual(incomplete_check.returncode, 1, incomplete_check.stderr)
            self.assertFalse(json.loads(incomplete_check.stdout)['checks']['input_hashes'])
            chain_path.write_text(original_chain)

            unexpected = output / 'unexpected.txt'
            unexpected.write_text('extra')
            extra_chain = json.loads(original_chain)
            extra_chain['outputs']['unexpected.txt'] = hashlib.sha256(unexpected.read_bytes()).hexdigest()
            chain_path.write_text(json.dumps(extra_chain))
            extra_check = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                         capture_output=True, text=True)
            self.assertEqual(extra_check.returncode, 1, extra_check.stderr)
            self.assertFalse(json.loads(extra_check.stdout)['checks']['output_hashes'])
            unexpected.unlink()
            chain_path.write_text(original_chain)

            original = (observations / 'a.ppm').read_bytes()
            (observations / 'a.ppm').write_bytes(original + b'altered')
            changed_input = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                           capture_output=True, text=True)
            self.assertNotEqual(changed_input.returncode, 0)
            self.assertFalse(json.loads(changed_input.stdout)['checks']['input_hashes'])
            (observations / 'a.ppm').write_bytes(original)

            replay_path = output / 'replay.json'
            original_replay = replay_path.read_text()
            forged = json.loads(original_replay)
            forged['after']['grounded'] = False
            replay_path.write_text(json.dumps(forged))
            chain = json.loads((output / 'chain.json').read_text())
            chain['outputs']['replay.json'] = hashlib.sha256(replay_path.read_bytes()).hexdigest()
            (output / 'chain.json').write_text(json.dumps(chain))
            forged_report = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                           capture_output=True, text=True)
            self.assertNotEqual(forged_report.returncode, 0)
            self.assertFalse(json.loads(forged_report.stdout)['checks']['replay_consistency'])
            replay_path.write_text(original_replay)
            chain['outputs']['replay.json'] = hashlib.sha256(replay_path.read_bytes()).hexdigest()
            (output / 'chain.json').write_text(json.dumps(chain))
            chain['parameters']['eye_height_m'] = 999
            (output / 'chain.json').write_text(json.dumps(chain))
            changed_prior = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                           capture_output=True, text=True)
            self.assertNotEqual(changed_prior.returncode, 0)
            self.assertFalse(json.loads(changed_prior.stdout)['checks']['lineage'])
            chain['parameters']['eye_height_m'] = 1.6
            (output / 'chain.json').write_text(json.dumps(chain))
            scene_path = output / 'scene' / 'scene.json'
            original_scene = scene_path.read_text()
            altered_scene = json.loads(original_scene)
            altered_scene['evidence']['limitations'].append('forged lineage')
            scene_path.write_text(json.dumps(altered_scene))
            chain['outputs']['scene/scene.json'] = hashlib.sha256(scene_path.read_bytes()).hexdigest()
            (output / 'chain.json').write_text(json.dumps(chain))
            changed_scene = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                           capture_output=True, text=True)
            self.assertNotEqual(changed_scene.returncode, 0)
            self.assertFalse(json.loads(changed_scene.stdout)['checks']['rgb_scene_lineage'])
            scene_path.write_text(original_scene)
            chain['outputs']['scene/scene.json'] = hashlib.sha256(scene_path.read_bytes()).hexdigest()
            (output / 'chain.json').write_text(json.dumps(chain))

            proxy_path = output / 'proxy' / 'after.png'
            original_proxy = proxy_path.read_bytes()
            with Image.open(proxy_path) as image:
                altered_proxy = np.asarray(image).copy()
            altered_proxy[0, 0] = (255, 0, 0)
            Image.fromarray(altered_proxy).save(proxy_path)
            chain['outputs']['proxy/after.png'] = hashlib.sha256(proxy_path.read_bytes()).hexdigest()
            (output / 'chain.json').write_text(json.dumps(chain))
            changed_proxy = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                           capture_output=True, text=True)
            self.assertNotEqual(changed_proxy.returncode, 0)
            self.assertFalse(json.loads(changed_proxy.stdout)['checks']['proxy_lineage'])
            proxy_path.write_bytes(original_proxy)
            chain['outputs']['proxy/after.png'] = hashlib.sha256(proxy_path.read_bytes()).hexdigest()
            (output / 'chain.json').write_text(json.dumps(chain))
            (output / 'unexpected.txt').write_text('extra')
            extra = subprocess.run([sys.executable, SCRIPT, 'check', output],
                                   capture_output=True, text=True)
            self.assertNotEqual(extra.returncode, 0)
            self.assertFalse(json.loads(extra.stdout)['checks']['output_hashes'])
            (output / 'unexpected.txt').unlink()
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

            clone = np.empty_like(pixels)
            clone[:, :7] = pixels[:, :1]
            clone[:, 7:] = pixels[:, :-7]
            Image.fromarray(clone).save(observations / 'b.ppm')
            manifest['frames'][1]['sha256'] = hashlib.sha256((observations / 'b.ppm').read_bytes()).hexdigest()
            (observations / 'manifest.json').write_text(json.dumps(manifest))
            clone_output = root / 'duplicated_views'
            duplicate = subprocess.run([sys.executable, SCRIPT, 'run', observations, clone_output],
                                       capture_output=True, text=True)
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertIn('fewer than two', json.loads((clone_output / 'chain.json').read_text())['failure']['reason'])

            near_clone = np.clip(clone.astype(np.int16) + 2, 0, 255).astype(np.uint8)
            Image.fromarray(near_clone).save(observations / 'b.ppm')
            manifest['frames'][1]['sha256'] = hashlib.sha256((observations / 'b.ppm').read_bytes()).hexdigest()
            (observations / 'manifest.json').write_text(json.dumps(manifest))
            near_output = root / 'near_duplicate_views'
            near = subprocess.run([sys.executable, SCRIPT, 'run', observations, near_output],
                                  capture_output=True, text=True)
            self.assertNotEqual(near.returncode, 0)
            self.assertEqual(json.loads((near_output / 'chain.json').read_text())['failure']['stage'], 'scene')

            gap = clone.copy()
            gap[20:50, 70:100] = (20, 170, 140)
            gap[:, 15:35] = (25, 25, 25)
            Image.fromarray(gap).save(observations / 'b.ppm')
            manifest['frames'][1]['sha256'] = hashlib.sha256((observations / 'b.ppm').read_bytes()).hexdigest()
            (observations / 'manifest.json').write_text(json.dumps(manifest))
            gap_output = root / 'gap_views'
            gap_run = subprocess.run([sys.executable, SCRIPT, 'run', observations, gap_output],
                                     capture_output=True, text=True)
            self.assertEqual(gap_run.returncode, 0, gap_run.stderr)
            gap_scene = json.loads((gap_output / 'scene' / 'scene.json').read_text())
            columns = [ray['column'] for ray in gap_scene['evidence']['boundary_rays']]
            self.assertGreater(min(columns), 25)
            self.assertLess(max(columns) - min(columns), width - 25)

            manifest['camera']['fov_degrees'] = 'unknown'
            (observations / 'manifest.json').write_text(json.dumps(manifest))
            malformed_output = root / 'malformed'
            malformed = subprocess.run([sys.executable, SCRIPT, 'run', observations, malformed_output],
                                       capture_output=True, text=True)
            self.assertNotEqual(malformed.returncode, 0)
            malformed_chain = json.loads((malformed_output / 'chain.json').read_text())
            self.assertEqual(malformed_chain['failure']['stage'], 'input')
            self.assertIn('FOV', malformed_chain['failure']['reason'])

            for name, value in (('list_manifest', []),
                                ('list_camera', {**manifest, 'camera': []}),
                                ('null_camera', {**manifest, 'camera': None})):
                with self.subTest(name=name):
                    (observations / 'manifest.json').write_text(json.dumps(value))
                    destination = root / name
                    rejected = subprocess.run([sys.executable, SCRIPT, 'run', observations, destination],
                                              capture_output=True, text=True)
                    self.assertEqual(rejected.returncode, 2)
                    self.assertNotIn('Traceback', rejected.stderr)
                    failed = json.loads((destination / 'chain.json').read_text())
                    self.assertEqual(failed['failure']['stage'], 'input')
                    self.assertIn('must be an object', failed['failure']['reason'])


if __name__ == '__main__':
    unittest.main()
