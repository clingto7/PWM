"""Issue #35 video chronology and adapter contract tests."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location('fp_video', HERE / 'video.py')
video = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(video)


class VideoAdapterTest(unittest.TestCase):
    def package(self, root):
        observations = root / 'observations'
        observations.mkdir()
        frames = []
        palette = ((30, 40, 50), (100, 110, 120), (180, 90, 60))
        for index, color in enumerate(palette):
            image = Image.new('RGB', (64, 48), color)
            path = observations / f'{index:04d}.ppm'
            image.save(path)
            frames.append({'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'tic': 100 + index, 'time_seconds': (100 + index) / 35})
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '35', '-i',
            str(observations / '%04d.ppm'), '-c:v', 'ffv1', '-level', '3',
            str(observations / 'rgb.mkv')], check=True)
        manifest = {'schema': 'pwm.rgb-observation.v1', 'scene_version': 'fixture',
            'route': 'survey', 'seed': 4, 'camera': {'width': 64, 'height': 48,
                'format': 'RGB24', 'fov_degrees': 90, 'pose': 'unknown'},
            'frames': frames, 'actions': [{'button': 'Doom-specific ignored value'}],
            'video': {'file': 'rgb.mkv', 'codec': 'ffv1', 'fps': 35}}
        (observations / 'manifest.json').write_text(json.dumps(manifest))
        return observations

    def failed_run(self, root, fail_stage):
        observations = self.package(root)
        actions = root / 'actions.json'
        actions.write_text(json.dumps({'actions': [{'dt_s': 0.1, 'forward': 0.0}]}))
        output = root / 'failed'
        with patch.object(video, 'load_module', side_effect=lambda name, path:
                type('Indoor', (), {'image_inputs': staticmethod(lambda folder: ({}, [], {})),
                    'VERSION': 'fixture',
                    'infer_scene': staticmethod(lambda *args: (_ for _ in ()).throw(ValueError('genuine scene failure'))),
                    'save_json': staticmethod(lambda *args: None), 'write_obj': staticmethod(lambda scene: '')})()
                if fail_stage == 'scene' else
                type('Modules', (), {'image_inputs': staticmethod(lambda folder: ({'camera': {'fixture': True}}, [], {})),
                    'VERSION': 'fixture',
                    'infer_scene': staticmethod(lambda *args: {'scene': True}),
                    'save_json': staticmethod(lambda path, data: Path(path).write_text(json.dumps(data))),
                    'write_obj': staticmethod(lambda scene: 'mesh')})() if 'indoor' in name else
                type('Controller', (), {'run': staticmethod(lambda *args: (_ for _ in ()).throw(ValueError('genuine controller failure')))})()):
            with self.assertRaisesRegex(ValueError, 'genuine'):
                video.run(observations, actions, output)
        return observations, actions, output

    def test_scene_failure_has_authenticated_read_only_failure_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observations, actions, output = self.failed_run(root, 'scene')
            before = {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}
            report = video.check(output)
            self.assertFalse(report['passed'])
            self.assertEqual(report['stage'], 'scene_inference')
            self.assertEqual(report['error']['message'], 'genuine scene failure')
            self.assertTrue(all(report['checks'].values()))
            self.assertEqual(before, {path: path.read_bytes() for path in output.rglob('*') if path.is_file()})
            self.assertEqual(json.loads((output / 'failure.json').read_text())['actions']['sha256'],
                             hashlib.sha256(actions.read_bytes()).hexdigest())
            self.assertTrue((output / 'decoded_observations' / 'manifest.json').is_file())
            (output / 'decoded_observations' / '00000.ppm').write_bytes(b'tampered')
            self.assertFalse(video.check(output)['checks']['partial_output_hashes'])

    def test_controller_failure_has_authenticated_scene_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, output = self.failed_run(root, 'controller')
            report = video.check(output)
            self.assertFalse(report['passed'])
            self.assertEqual(report['stage'], 'controller_replay')
            self.assertEqual(report['error']['message'], 'genuine controller failure')
            self.assertTrue(all(report['checks'].values()))
            self.assertTrue((output / 'reconstruction' / 'scene' / 'scene.json').is_file())
            self.assertTrue((output / 'actions.json').is_file())
            (output / 'actions.json').write_text('{}')
            tampered = video.check(output)
            self.assertFalse(tampered['checks']['action_hash'])

    def test_decodes_all_frames_in_chronological_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            observations = self.package(Path(temporary))
            _, manifest, source_video, images, rows = video.read_source(observations)
            self.assertEqual(len(images), 3)
            self.assertEqual([row['tic'] for row in rows], [100, 101, 102])
            self.assertEqual(source_video.name, manifest['video']['file'])
            self.assertEqual(len({row['rgb_sha256'] for row in rows}), 3)
            selected, selected_images, selected_rows = video.select_frames(images, rows, limit=2)
            self.assertEqual(selected, [0, 1])
            self.assertEqual(selected_images, images[:2])
            self.assertEqual(selected_rows, rows[:2])

    def test_selection_is_bounded_spread_and_keeps_temporal_pairs(self):
        frames = [index.to_bytes(2, 'big') for index in range(302)]
        records = [{'index': index, 'tic': index + 1} for index in range(302)]
        indices, chosen, metadata = video.select_frames(frames, records)
        self.assertEqual(len(indices), 12)
        self.assertEqual(indices, sorted(indices))
        self.assertTrue(all(b == a + 1 for a, b in zip(indices[::2], indices[1::2])))
        self.assertEqual(indices[0], 0)
        self.assertGreater(indices[-1], 290)
        self.assertEqual(chosen, [frames[index] for index in indices])
        self.assertEqual(metadata, [records[index] for index in indices])

    def test_rejects_nonconsecutive_or_reordered_chronology(self):
        with tempfile.TemporaryDirectory() as temporary:
            observations = self.package(Path(temporary))
            manifest_path = observations / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['frames'][2]['tic'] = 105
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'consecutive'):
                video.read_source(observations)
            manifest['frames'][1]['tic'] = 99
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                video.read_source(observations)

    def test_rejects_invalid_source_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            observations = self.package(Path(temporary))
            manifest_path = observations / 'manifest.json'
            original = json.loads(manifest_path.read_text())
            for times, message in (([100/35, float('nan'), 102/35], 'finite'),
                                   ([100/35, 100/35, 102/35], 'strictly increasing'),
                                   ([100/35, 101/35 + 0.01, 102/35], 'agree')):
                manifest = json.loads(json.dumps(original))
                for frame, timestamp in zip(manifest['frames'], times):
                    frame['time_seconds'] = timestamp
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, message):
                    video.read_source(observations)

    def test_checker_detects_changed_video_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observations = self.package(root)
            # Source identity is checked before downstream reconstruction.
            (observations / 'rgb.mkv').write_bytes(b'changed')
            with self.assertRaises(subprocess.CalledProcessError):
                video.read_source(observations)

    def test_adapted_input_checker_rejects_rehashed_pixel_tamper_and_extra_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observations = self.package(root)
            _, manifest, _, images, rows = video.read_source(observations)
            indices, selected, selected_rows = video.select_frames(images, rows)
            self.assertEqual(indices, [0, 1, 2])
            expected = video.expected_observation_bytes(manifest, selected, selected_rows)
            adapted = root / 'decoded_observations'
            adapted.mkdir()
            for name, payload in expected.items():
                (adapted / name).write_bytes(payload)
            self.assertTrue(video.adapted_input_matches(adapted, expected))

            # Forge internally consistent PPM and manifest hashes. Recomputed
            # bytes from the video must still reject the changed pixels.
            ppm = adapted / '00000.ppm'
            tampered = bytearray(ppm.read_bytes()); tampered[-3:] = b'\xff\x00\xff'
            ppm.write_bytes(tampered)
            adapted_manifest = json.loads((adapted / 'manifest.json').read_text())
            adapted_manifest['frames'][0]['sha256'] = hashlib.sha256(tampered).hexdigest()
            (adapted / 'manifest.json').write_text(json.dumps(adapted_manifest, sort_keys=True, indent=2) + '\n')
            self.assertFalse(video.adapted_input_matches(adapted, expected))

            # Even validly hashed unexpected files cannot extend the output set.
            extra = root / 'unexpected.bin'; extra.write_bytes(b'extra')
            output_files = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
            output_dirs = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_dir()}
            self.assertFalse(video.output_inventory_matches(root, output_files, output_dirs,
                {'unexpected.bin': hashlib.sha256(extra.read_bytes()).hexdigest()}, 0, 0))


if __name__ == '__main__':
    unittest.main()
