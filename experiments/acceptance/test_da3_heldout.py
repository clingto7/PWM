import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from .da3_heldout import (_calibration_quality, _capture_directory_for_source_route,
                             _frames, _status_for_point, _validate_video_frames, fit_similarity)
except ImportError:  # discovery with -s experiments/acceptance
    from da3_heldout import (_calibration_quality, _capture_directory_for_source_route,
                            _frames, _status_for_point, _validate_video_frames, fit_similarity)


class DA3HeldoutGeometryTests(unittest.TestCase):
    def test_proper_similarity_recovers_scale_and_translation(self):
        source = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1]], dtype=float)
        angle = 0.37
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        target = 0.0328856 * source @ rotation + np.array([1.2, -0.7])
        fit = fit_similarity(source, target)
        self.assertAlmostEqual(fit['scale'], 0.0328856, places=8)
        self.assertLess(fit['rms_m'], 1e-10)
        self.assertGreater(np.linalg.det(fit['rotation']), 0.999999)

    def test_rejects_collinear_source_calibration(self):
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            fit_similarity([[0, 0], [1, 0], [2, 0]], [[0, 0], [1, 1], [2, 2]])

    def test_calibration_fit_is_source_only_and_not_reflected(self):
        src = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], dtype=float)
        reflected = src * [-1, 1]
        fit = fit_similarity(src, reflected)
        # A proper rotation cannot silently accept the reflection as an exact fit.
        self.assertGreater(np.linalg.det(fit['rotation']), 0)
        self.assertGreater(fit['rms_m'], 0.1)

    def test_frame_hash_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            image = base / 'frame.ppm'
            image.write_bytes(b'P6\n1 1\n255\nabc')
            row = {'tic': 5, 'file': image.name, 'sha256': hashlib.sha256(image.read_bytes()).hexdigest()}
            self.assertEqual(list(_frames({'frames': [row]}, base, 'test')), [5])
            image.write_bytes(b'P6\n1 1\n255\nxyz')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                _frames({'frames': [row]}, base, 'test')

    def test_source_routes_map_to_their_capture_manifests(self):
        self.assertEqual(_capture_directory_for_source_route('survey'), 'multi')
        self.assertEqual(_capture_directory_for_source_route('object_survey'), 'object_multi')
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            _capture_directory_for_source_route('held_out')

    def test_video_capture_packages_bind_survey_route_and_selected_tics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obs = root / 'selected_rgb'
            obs.mkdir(parents=True)
            payload = b'P6\n1 1\n255\nabc'
            rgb_digest = hashlib.sha256(payload[11:]).hexdigest()
            (obs / '00000.ppm').write_bytes(payload)
            selected = {'frames': [{'tic': 3, 'file': '00000.ppm',
                'sha256': hashlib.sha256(payload).hexdigest(), 'source_index': 1,
                'source_file': '0003.ppm', 'source_package_sha256': hashlib.sha256(payload).hexdigest(),
                'source_rgb_sha256': rgb_digest}], 'video_lineage': {'file': 'rgb.mkv',
                    'codec': 'ffv1', 'sha256': 'v', 'source_manifest_sha256': 'm'}}
            lineage = {'source': {'frames': [None, {'tic': 3, 'file': '0003.ppm',
                'packaged_frame_sha256': hashlib.sha256(payload).hexdigest(), 'rgb_sha256': rgb_digest}],
                'video_file': 'rgb.mkv', 'video_sha256': 'v', 'manifest_sha256': 'm'}}
            for package in ('video', 'room_video'):
                cap = root / 'capture' / 'observations' / package
                cap.mkdir(parents=True)
                (cap / '0003.ppm').write_bytes(payload)
                capture_manifest = {'route': 'survey', 'frames': [{'tic': 3,
                    'file': '0003.ppm', 'sha256': hashlib.sha256(payload).hexdigest()}]}
                (cap / 'manifest.json').write_text(__import__('json').dumps(capture_manifest))
                _validate_video_frames(selected, obs / 'manifest.json', lineage,
                                       root / 'capture', package)
                if package == 'video':
                    selected['frames'][0]['source_package_sha256'] = 'tampered'
                    with self.assertRaisesRegex(ValueError, 'lineage mismatch'):
                        _validate_video_frames(selected, obs / 'manifest.json', lineage,
                                               root / 'capture', package)
                    selected['frames'][0]['source_package_sha256'] = hashlib.sha256(payload).hexdigest()

    def test_video_sparse_manifest_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obs = root / 'selected_rgb'
            cap = root / 'capture' / 'observations' / 'video'
            obs.mkdir(parents=True)
            cap.mkdir(parents=True)
            payload = b'frame'
            rgb_digest = 'r'
            (obs / '00000.ppm').write_bytes(payload)
            (cap / '0003.ppm').write_bytes(payload)
            (cap / 'manifest.json').write_text(__import__('json').dumps({'route': 'survey', 'frames': [
                {'tic': 3, 'file': '0003.ppm', 'sha256': hashlib.sha256(payload).hexdigest()}]}))
            selected = {'frames': [{'tic': 3, 'file': '00000.ppm',
                'sha256': hashlib.sha256(payload).hexdigest(), 'source_index': 0,
                'source_file': '0003.ppm', 'source_package_sha256': 'p', 'source_rgb_sha256': 'r'}],
                'video_lineage': {'file': 'rgb.mkv', 'sha256': 'v',
                    'source_manifest_sha256': 'm', 'codec': 'ffv1'}}
            lineage = {'source': {'frames': [{'tic': 3, 'file': '0003.ppm',
                'packaged_frame_sha256': 'wrong', 'rgb_sha256': 'r'}], 'video_file': 'rgb.mkv',
                'video_sha256': 'v', 'manifest_sha256': 'm',
                'observation_directory': str(root / 'capture' / 'observations' / 'video')}}
            with self.assertRaisesRegex(ValueError, 'lineage mismatch'):
                _validate_video_frames(selected, obs / 'manifest.json', lineage, root / 'capture')

    def test_insufficient_capsule_support_is_unobserved(self):
        class BoundaryGeometry:
            cell = 0.1

            @staticmethod
            def supported(u, v):
                return False

            @staticmethod
            def obstacle_contact(*args):
                raise AssertionError('collision must not be queried outside measured support')

        result = _status_for_point([0.05, 0.05], BoundaryGeometry())
        self.assertEqual(result, {'status': 'unobserved', 'supported': False, 'blocked': None})

    def test_calibration_quality_is_bounded_by_scene_cell_size(self):
        good = _calibration_quality({'rms_m': 0.19, 'max_m': 0.49}, 0.1)
        poor = _calibration_quality({'rms_m': 0.21, 'max_m': 0.49}, 0.1)
        self.assertTrue(good['quality_pass'])
        self.assertEqual(good['rms_limit_m'], 0.2)
        self.assertEqual(good['max_limit_m'], 0.5)
        self.assertFalse(poor['quality_pass'])


if __name__ == '__main__':
    unittest.main()
