import hashlib
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.indoor_static.room_video_sfm import (select_indices, _verify_images,
    _validate_source_identity, _validated_model_directory, _write_model,
    _serialized_model_metrics, _validate_selection, _validate_overlap,
    _matching_diagnostics, _vo_prior_positions, assess_pose_continuity)


class SelectionTests(unittest.TestCase):
    def test_vo_prior_requires_exact_frame_lineage_and_continuous_metric_centers(self):
        frames = [{'file': f'{i:04d}.ppm', 'rgb_sha256': str(i),
                   'tic': i + 1, 'time_seconds': float(i)} for i in range(3)]
        from experiments.indoor_static.room_video_floor_vo import frame_lineage
        record = {'outcome': 'pose_diagnostic_complete', 'frames': frame_lineage(frames),
                  'edges': [{'from_index': 0, 'to_index': 1, 'status': 'fit',
                             'camera_center_m': [0.2, 0.3]},
                            {'from_index': 1, 'to_index': 2, 'status': 'fit',
                             'camera_center_m': [0.5, 0.7]}]}
        self.assertEqual(_vo_prior_positions(record, frames),
                         [[0.0, 0.0, 0.0], [0.2, 0.0, 0.3], [0.5, 0.0, 0.7]])
        for changed in ({**record, 'frames': record['frames'][::-1]},
                        {**record, 'edges': record['edges'][:1]},
                        {**record, 'edges': [{**record['edges'][0], 'status': 'abstained'},
                                             record['edges'][1]]},
                        {**record, 'edges': [{**record['edges'][0], 'camera_center_m': [float('nan'), 0]},
                                             record['edges'][1]]}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                _vo_prior_positions(changed, frames)

    def test_overlap_policy_rejects_out_of_range_values(self):
        self.assertEqual(_validate_overlap(2), 2)
        for value in (0, 11, 2.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _validate_overlap(value)

    def test_saved_matching_pairs_must_fit_logarithmic_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / 'database.db'
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE images (image_id INTEGER, name TEXT)')
                db.execute('CREATE TABLE matches (pair_id INTEGER)')
                db.execute('CREATE TABLE two_view_geometries (pair_id INTEGER)')
                db.executemany('INSERT INTO images VALUES (?, ?)',
                               [(i + 1, f'{i:05d}.png') for i in range(9)])
                db.execute('INSERT INTO matches VALUES (?)', (1 * 2147483647 + 3,))
                db.execute('INSERT INTO two_view_geometries VALUES (?)',
                           (1 * 2147483647 + 9,))
            images = [{'file': f'{i:05d}.png'} for i in range(9)]
            self.assertEqual(_matching_diagnostics(database, images, 4),
                             {'policy': 'logarithmic_sequential', 'overlap': 4,
                              'offsets': [1, 2, 4, 8],
                              'candidate_pair_counts': {'matches': 1, 'two_view_geometries': 1}})
            with self.assertRaisesRegex(ValueError, 'overlap'):
                _matching_diagnostics(database, images, 1)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                _matching_diagnostics(database, images, 2)

    def test_stride_five_plus_final_is_exactly_62_for_302(self):
        indices = select_indices(302)
        self.assertEqual(len(indices), 62)
        self.assertEqual(indices[:3], [0, 5, 10])
        self.assertEqual(indices[-2:], [300, 301])

    def test_stride_one_selects_every_frame(self):
        indices = select_indices(302, 1)
        self.assertEqual(indices, list(range(302)))

    def test_manifest_selection_rejects_tampered_stride_or_indices(self):
        valid = {'selection': {'policy': 'chronological_stride_plus_final',
                               'stride': 1, 'indices': list(range(302)), 'count': 302}}
        self.assertEqual(_validate_selection(valid, 302), list(range(302)))
        for changed in (
            {'selection': {**valid['selection'], 'stride': 0}},
            {'selection': {**valid['selection'], 'stride': 303}},
            {'selection': {**valid['selection'], 'stride': 5}},
            {'selection': {**valid['selection'], 'indices': list(range(301))}},
        ):
            with self.subTest(selection=changed['selection']), self.assertRaises(ValueError):
                _validate_selection(changed, 302)

    def test_invalid_selection_parameters_rejected(self):
        with self.assertRaises(ValueError):
            select_indices(1)
        with self.assertRaises(ValueError):
            select_indices(3, 0)


class PoseContinuityTests(unittest.TestCase):
    @staticmethod
    def poses(centers):
        return [{'name': f'{i:05d}.png', 'qvec': [0, 0, 0, 1],
                 'tvec': [-float(center), 0, 0]}
                for i, center in enumerate(centers)]

    def test_stationary_frames_and_turns_do_not_create_translation_jumps(self):
        centers = [0.0] * 10 + [0.1 * i for i in range(1, 21)]
        poses = self.poses(centers)
        poses[4]['qvec'] = [0, 0, 1, 0]
        result = assess_pose_continuity(poses, [p['name'] for p in poses])
        self.assertTrue(result['passes_adjacent_step_gate'])
        self.assertEqual(result['jump_after_selected_indices'], [])

    def test_large_jump_abstains_in_source_order(self):
        centers = [0.1 * i for i in range(30)]
        centers[20:] = [x + 10 for x in centers[20:]]
        poses = self.poses(centers)
        names = [p['name'] for p in poses]
        result = assess_pose_continuity(list(reversed(poses)), names)
        self.assertFalse(result['passes_adjacent_step_gate'])
        self.assertEqual(result['status'], 'discontinuous_pose')
        self.assertEqual(result['jump_after_selected_indices'], [19])

    def test_missing_frame_or_invalid_quaternion_cannot_pass(self):
        poses = self.poses([0.1 * i for i in range(30)])
        names = [p['name'] for p in poses]
        self.assertEqual(assess_pose_continuity(poses[:-1], names)['status'],
                         'incomplete_registration')
        poses[7]['qvec'] = [0, 0, 0, 2]
        with self.assertRaisesRegex(ValueError, 'normalized'):
            assess_pose_continuity(poses, names)


class ImageLineageTests(unittest.TestCase):
    def test_image_record_rejects_source_or_converted_tampering(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = bytes([12, 23, 34])
            Image.frombytes('RGB', (1, 1), raw).save(folder / '00000.png')
            frame = {'tic': 7, 'time_seconds': 0.2, 'file': 'source.ppm',
                     'rgb_sha256': hashlib.sha256(raw).hexdigest()}
            rec = {'file': '00000.png', 'source_index': 0, 'tic': 7,
                   'time_seconds': 0.2, 'source_file': 'source.ppm',
                   'source_rgb_sha256': frame['rgb_sha256'],
                   'converted_sha256': hashlib.sha256((folder / '00000.png').read_bytes()).hexdigest()}
            camera = {'width': 1, 'height': 1}
            _verify_images(folder, [rec], [0], [raw], [frame], camera)
            for field, value in [('tic', 8), ('source_index', 1), ('source_rgb_sha256', 'bad')]:
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'lineage'):
                    _verify_images(folder, [{**rec, field: value}], [0], [raw], [frame], camera)
            (folder / '00000.png').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'inventory|hash'):
                _verify_images(folder, [rec], [0], [raw], [frame], camera)


class SourceAndModelPathTests(unittest.TestCase):
    def test_manifest_metrics_come_from_serialized_reconstruction(self):
        class FakeModel:
            cameras = {}
            def write(self, path):
                Path(path, 'model.bin').write_bytes(b'serialized')

        class FakeReconstruction:
            def __init__(self, path):
                self.path = path
                self.cameras = {}
                self.images = {}
                self.points3D = {1: type('Point', (), {'error': 0.860811094729922})()}

        class FakePycolmap:
            Reconstruction = FakeReconstruction

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / 'sparse' / '000'
            result, reopened = _serialized_model_metrics(
                FakePycolmap, FakeModel(), model_path, [], Path(tmp))
            self.assertEqual(result['reprojection_error_mean_px'], 0.860811094729922)
            self.assertIsInstance(reopened, FakeReconstruction)
            self.assertTrue((model_path / 'model.bin').is_file())

    def test_source_guard_requires_room_video_survey_and_fixed_camera(self):
        good = {'route': 'survey', 'camera': {'width': 320, 'height': 240, 'fov_degrees': 90}}
        _validate_source_identity(Path('/inputs/room_video'), good, 302)
        for root, manifest, count in (
            (Path('/inputs/other_video'), good, 302),
            (Path('/inputs/room_video'), {**good, 'route': 'held_out'}, 302),
            (Path('/inputs/room_video'), {'route': 'survey', 'camera': {
                'width': 320, 'height': 240, 'fov_degrees': 75}}, 302),
            (Path('/inputs/room_video'), good, 301),
        ):
            with self.subTest(root=root, count=count), self.assertRaisesRegex(ValueError, 'expected'):
                _validate_source_identity(root, manifest, count)

    def test_model_directory_must_match_index_and_stay_under_sparse(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            expected = output / 'sparse' / '002'
            expected.mkdir(parents=True)
            self.assertEqual(_validated_model_directory(output, {
                'model_index': 2, 'directory': 'sparse/002'}), expected)
            for record in (
                {'model_index': 2, 'directory': '../../outside'},
                {'model_index': 2, 'directory': 'sparse/001'},
                {'model_index': -1, 'directory': 'sparse/-01'},
            ):
                with self.subTest(record=record), self.assertRaises(ValueError):
                    _validated_model_directory(output, record)

    def test_write_model_creates_required_directory_first(self):
        class FakeModel:
            called = False
            def write(self, path):
                target = Path(path)
                if not target.is_dir():
                    raise AssertionError('output directory does not exist')
                self.called = True

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'sparse' / '000'
            model = FakeModel()
            _write_model(model, target)
            self.assertTrue(target.is_dir())
            self.assertTrue(model.called)


if __name__ == '__main__':
    unittest.main()
