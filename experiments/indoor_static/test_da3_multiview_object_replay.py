import json
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.indoor_static import da3_multiview_object_replay as replay


def scene():
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0, 1, 0, 0], 'cell_size_m': .1,
                      'cells_xz': [[x, z] for x in range(-10, 20) for z in range(-10, 30)]},
            'static_geometry': {'voxels_xzh': [[18, z, h] for z in range(-10, 30) for h in range(20)]}}


def action(forward=0, dt=.1):
    return {'move': {'right': 0, 'forward': forward}, 'jump': False,
            'look_delta_deg': [0, 0], 'dt_s': dt}


def proxy(movable=True):
    return {'schema': 'pwm.da3-multiview-object-proxy.v1', 'proxy': {
        'shape': 'axis_aligned_box_proxy', 'movable': movable,
        'dimensions_m': [.4, .5, .4], 'center_world_m': [.75, .25, .75],
        'residual_object_voxels_xzh': [[7, 7, 0]],
        'inferred_object_support_cells_xz': [[7, 7]]}}


class MultiviewObjectReplayTests(unittest.TestCase):
    def test_player_floor_is_unchanged_and_only_listed_residual_is_removed(self):
        data = scene(); geometry = replay.fp.DA3GridGeometry(data)
        original_floor = set(geometry.floor)
        geometry.obstacles.update({(7, 7, 0), (8, 7, 0)})
        residual = {tuple(v) for v in proxy()['proxy']['residual_object_voxels_xzh']}
        overlay = geometry.obstacles - residual
        self.assertEqual(geometry.floor, original_floor)
        self.assertEqual(overlay, geometry.obstacles - residual)
        self.assertIn((7, 7, 0), geometry.obstacles)

    def test_initial_inferred_support_allows_proxy_placement_only(self):
        data = scene(); geometry = replay.fp.DA3GridGeometry(data)
        geometry.floor.remove((7, 7))
        shape = proxy()['proxy']
        obj = replay._project_object(geometry, shape)
        overlay = geometry.obstacles - {(7, 7, 0)}
        inferred = {(7, 7)}
        self.assertTrue(replay._static_object_clear(geometry, *obj['position_grid_m'], obj,
                                                    overlay, inferred))
        self.assertFalse(replay._static_object_clear(geometry, .85, 0., .75, obj, overlay))
        self.assertNotIn((7, 7), geometry.floor)

    def test_incremental_session_matches_batch_and_advances_one_action(self):
        data = scene()
        data['static_geometry']['voxels_xzh'].append([7, 7, 0])
        actions = {'initial_position_grid_m': [.75, .15],
                   'actions': [action(forward=1), action(), action(forward=-1)]}
        shape = proxy()['proxy']
        artifact_proxy = proxy()
        expected = replay.replay(data, shape, artifact_proxy, actions)
        session = replay.ObjectPlayerSession(data, shape, artifact_proxy, actions)
        self.assertEqual(session.index, 0)
        self.assertEqual(session.initial, expected['initial'])
        self.assertEqual(session.advance(), expected['steps'][0])
        self.assertEqual(session.index, 1)
        self.assertFalse(session.done)
        self.assertEqual(session.advance(actions['actions'][1]), expected['steps'][1])
        self.assertEqual(session.index, 2)
        self.assertEqual(session.advance(), expected['steps'][2])
        self.assertTrue(session.done)
        with self.assertRaises(StopIteration):
            session.advance()

    def test_incremental_session_rejects_non_next_action_without_advancing(self):
        data = scene()
        data['static_geometry']['voxels_xzh'].append([7, 7, 0])
        actions = {'actions': [action(), action(forward=1)]}
        session = replay.ObjectPlayerSession(data, proxy()['proxy'], proxy(), actions)
        with self.assertRaisesRegex(ValueError, 'next semantic action'):
            session.advance(action(forward=-1))
        self.assertEqual(session.index, 0)
        self.assertEqual(session.advance(), replay.replay(
            data, proxy()['proxy'], proxy(), actions)['steps'][0])

    def test_idle_object_keeps_fixed_inferred_support(self):
        data = scene(); data['floor']['cells_xz'].remove([7, 7])
        data['static_geometry']['voxels_xzh'].append([7, 7, 0])
        doc = {'initial_position_grid_m': [.75, .15], 'actions': [action()]}
        result = replay.replay(data, proxy()['proxy'], proxy(), doc)
        self.assertEqual(result['steps'][0]['object']['position_grid_m'],
                         result['initial']['object']['position_grid_m'])

    def test_supported_push_and_unsupported_destination_block(self):
        data = scene()
        data['static_geometry']['voxels_xzh'].append([7, 7, 0])
        doc = {'initial_position_grid_m': [.75, .15],
               'actions': [action(forward=1, dt=.1)]}
        result = replay.replay(data, proxy()['proxy'], proxy(), doc)
        contact_types = [c['type'] for s in result['steps'] for c in s['contacts']]
        self.assertIn('player_object_contact', contact_types)
        self.assertIn('object_push', contact_types)
        self.assertNotIn('observed_obstacle',
                         [c['type'] for s in result['steps'] for c in s['player']['contacts']])
        self.assertIn([7, 7, 0], data['static_geometry']['voxels_xzh'])
        geometry = replay.fp.DA3GridGeometry(data)
        obj = result['initial']['object']
        geometry.floor.remove((7, 10))
        self.assertFalse(replay._static_object_clear(geometry, .75, 0., 1.05, obj,
                                                      geometry.obstacles - {(7, 7, 0)}))

    def test_blocked_contact_does_not_report_object_push(self):
        data = scene()
        data['static_geometry']['voxels_xzh'].append([7, 7, 0])
        data['floor']['cells_xz'] = [cell for cell in data['floor']['cells_xz']
                                     if cell[1] != 10]
        result = replay.replay(data, proxy()['proxy'], proxy(),
                               {'initial_position_grid_m': [.75, .15],
                                'actions': [action(forward=1, dt=.1)]})
        step = result['steps'][0]
        self.assertEqual(step['object']['position_grid_m'],
                         result['initial']['object']['position_grid_m'])
        self.assertEqual([c['type'] for c in step['contacts']],
                         ['player_object_contact', 'static_scene_contact', 'floor_contact'])

    def test_immovable_proxy_rejected(self):
        with self.assertRaisesRegex(ValueError, 'immovable'):
            replay.replay(scene(), proxy(False)['proxy'], proxy(False),
                          {'actions': [action()]})

    def test_artifact_checker_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); scene_path = root / 'scene.json'; actions_path = root / 'actions.json'
            da3_run = root / 'da3'; proxy_path = root / 'proxy.json'
            da3_run.mkdir()
            actions = {'actions': [action()]}; shape = proxy()['proxy']; artifact_proxy = proxy()
            data = scene(); data['static_geometry']['voxels_xzh'].append([7, 7, 0])
            scene_path.write_text(json.dumps(data)); actions_path.write_text(json.dumps(actions))
            (da3_run / 'run.json').write_text('{}')
            proxy_path.write_text(json.dumps(artifact_proxy))
            lineage = {
                'scene_path': str(scene_path), 'scene_sha256': replay.sha(scene_path),
                'scene_builder_run_path': str(root / 'scene-run.json'), 'scene_builder_run_sha256': 'x',
                'da3_run_path': str(da3_run), 'da3_run_sha256': replay.sha(da3_run / 'run.json'),
                'proxy_path': str(proxy_path), 'proxy_sha256': replay.sha(proxy_path),
                'actions_path': str(actions_path), 'actions_sha256': replay.sha(actions_path),
                'association_run_path': str(root / 'association'), 'association_sha256': 'a',
                'proposal_run_path': str(root / 'proposal'), 'proposal_manifest_sha256': 'p',
                'rgb_source_path': str(root / 'rgb'), 'rgb_manifest_sha256': 'r',
                'scene_dir_path': str(root), 'scene_run_sha256': 's'}
            record = replay.replay(data, shape, artifact_proxy, actions)
            record.update(lineage)
            output = root / 'out'; output.mkdir()
            replay_file = output / 'replay.json'
            replay_file.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
            (output / 'manifest.json').write_text(json.dumps({'schema': replay.SCHEMA,
                'outputs_sha256': {'replay.json': replay.sha(replay_file)}}))
            with patch.object(replay, '_inputs', return_value=(data, replay.fp.DA3GridGeometry(data),
                    shape, artifact_proxy, lineage)):
                self.assertTrue(replay.check(output)['passed'])
                record['steps'][0]['object']['position_grid_m'][0] += .01
                replay_file.write_text(json.dumps(record))
                (output / 'manifest.json').write_text(json.dumps({'schema': replay.SCHEMA,
                    'outputs_sha256': {'replay.json': replay.sha(replay_file)}}))
                self.assertFalse(replay.check(output)['passed'])

    def test_package_cli_run_takes_multiview_inputs_without_object_run(self):
        import sys
        argv = ['da3_multiview_object_replay', 'run', 'scene.json', 'actions.json',
                'da3-run', 'proxy.json', 'output']
        with patch.object(sys, 'argv', argv), patch.object(replay, 'run', return_value={'ok': True}) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                replay.main()
        run.assert_called_once_with(Path('scene.json'), Path('actions.json'), Path('da3-run'),
                                    Path('proxy.json'), Path('output'))


if __name__ == '__main__':
    unittest.main()
