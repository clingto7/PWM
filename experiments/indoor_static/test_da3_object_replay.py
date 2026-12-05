import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.indoor_static import da3_object_replay as obj


def fixture_scene():
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0, 1, 0, 0], 'cell_size_m': .1,
                      'cells_xz': [[x, z] for x in range(-10, 20) for z in range(-10, 30)]},
            'static_geometry': {'voxels_xzh': [[18, z, h] for z in range(-10, 30) for h in range(20)]}}


def action(right=0, forward=0, *, jump=False, look=(0, 0), dt=.1):
    return {'move': {'right': right, 'forward': forward}, 'jump': jump,
            'look_delta_deg': list(look), 'dt_s': dt}


def shape(movable=True):
    return {'shape': 'axis_aligned_box_proxy', 'movable': movable,
            'dimensions_m': [.4, .5, .4], 'center_world_m': [.75, .25, .75]}


class DA3ObjectReplayTests(unittest.TestCase):
    def test_walk_turn_jump_push_and_settle_are_recorded(self):
        doc = {'initial_position_grid_m': [.75, .15],
               'actions': [action(), action(forward=1, dt=.2), action(look=(90, 0)),
                           action(right=1, dt=.2), action(jump=True)] + [action()] * 14}
        result = obj.replay(fixture_scene(), shape(), doc)
        self.assertEqual(len(result['steps']), len(doc['actions']))
        self.assertTrue(any(c['type'] == 'player_object_contact'
                            for step in result['steps'] for c in step['contacts']))
        self.assertEqual(result['steps'][-1]['object']['position_grid_m'][1], 0)
        self.assertTrue(any(c['type'] == 'floor_contact'
                            for step in result['steps'] for c in step['contacts']))
        self.assertIn('mass_kg', result['initial']['object'])

    def test_static_voxel_blocks_proxy(self):
        scene = fixture_scene()
        scene['static_geometry']['voxels_xzh'].append([7, 7, 0])
        geometry = obj.fp.DA3GridGeometry(scene)
        proxy = obj._project_object(geometry, shape())
        u, foot, v = proxy['position_grid_m']
        self.assertFalse(obj._static_object_clear(geometry, u, foot, v, proxy))

    def test_static_voxel_face_touch_is_clear_but_positive_overlap_blocks(self):
        candidate = {'dimensions_m': [.4, .5, .4]}
        geometry = obj.fp.DA3GridGeometry(fixture_scene())
        # A box spanning x=[.5,.9] only touches voxel column 9 at its face.
        geometry.obstacles.add((9, 7, 0))
        self.assertTrue(obj._static_object_clear(geometry, .7, 0., .7, candidate))
        geometry.obstacles.add((8, 7, 0))
        self.assertFalse(obj._static_object_clear(geometry, .7, 0., .7, candidate))

    def test_initial_proxy_with_center_floor_hole_fails_closed(self):
        scene = fixture_scene()
        scene['floor']['cells_xz'].remove([7, 7])
        with self.assertRaisesRegex(ValueError, 'lacks observed floor support'):
            obj.replay(scene, shape(), {'actions': [action()]})

    def test_player_jumps_over_low_proxy_without_contact_or_push(self):
        low = shape()
        low['dimensions_m'] = [.4, .15, .4]
        low['center_world_m'] = [.75, .075, .75]
        result = obj.replay(fixture_scene(), low, {
            'initial_position_grid_m': [.75, .15],
            'actions': [action(forward=1, jump=True, dt=.25)]})
        frame = result['steps'][0]
        self.assertGreater(frame['player']['grid_position_m'][1], low['dimensions_m'][1])
        self.assertFalse(any(c['type'] in ('player_object_contact', 'object_push',
                                           'object_player_blocked', 'movable_object')
                             for c in frame['contacts'] + frame['player'].get('contacts', [])))
        self.assertEqual(frame['object']['position_grid_m'][0], result['initial']['object']['position_grid_m'][0])
        self.assertEqual(frame['object']['position_grid_m'][2], result['initial']['object']['position_grid_m'][2])

    def test_immovable_proxy_is_not_forced(self):
        with self.assertRaisesRegex(ValueError, 'immovable'):
            obj.replay(fixture_scene(), shape(False), {'actions': [action()]})

    def test_checker_detects_mutation_and_recomputes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_path = root/'scene.json'; actions_path = root/'actions.json'
            object_run = root/'object'; da3_run = root/'da3'; proxy_path = root/'proxy.json'
            object_run.mkdir(); da3_run.mkdir()
            (object_run/'replay.json').write_text('{}'); (da3_run/'run.json').write_text('{}')
            scene_path.write_text(json.dumps(fixture_scene()))
            actions_path.write_text(json.dumps({'actions': [action()]}))
            proxy_path.write_text(json.dumps({'schema': 'pwm.da3-sam-object-proxy.v1', 'proxy': shape()}))
            lineage = {'scene_path': str(scene_path), 'scene_sha256': obj.sha(scene_path),
                'scene_builder_run_path': str(root/'run.json'), 'scene_builder_run_sha256': 'x',
                'object_run_path': str(object_run), 'object_replay_sha256': obj.sha(object_run/'replay.json'),
                'da3_run_path': str(da3_run), 'da3_run_sha256': obj.sha(da3_run/'run.json'),
                'proxy_path': str(proxy_path), 'proxy_sha256': obj.sha(proxy_path)}
            output = root/'out'; output.mkdir()
            record = obj.replay(fixture_scene(), shape(), json.loads(actions_path.read_text()))
            record.update(lineage, actions_path=str(actions_path), actions_sha256=obj.sha(actions_path))
            (output/'replay.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')
            (output/'manifest.json').write_text(json.dumps({'schema': obj.SCHEMA,
                'outputs_sha256': {'replay.json': obj.sha(output/'replay.json')}}))
            verified = {'scene_path': str(scene_path), 'scene_sha256': obj.sha(scene_path),
                'scene_builder_run_path': str(root/'run.json'), 'scene_builder_run_sha256': 'x',
                'object_run_path': str(object_run), 'object_replay_sha256': obj.sha(object_run/'replay.json'),
                'da3_run_path': str(da3_run), 'da3_run_sha256': obj.sha(da3_run/'run.json'),
                'proxy_path': str(proxy_path), 'proxy_sha256': obj.sha(proxy_path)}
            with patch.object(obj, '_inputs', return_value=(fixture_scene(), None, shape(), verified)):
                # Checker asks for the object's static geometry; use the actual grid adapter.
                with patch.object(obj, '_inputs', return_value=(fixture_scene(), obj.fp.DA3GridGeometry(fixture_scene()), shape(), verified)):
                    with patch.object(obj.da3_scene_builder, 'check', return_value={'status':'complete'}), \
                         patch.object(obj.fp, '_verified_scene_run', return_value=(root/'run.json','x',{})), \
                         patch.object(obj.object_physics, 'check', return_value={'passed': True}), \
                         patch.object(obj.da3_mask_proxy, 'check', return_value={'status':'complete','checks':{'recomputed':True}}):
                        self.assertTrue(obj.check(output)['passed'])
                        generated = obj.run(scene_path, actions_path, object_run, da3_run,
                                            proxy_path, root/'self-checked-run')
                        self.assertEqual(generated['schema'], obj.SCHEMA)
                        self.assertTrue(obj.check(root/'self-checked-run')['passed'])
                        tampered = json.loads((output/'replay.json').read_text())
                        tampered['steps'][0]['player']['yaw_deg'] = 1
                        (output/'replay.json').write_text(json.dumps(tampered))
                        self.assertFalse(obj.check(output)['passed'])


if __name__ == '__main__':
    unittest.main()
