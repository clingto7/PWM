import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.indoor_static import da3_first_person as fp
from experiments.indoor_static import da3_scene_builder


def scene(width=12, depth=12, obstacles=()):
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0, 1, 0, 0], 'cell_size_m': .1,
                      'cells_xz': [[x, z] for x in range(width) for z in range(depth)]},
            'static_geometry': {'voxels_xzh': [list(cell) for cell in obstacles]}}


def action(right=0, forward=0, jump=False, dt=.1, look=(0, 0)):
    return {'move': {'right': right, 'forward': forward}, 'jump': jump,
            'dt_s': dt, 'look_delta_deg': list(look)}


def authenticate_fake_scene(scene_path):
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    scene_path.write_text(json.dumps(scene()))
    (scene_path.parent / 'visual.obj').write_text('# test mesh\n')
    (scene_path.parent / 'collision.obj').write_text('# test collision\n')
    outputs = {name: fp.sha(scene_path.parent / name)
               for name in ('scene.json', 'visual.obj', 'collision.obj')}
    run = {'schema': 'pwm.da3-indoor-static-scene-run.v1', 'status': 'complete',
           'outputs': outputs}
    run_path = scene_path.parent / 'run.json'
    run_path.write_text(json.dumps(run))

    def checked_scene(directory):
        directory = Path(directory)
        record = json.loads((directory / 'run.json').read_text())
        actual = {name: fp.sha(directory / name)
                  for name in ('scene.json', 'visual.obj', 'collision.obj')}
        if (record.get('schema') != 'pwm.da3-indoor-static-scene-run.v1' or
                record.get('status') != 'complete' or record.get('outputs') != actual):
            raise ValueError('fake builder authentication failed')
        return record

    return run_path, checked_scene


class DA3FirstPersonTest(unittest.TestCase):
    def test_auto_spawn_uses_nearest_supported_floor_patch(self):
        candidate = scene()
        distant = [[x, z] for x in range(-20, -14) for z in range(-20, -14)]
        nearby = [[x, z] for x in range(1, 7) for z in range(1, 7)]
        candidate['floor']['cells_xz'] = distant + nearby
        result = fp.replay(candidate, {'actions': [action()]})
        u, _, v = result['initial']['grid_position_m']
        self.assertGreater(u, 0)
        self.assertGreater(v, 0)

    def test_walk_is_supported_and_camera_stays_upright(self):
        result = fp.replay(scene(), {'actions': [action(forward=1)]})
        player = result['steps'][0]['player']
        self.assertTrue(player['grounded'])
        self.assertTrue(player['upright'])
        self.assertEqual(player['camera_up'], [0, 1, 0])
        self.assertAlmostEqual(player['grid_position_m'][2], .55)

    def test_jump_lifts_player_then_lands_on_observed_floor(self):
        result = fp.replay(scene(), {'actions': [action(jump=True)] + [action()] * 11})
        heights = [step['player']['grid_position_m'][1] for step in result['steps']]
        self.assertGreater(max(heights), .2)
        self.assertEqual(heights[-1], 0)
        self.assertTrue(result['steps'][-1]['player']['grounded'])
        self.assertTrue(all(step['player']['upright'] for step in result['steps']))

    def test_capsule_cannot_walk_through_observed_voxel_wall(self):
        wall = [(5, z, 0) for z in range(12)]
        doc = {'initial_position_grid_m': [.25, .55],
               'actions': [action(right=1, dt=.25)]}
        result = fp.replay(scene(obstacles=wall), doc)
        player = result['steps'][0]['player']
        self.assertLess(player['grid_position_m'][0], .5)
        self.assertTrue(any(c['type'] == 'observed_obstacle' for c in player['contacts']))

    def test_obstacle_lookup_ignores_distant_voxels_and_keeps_stable_contact(self):
        obstacles = [[3, 2, 1], [3, 2, 0]]
        obstacles.extend([1000 + index, 1000, 0] for index in range(5000))
        geometry = fp.DA3GridGeometry(scene(obstacles=obstacles))
        self.assertEqual(len(geometry.obstacles), 5002)
        self.assertEqual(len(geometry.obstacle_index[(3, 2)]), 2)
        self.assertEqual(geometry.obstacle_contact(.25, 0, .25), (3, 2, 0))

    def test_unknown_floor_gap_blocks_footprint_even_during_jump(self):
        cells = [[x, z] for x in range(-5, 8) for z in range(-5, 8) if not (4 <= x <= 5)]
        sample = scene()
        sample['floor']['cells_xz'] = cells
        doc = {'initial_position_grid_m': [.15, .35],
               'actions': [action(right=1, jump=True, dt=.25)]}
        result = fp.replay(sample, doc)
        player = result['steps'][0]['player']
        self.assertLess(player['grid_position_m'][0], .22)
        self.assertTrue(any(c['type'] == 'unknown_or_unsupported_floor' for c in player['contacts']))

    def test_replay_package_checker_recomputes_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_path, actions_path = root / 'builder/scene.json', root / 'actions.json'
            output = root / 'replay'
            run_path, checked_scene = authenticate_fake_scene(scene_path)
            builder_checks = []
            def counted_check(directory):
                builder_checks.append(Path(directory))
                return checked_scene(directory)
            actions_path.write_text(json.dumps({'actions': [action(forward=.2)]}))
            with patch.object(da3_scene_builder, 'check', side_effect=counted_check):
                fp.run(scene_path, actions_path, output)
                self.assertEqual(len(builder_checks), 1)
                self.assertTrue(fp.check(output)['passed'])
                self.assertEqual(len(builder_checks), 2)
                original_run = run_path.read_text()
                altered_run = json.loads(original_run)
                altered_run['status'] = 'forged'
                run_path.write_text(json.dumps(altered_run))
                self.assertFalse(fp.check(output)['passed'])
                run_path.write_text(original_run)
                record_path = output / 'replay.json'
                record = json.loads(record_path.read_text())
                record['steps'][0]['player']['upright'] = False
                record_path.write_text(json.dumps(record))
                self.assertFalse(fp.check(output)['passed'])
                for child in output.iterdir():
                    child.unlink()
                output.rmdir()
                fp.run(scene_path, actions_path, output)
                (output / 'unexpected.txt').write_text('extra')
                self.assertFalse(fp.check(output)['passed'])

    def test_production_run_rejects_standalone_unverified_scene_json(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_path, actions_path = root / 'scene.json', root / 'actions.json'
            scene_path.write_text(json.dumps(scene()))
            actions_path.write_text(json.dumps({'actions': [action()]}))
            with self.assertRaises((OSError, ValueError)):
                fp.run(scene_path, actions_path, root / 'replay')
            self.assertFalse((root / 'replay').exists())


if __name__ == '__main__':
    unittest.main()
