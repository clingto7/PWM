"""Synthetic camera, observed-surface, contact, and integrity checks."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import da3_first_person
from da3_proxy_renderer import GridRenderer, check, run, UNKNOWN_RGB


def scene_fixture():
    floor = [[i, j] for i in range(-8, 9) for j in range(-8, 9)]
    wall = [[i, 3, h] for i in range(-8, 9) for h in range(26)]
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0.0, 1.0, 0.0, 0.0], 'cell_size_m': 0.1,
                      'cells_xz': floor},
            'static_geometry': {'voxels_xzh': wall}}


def player(yaw=0.0, pitch=0.0, foot=0.0, u=0.05, v=0.05):
    return {'grid_position_m': [u, foot, v], 'yaw_deg': yaw, 'pitch_deg': pitch,
            'eye_height_m': 1.6}


class DA3ProxyRendererTest(unittest.TestCase):
    def test_yaw_and_pitch_change_camera_rays_without_extending_geometry(self):
        renderer = GridRenderer(scene_fixture(), size=(41, 31), hfov_degrees=70)
        forward = np.asarray(renderer.render(player(0, 0)))
        turned = np.asarray(renderer.render(player(180, 0)))
        upward = np.asarray(renderer.render(player(0, 80)))
        # Forward faces the measured voxel wall; turning around or looking up
        # sees only the declared unknown background, never inferred room walls.
        self.assertTrue(np.any(forward[14:17, 19:22] != UNKNOWN_RGB))
        self.assertTrue(np.all(turned == UNKNOWN_RGB))
        self.assertTrue(np.all(upward[15, 20] == UNKNOWN_RGB))

        # A +90 degree replay turn looks along +u, matching its forward move.
        side_scene = scene_fixture()
        side_scene['static_geometry']['voxels_xzh'] = [
            [3, j, h] for j in range(-8, 9) for h in range(26)]
        side_renderer = GridRenderer(side_scene, size=(41, 31), hfov_degrees=70)
        turned_toward_panel = np.asarray(side_renderer.render(player(90, 0)))
        forward_away_from_panel = np.asarray(side_renderer.render(player(0, 0)))
        self.assertTrue(np.any(turned_toward_panel[14:17, 19:22] != UNKNOWN_RGB))
        self.assertTrue(np.all(forward_away_from_panel[15, 20] == UNKNOWN_RGB))

        floor_only = scene_fixture()
        floor_only['static_geometry']['voxels_xzh'] = []
        replay = da3_first_person.replay(floor_only, {'actions': [
            {'dt_s': 0.1, 'move': {'forward': 1}, 'look_delta_deg': [90, 0]}]})
        before = replay['initial']['grid_position_m']
        after = replay['steps'][0]['player']
        self.assertAlmostEqual(after['grid_position_m'][0] - before[0], 0.3)
        self.assertAlmostEqual(after['grid_position_m'][2], before[2])
        self.assertEqual(after['yaw_deg'], 90.0)

    def test_supported_floor_is_visible_only_where_observed_and_contact_height_matters(self):
        scene = scene_fixture()
        scene['static_geometry']['voxels_xzh'] = []
        renderer = GridRenderer(scene, size=(41, 31), hfov_degrees=70)
        grounded = np.asarray(renderer.render(player(pitch=-45, foot=0)))
        raised = np.asarray(renderer.render(player(pitch=-45, foot=1.2)))
        self.assertTrue(np.any(grounded[20:, :] != UNKNOWN_RGB))
        self.assertTrue(np.any(raised[20:, :] == UNKNOWN_RGB))
        # A hole stays unknown: the renderer colors only recorded floor cells.
        scene['floor']['cells_xz'] = [[0, 0]]
        partial = np.asarray(GridRenderer(scene, size=(41, 31), hfov_degrees=70)
                             .render(player(pitch=-45)))
        self.assertGreater(int(np.count_nonzero(partial == UNKNOWN_RGB)),
                           int(np.count_nonzero(grounded == UNKNOWN_RGB)))

    def test_floor_surface_wins_over_a_voxel_behind_it_on_the_same_ray_interval(self):
        scene = scene_fixture()
        scene['floor']['cells_xz'] = [[0, 0]]
        scene['static_geometry']['voxels_xzh'] = [[0, 0, -10]]
        renderer = GridRenderer(scene, size=(41, 31), hfov_degrees=70)
        image = np.asarray(renderer.render(player(pitch=-89)))
        self.assertTrue(np.all(image[15, 20] != UNKNOWN_RGB))
        # Floor pixels use a neutral gray around 132, while voxel pixels are
        # brighter; a below-floor voxel must not occlude the nearer floor hit.
        self.assertLess(int(image[15, 20, 0]), 140)
        self.assertEqual(int(image[15, 20, 1]) - int(image[15, 20, 0]), 4)

    def test_verified_run_manifest_inventory_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene_run, replay_run = root / 'scene', root / 'replay'
            scene_run.mkdir(); replay_run.mkdir()
            scene_path = scene_run / 'scene.json'
            scene_path.write_text(json.dumps(scene_fixture(), sort_keys=True))
            (scene_run / 'run.json').write_text('{}')
            actions = root / 'actions.json'
            actions.write_text(json.dumps({'actions': [{'dt_s': .1}]}))
            replay_path = replay_run / 'replay.json'
            replay_path.write_text(json.dumps({'scene_path': str(scene_path),
                'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                'actions_path': str(actions),
                'actions_sha256': hashlib.sha256(actions.read_bytes()).hexdigest(),
                'steps': [{'index': 0, 'action': {'dt_s': .1}, 'player': player()}]}, sort_keys=True))
            output = root / 'proxy'
            with patch('da3_proxy_renderer.da3_scene_builder.check', return_value={}), \
                 patch('da3_proxy_renderer.da3_first_person.check', return_value={'passed': True}):
                result = run(scene_run, replay_run, output, size=(17, 13))
                self.assertEqual(len(result['frames']), 1)
                self.assertTrue(check(output)['passed'])
                expected = {'manifest.json', 'render.json', '00000.png'}
                self.assertEqual({path.name for path in output.iterdir()}, expected)
                (output / '00000.png').write_bytes((output / '00000.png').read_bytes() + b'tamper')
                self.assertFalse(check(output)['checks']['output_hashes'])
                (output / 'extra.bin').write_bytes(b'extra')
                self.assertFalse(check(output)['checks']['output_inventory'])


if __name__ == '__main__':
    unittest.main()
