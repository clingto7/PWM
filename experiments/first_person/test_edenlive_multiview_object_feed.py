"""CPU-only checks for the incremental multiview object model feed."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'indoor_static'))
sys.path.insert(0, str(HERE.parent / 'indoor_objects'))
sys.path.insert(0, str(HERE))
import edenlive_online as online
from test_edenlive_online import Ops


class Session:
    def __init__(self, _scene, _shape, _proxy, actions):
        self.actions = actions['actions']
        self.index = 0
        self.state = {'grid_position_m': [0.0, 0.0, 0.0]}

    def advance(self, action):
        assert action == self.actions[self.index]
        self.index += 1
        player = {'grid_position_m': [float(self.index), 0.0, 0.0]}
        obj = {'position_grid_m': [float(self.index), 0.0, 1.0]}
        self.state = player
        return {'player': player, 'object': obj,
                'contacts': [{'type': 'player_object_contact', 'step': self.index}]}


class Renderer:
    rendered = []

    def __init__(self, _scene, _size):
        pass

    def render_object(self, player, obj):
        self.rendered.append((player.copy(), obj.copy()))
        return Image.new('RGB', (8, 6), (int(player['grid_position_m'][0]), 0, 0))


class MultiviewFeedTests(unittest.TestCase):
    def setup_inputs(self, root):
        scene_path, actions_path = root / 'scene.json', root / 'actions.json'
        scene = {'camera': {'image_width': 8, 'image_height': 6}, 'test': 'scene'}
        actions = {'actions': [{'move': {'forward': i}, 'dt_s': .1} for i in range(9)]}
        scene_path.write_text(json.dumps(scene))
        actions_path.write_text(json.dumps(actions))
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        record = {
            'scene_path': str(scene_path.resolve()), 'scene_sha256': digest(scene_path),
            'actions_path': str(actions_path.resolve()), 'actions_sha256': digest(actions_path),
            'proxy_path': str((root / 'proxy.json').resolve()),
            'proxy_sha256': 'proxy-hash', 'steps': [{} for _ in actions['actions']],
            'scene_builder_run_path': '/fixture/scene-run', 'scene_builder_run_sha256': 'scene-run-hash',
            'scene_dir_path': '/fixture/scene-dir', 'scene_run_sha256': 'scene-dir-hash',
            'da3_run_path': '/fixture/da3-run', 'da3_run_sha256': 'da3-hash',
            'association_run_path': '/fixture/association', 'association_sha256': 'association-hash',
            'proposal_run_path': '/fixture/proposal', 'proposal_manifest_sha256': 'proposal-hash',
            'rgb_source_path': '/fixture/rgb', 'rgb_manifest_sha256': 'rgb-hash',
        }
        (root / 'proxy.json').write_text(json.dumps({'proxy': {'movable': True}}))
        (root / 'replay').mkdir()
        (root / 'replay' / 'replay.json').write_text('{}')
        return scene_path, actions_path, scene, actions, record

    def test_model_callback_drives_only_requested_live_object_frames(self):
        from indoor_static import (da3_multiview_object_proxy_renderer as renderer_mod,
                                   da3_multiview_object_replay as replay_mod)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_path, actions_path, scene, actions, record = self.setup_inputs(root)
            Renderer.rendered = []
            replay_result = (scene_path.resolve(), (root / 'replay').resolve(), scene,
                             scene, record)
            with patch.object(renderer_mod, '_verified', return_value=replay_result), \
                 patch.object(renderer_mod, 'ObjectGridRenderer', Renderer), \
                 patch.object(replay_mod, 'ObjectPlayerSession', Session):
                feed = online.DA3MultiviewObjectFeed(scene, actions, root / 'feed',
                    scene_path=scene_path, actions_path=actions_path,
                    replay_run=root / 'replay', resize_rgb=lambda image: image,
                    tensor_ops=Ops)

                def model_runner(model_feed):
                    self.assertEqual(model_feed.next_frame, 0)
                    condition = model_feed.chunk(0, 1)
                    self.assertEqual(model_feed.next_frame, 1)
                    self.assertEqual(len(Renderer.rendered), 1)
                    self.assertEqual(Renderer.rendered[0][1]['position_grid_m'][0], 1.0)
                    self.assertEqual(model_feed.events[0]['contacts'][0]['step'], 1)
                    self.assertGreaterEqual(model_feed.events[0]['player_object_wall_s'], 0)
                    self.assertGreaterEqual(model_feed.events[0]['proxy_render_wall_s'], 0)
                    self.assertGreaterEqual(model_feed.events[0]['frame_wall_s'], 0)
                    self.assertEqual(model_feed.events[0]['frame_time_s'], .1)
                    self.assertEqual(condition.values[0].image.size, (8, 6))

                model_runner(feed)
                self.assertEqual(feed.next_frame, 1)
                feed.finish()
                self.assertEqual(feed.next_frame, len(actions['actions']))
                self.assertEqual(len(Renderer.rendered), len(actions['actions']))
                self.assertEqual(feed.events[0]['object']['position_grid_m'][0], 1.0)
                self.assertEqual(feed.lineage['actions_sha256'], record['actions_sha256'])

    def test_rejects_replay_bound_to_different_actions(self):
        from indoor_static import da3_multiview_object_proxy_renderer as renderer_mod
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_path, actions_path, scene, actions, record = self.setup_inputs(root)
            record['actions_path'] = str((root / 'other-actions.json').resolve())
            replay_result = (scene_path.resolve(), (root / 'replay').resolve(), scene,
                             scene, record)
            with patch.object(renderer_mod, '_verified', return_value=replay_result):
                with self.assertRaisesRegex(ValueError, 'different action input'):
                    online.DA3MultiviewObjectFeed(scene, actions, root / 'feed',
                        scene_path=scene_path, actions_path=actions_path,
                        replay_run=root / 'replay', resize_rgb=lambda image: image,
                        tensor_ops=Ops)


if __name__ == '__main__':
    unittest.main()
