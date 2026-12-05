"""Focused CPU tests for independent multiview online artifact checks."""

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

from experiments.first_person.edenlive_online_check import check_multiview_object_events
from indoor_static import (da3_multiview_object_proxy_renderer as renderer_mod,
                           da3_multiview_object_replay as replay_mod)


class FixedRenderer:
    def __init__(self, _scene, _size):
        pass

    def render_object(self, _player, _obj):
        return Image.new('RGB', (5, 4), (7, 11, 13))


class MultiviewOnlineCheckerTests(unittest.TestCase):
    def fixture(self, root):
        scene_path, actions_path = root / 'scene.json', root / 'actions.json'
        scene_path.write_text(json.dumps({'camera': {'image_width': 5, 'image_height': 4}}))
        actions_doc = {'actions': [{'move': {'forward': 1}, 'dt_s': .1}]}
        actions_path.write_text(json.dumps(actions_doc))
        replay_run = root / 'replay'
        replay_run.mkdir()
        replay_path = replay_run / 'replay.json'
        replay_path.write_text('{}')
        proxy_path = root / 'proxy.json'
        proxy_path.write_text(json.dumps({'proxy': {'movable': True}}))
        expected = {'player': {'grid_position_m': [0, 0, 0]},
                    'object': {'position_grid_m': [1, 0, 1]},
                    'contacts': [{'type': 'player_clear'}]}
        record = {
            'actions_path': str(actions_path.resolve()),
            'actions_sha256': hashlib.sha256(actions_path.read_bytes()).hexdigest(),
            'proxy_path': str(proxy_path.resolve()),
            'scene_builder_run_path': '/fixture/scene-builder',
            'scene_builder_run_sha256': 'scene-builder-hash',
            'scene_dir_path': '/fixture/scene-dir', 'scene_run_sha256': 'scene-run-hash',
            'da3_run_path': '/fixture/da3', 'da3_run_sha256': 'da3-hash',
            'association_run_path': '/fixture/association', 'association_sha256': 'association-hash',
            'proposal_run_path': '/fixture/proposal', 'proposal_manifest_sha256': 'proposal-hash',
            'rgb_source_path': '/fixture/rgb', 'rgb_manifest_sha256': 'rgb-hash',
        }
        binding = {
            'mode': 'da3-multiview-object-session-v1',
            'scene_path': str(scene_path.resolve()),
            'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
            'actions_path': str(actions_path.resolve()),
            'actions_sha256': record['actions_sha256'],
            'replay_run_path': str(replay_run.resolve()),
            'replay_sha256': hashlib.sha256(replay_path.read_bytes()).hexdigest(),
            'proxy_path': str(proxy_path.resolve()),
            'proxy_sha256': hashlib.sha256(proxy_path.read_bytes()).hexdigest(),
            **{key: value for key, value in record.items() if key not in ('actions_path', 'actions_sha256', 'proxy_path')},
        }
        proxy_png = root / 'proxy' / '00000.png'
        proxy_png.parent.mkdir()
        FixedRenderer(None, None).render_object(None, None).save(proxy_png)
        event = {
            'index': 0, 'action': actions_doc['actions'][0], 'dt_s': .1,
            **expected, 'frame_time_s': .1, 'action_received_wall_s': 0.0,
            'player_object_wall_s': .001, 'proxy_render_wall_s': .002,
            'proxy_save_wall_s': .003, 'frame_wall_s': .006,
            'proxy_png': 'proxy/00000.png',
            'proxy_sha256': hashlib.sha256(proxy_png.read_bytes()).hexdigest(),
        }
        return scene_path, actions_path, actions_doc, replay_run, record, binding, [event], expected

    def patched(self, scene_path, replay_run, scene_doc, record, expected):
        return (patch.object(renderer_mod, '_verified', return_value=(
            scene_path.resolve(), replay_run.resolve(), scene_doc, scene_doc, record)),
            patch.object(renderer_mod, 'ObjectGridRenderer', FixedRenderer),
            patch.object(replay_mod, 'replay', return_value={'steps': [expected]}))

    def test_accepts_recomputed_object_event_pixels_and_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene, actions, actions_doc, replay_run, record, binding, events, expected = self.fixture(root)
            patches = self.patched(scene, replay_run, json.loads(scene.read_text()), record, expected)
            with patches[0], patches[1], patches[2]:
                check_multiview_object_events(root, scene, actions, actions_doc, events, binding)

    def test_rejects_bad_lineage_contact_state_or_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene, actions, actions_doc, replay_run, record, binding, events, expected = self.fixture(root)
            patches = self.patched(scene, replay_run, json.loads(scene.read_text()), record, expected)
            with patches[0], patches[1], patches[2]:
                bad_binding = dict(binding, actions_sha256='wrong')
                with self.assertRaisesRegex(ValueError, 'lineage'):
                    check_multiview_object_events(root, scene, actions, actions_doc, events, bad_binding)
                bad_event = dict(events[0], contacts=[])
                with self.assertRaisesRegex(ValueError, 'contact replay'):
                    check_multiview_object_events(root, scene, actions, actions_doc, [bad_event], binding)
                bad_event = dict(events[0], frame_wall_s=-1)
                with self.assertRaisesRegex(ValueError, 'timing'):
                    check_multiview_object_events(root, scene, actions, actions_doc, [bad_event], binding)


if __name__ == '__main__':
    unittest.main()
