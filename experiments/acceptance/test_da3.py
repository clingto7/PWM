"""Synthetic DA3 acceptance adapter integrity and abstention contracts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.acceptance import da3
from experiments.indoor_static import da3_first_person as fp, da3_scene_builder, da3_proxy_renderer
from experiments.indoor_static import da3_object_replay
from experiments.indoor_static import da3_multiview_object_replay
from experiments.indoor_static import da3_multiview_object_proxy_renderer


def scene_doc():
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0, 1, 0, 0], 'cell_size_m': .1,
                      'cells_xz': [[x, z] for x in range(12) for z in range(12)]},
            'static_geometry': {'voxels_xzh': []}}


def action():
    return {'move': {'right': 0, 'forward': 1}, 'jump': False,
            'dt_s': .1, 'look_delta_deg': [0, 0]}


def make_scene_run(path, doc=None):
    path.mkdir()
    (path/'scene.json').write_text(json.dumps(doc or scene_doc(), sort_keys=True))
    (path/'visual.obj').write_text('v 0 0 0\n')
    (path/'collision.obj').write_text('v 0 0 0\n')
    record = {'schema': 'pwm.da3-indoor-static-scene-run.v1', 'status': 'complete',
              'outputs': {n: fp.sha(path/n) for n in ('scene.json', 'visual.obj', 'collision.obj')}}
    (path/'run.json').write_text(json.dumps(record))
    return record


class DA3AcceptanceTest(unittest.TestCase):
    def test_tampered_replay_intermediate_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_run, replay_run, proxy_run = root/'scene', root/'replay', root/'proxy'
            scene_run.mkdir(); replay_run.mkdir(); proxy_run.mkdir()
            scene_path = scene_run/'scene.json'
            scene_path.write_text(json.dumps(scene_doc()))
            (scene_run/'visual.obj').write_text('v 0 0 0\n')
            (scene_run/'collision.obj').write_text('v 0 0 0\n')
            record = {'schema': 'pwm.da3-indoor-static-scene-run.v1', 'status': 'complete',
                      'outputs': {n: fp.sha(scene_run/n) for n in ('scene.json', 'visual.obj', 'collision.obj')}}
            (scene_run/'run.json').write_text(json.dumps(record))
            actions = root/'actions.json'; actions.write_text(json.dumps({'actions': [action()]}))

            def fake_scene_check(path):
                return record
            with patch.object(da3_scene_builder, 'check', side_effect=fake_scene_check):
                fp.run(scene_path, actions, replay_run)
                # Exercise a production replay whose manifest has been updated after tampering.
                replay_path = replay_run/'replay.json'
                altered = json.loads(replay_path.read_text())
                altered['steps'][0]['player']['grid_position_m'][0] += .2
                replay_path.write_text(json.dumps(altered, sort_keys=True, indent=2) + '\n')
                manifest = json.loads((replay_run/'manifest.json').read_text())
                manifest['outputs_sha256']['replay.json'] = fp.sha(replay_path)
                (replay_run/'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
                with patch.object(da3_proxy_renderer, 'check', return_value={'passed': True}):
                    result = da3.evaluate(scene_run, replay_run, proxy_run)
            self.assertFalse(result['valid'])
            self.assertIn('replay checker rejected', result['errors'][0])

    def test_missing_heldout_and_landmarks_are_reported_unobserved(self):
        # The evaluator's status vocabulary is explicit: absent independent
        # observations never become a pass or a fabricated landmark result.
        self.assertEqual(da3._observation('unobserved')['status'], 'unobserved')

    def test_forged_matching_heldout_route_remains_unobserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_run, replay_run, proxy_run = [root/name for name in ('scene', 'replay', 'proxy')]
            record = make_scene_run(scene_run)
            actions = root/'actions.json'; actions.write_text(json.dumps({'actions': [action()]}))
            diagnostics = root/'diagnostics.json'
            diagnostics.write_text(json.dumps({
                'schema': 'pwm.da3-heldout-engine-diagnostics.v1', 'independent': True,
                'scene_sha256': fp.sha(scene_run/'scene.json'),
                'da3_route': [{'grid_position_m': [.4, 0, .4]}, {'grid_position_m': [.5, 0, .5]}]}))
            with patch.object(da3_scene_builder, 'check', return_value=record):
                fp.run(scene_run/'scene.json', actions, replay_run)
                da3_proxy_renderer.run(scene_run, replay_run, proxy_run, size=(9, 7))
                result = da3.evaluate(scene_run, replay_run, proxy_run,
                                      heldout_diagnostics=diagnostics)
            self.assertTrue(result['valid'], result['errors'])
            self.assertEqual(result['observations']['heldout_route']['status'], 'unobserved')
            self.assertIn('checker is unavailable', result['observations']['heldout_route']['detail'])
            self.assertEqual(result['hashes']['heldout_diagnostics_sha256'], fp.sha(diagnostics))

    def test_object_displacement_requires_checked_contact_and_uses_grid_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_run, replay_run, proxy_run, object_run = [root/name for name in
                ('scene', 'replay', 'proxy', 'object')]
            record = make_scene_run(scene_run)
            actions = root/'actions.json'
            actions.write_text(json.dumps({'actions': [action()]}))
            object_run.mkdir()
            object_doc = {'scene_sha256': fp.sha(scene_run/'scene.json'),
                          'actions_sha256': fp.sha(actions),
                          'initial': {'object': {'position_grid_m': [0., 0., 0.]}},
                          'steps': [{'object': {'position_grid_m': [.2, 0., 0.]},
                                     'contacts': [{'type': 'player_object_contact'}]}]}
            (object_run/'replay.json').write_text(json.dumps(object_doc))
            with patch.object(da3_scene_builder, 'check', return_value=record):
                fp.run(scene_run/'scene.json', actions, replay_run)
                da3_proxy_renderer.run(scene_run, replay_run, proxy_run, size=(9, 7))
                with patch.object(da3_scene_builder, 'check', return_value=record), \
                     patch.object(da3_object_replay, 'check', return_value={'passed': True}) as checker:
                    result = da3.evaluate(scene_run, replay_run, proxy_run,
                                          object_replay_run=object_run)
            checker.assert_called_once_with(object_run)
            self.assertTrue(result['valid'], result['errors'])
            self.assertEqual(result['observations']['object_contact_displacement']['status'], 'observed')
            object_doc['steps'][0]['contacts'] = []
            (object_run/'replay.json').write_text(json.dumps(object_doc))
            with patch.object(da3_scene_builder, 'check', return_value=record), \
                 patch.object(da3_object_replay, 'check', return_value={'passed': True}) as checker:
                result = da3.evaluate(scene_run, replay_run, proxy_run,
                                      object_replay_run=object_run)
            checker.assert_called_once_with(object_run)
            self.assertEqual(result['observations']['object_contact_displacement']['status'], 'unobserved')

    def test_independently_checked_replay_from_another_scene_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_a, scene_b = root/'scene-a', root/'scene-b'
            replay_b, proxy_b = root/'replay-b', root/'proxy-b'
            record_a = make_scene_run(scene_a)
            record_b = make_scene_run(scene_b, {**scene_doc(), 'floor': {
                **scene_doc()['floor'], 'cells_xz': [[x, z] for x in range(13) for z in range(12)]}})
            actions = root/'actions.json'; actions.write_text(json.dumps({'actions': [action()]}))
            records = {scene_a.resolve(): record_a, scene_b.resolve(): record_b}
            def scene_check(path): return records[Path(path).resolve()]
            with patch.object(da3_scene_builder, 'check', side_effect=scene_check):
                fp.run(scene_b/'scene.json', actions, replay_b)
                da3_proxy_renderer.run(scene_b, replay_b, proxy_b, size=(9, 7))
                result = da3.evaluate(scene_a, replay_b, proxy_b)
            self.assertFalse(result['valid'])
            self.assertIn('replay scene lineage differs', result['errors'][0])

    def test_checked_multiview_replay_reports_contact_idle_and_static_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_run, replay_run, proxy_run, object_run = [root/name for name in
                ('scene', 'replay', 'proxy', 'multiview-object')]
            record = make_scene_run(scene_run)
            actions = root/'actions.json'
            actions.write_text(json.dumps({'actions': [action()]}))
            object_run.mkdir()
            object_doc = {
                'scene_path': str((scene_run/'scene.json').resolve()),
                'scene_sha256': fp.sha(scene_run/'scene.json'),
                'proxy_path': str((root/'proxy-artifact.json').resolve()),
                'actions_sha256': fp.sha(actions), 'proxy_sha256': 'proxy-hash',
                'association_sha256': 'association-hash',
                'proposal_manifest_sha256': 'proposal-hash', 'rgb_manifest_sha256': 'rgb-hash',
                'initial': {'object': {'position_grid_m': [0., 0., 0.]}},
                'steps': [
                    {'action': {'move': {'right': 0, 'forward': 0}, 'jump': False},
                     'player': {'contacts': []},
                     'object': {'position_grid_m': [0., 0., 0.]}, 'contacts': []},
                    {'action': {'move': {'right': 1, 'forward': 0}, 'jump': False},
                     'player': {'contacts': []},
                     'object': {'position_grid_m': [.2, 0., 0.]},
                     'contacts': [{'type': 'player_object_contact'},
                                  {'type': 'static_scene_contact'}]},
                ]}
            (root/'proxy-artifact.json').write_text('{}')
            (object_run/'replay.json').write_text(json.dumps(object_doc))
            frames_run = root/'frames'; frames_run.mkdir()
            frames_doc = {'scene_sha256': fp.sha(scene_run/'scene.json'),
                          'replay_sha256': fp.sha(object_run/'replay.json'),
                          'proxy_path': object_doc['proxy_path'], 'proxy_sha256': 'proxy-hash',
                          'frames': [{'index': 0}, {'index': 1}]}
            (frames_run/'render.json').write_text(json.dumps(frames_doc))
            with patch.object(da3_scene_builder, 'check', return_value=record):
                fp.run(scene_run/'scene.json', actions, replay_run)
                da3_proxy_renderer.run(scene_run, replay_run, proxy_run, size=(9, 7))
                with patch.object(da3_multiview_object_replay, 'check', return_value={'passed': True}) as checker, \
                     patch.object(da3_multiview_object_proxy_renderer, 'check', return_value={'passed': True}) as frames_checker:
                    result = da3.evaluate(scene_run, replay_run, proxy_run,
                        multiview_object_replay_run=object_run,
                        multiview_object_frames_run=frames_run)
            checker.assert_called_once_with(object_run)
            frames_checker.assert_called_once_with(frames_run)
            self.assertTrue(result['valid'], result['errors'])
            self.assertEqual(result['hashes']['multiview_object_inputs']['proposal_manifest_sha256'], 'proposal-hash')
            self.assertEqual(result['observations']['object_contact_displacement']['detail']['horizontal_displacement_m'], [.2])
            self.assertEqual(result['observations']['object_idle_stability']['status'], 'observed')
            self.assertEqual(result['observations']['blocked_static_object_contacts']['detail']['contact_steps'], 1)
            self.assertEqual(result['observations']['static_obstruction_contact']['detail'],
                             {'contact_steps': 0, 'source': 'multiview_object_replay_runtime_collision'})
            self.assertEqual(result['hashes']['multiview_object_frames_inputs']['replay_sha256'], fp.sha(object_run/'replay.json'))
            self.assertEqual(result['observations']['multiview_object_frame_count']['detail']['frame_count'], 2)

            frames_doc['replay_sha256'] = 'mismatched-replay'
            (frames_run/'render.json').write_text(json.dumps(frames_doc))
            with patch.object(da3_scene_builder, 'check', return_value=record), \
                 patch.object(da3_multiview_object_replay, 'check', return_value={'passed': True}), \
                 patch.object(da3_multiview_object_proxy_renderer, 'check', return_value={'passed': True}):
                result = da3.evaluate(scene_run, replay_run, proxy_run,
                    multiview_object_replay_run=object_run,
                    multiview_object_frames_run=frames_run)
            self.assertFalse(result['valid'])
            self.assertIn('frames lineage differs', result['errors'][0])

    def test_multiview_frames_require_multiview_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_run, replay_run, proxy_run = [root/name for name in ('scene', 'replay', 'proxy')]
            record = make_scene_run(scene_run)
            actions = root/'actions.json'; actions.write_text(json.dumps({'actions': [action()]}))
            frames_run = root/'frames'; frames_run.mkdir()
            with patch.object(da3_scene_builder, 'check', return_value=record):
                fp.run(scene_run/'scene.json', actions, replay_run)
                da3_proxy_renderer.run(scene_run, replay_run, proxy_run, size=(9, 7))
                result = da3.evaluate(scene_run, replay_run, proxy_run,
                                      multiview_object_frames_run=frames_run)
            self.assertFalse(result['valid'])
            self.assertIn('require --multiview-object-replay-run', result['errors'][0])

    def test_multiview_mode_fails_closed_when_checker_rejects_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_run, replay_run, proxy_run = [root/name for name in ('scene', 'replay', 'proxy')]
            record = make_scene_run(scene_run)
            actions = root/'actions.json'; actions.write_text(json.dumps({'actions': [action()]}))
            object_run = root/'multiview-object'; object_run.mkdir()
            with patch.object(da3_scene_builder, 'check', return_value=record):
                fp.run(scene_run/'scene.json', actions, replay_run)
                da3_proxy_renderer.run(scene_run, replay_run, proxy_run, size=(9, 7))
                with patch.object(da3_multiview_object_replay, 'check', return_value={'passed': False}):
                    result = da3.evaluate(scene_run, replay_run, proxy_run,
                        multiview_object_replay_run=object_run)
            self.assertFalse(result['valid'])
            self.assertIn('checker rejected', result['errors'][0])


if __name__ == '__main__':
    unittest.main()
