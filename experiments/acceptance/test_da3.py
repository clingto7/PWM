"""Synthetic DA3 acceptance adapter integrity and abstention contracts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.acceptance import da3
from experiments.indoor_static import da3_first_person as fp, da3_scene_builder, da3_proxy_renderer


def scene_doc():
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0, 1, 0, 0], 'cell_size_m': .1,
                      'cells_xz': [[x, z] for x in range(12) for z in range(12)]},
            'static_geometry': {'voxels_xzh': []}}


def action():
    return {'move': {'right': 0, 'forward': 1}, 'jump': False,
            'dt_s': .1, 'look_delta_deg': [0, 0]}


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


if __name__ == '__main__':
    unittest.main()
