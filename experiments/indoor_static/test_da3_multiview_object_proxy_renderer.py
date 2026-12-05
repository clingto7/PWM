"""Visibility and integrity checks for deterministic multiview object frames."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.indoor_static import da3_multiview_object_proxy_renderer as renderer


def scene(wall=False):
    voxels = [[i, 3, h] for i in range(-8, 9) for h in range(26)] if wall else []
    return {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'floor': {'plane': [0, 1, 0, 0], 'cell_size_m': .1,
                      'cells_xz': [[i, j] for i in range(-8, 9) for j in range(-8, 9)]},
            'static_geometry': {'voxels_xzh': voxels}}


def player():
    return {'grid_position_m': [.05, 0., .05], 'yaw_deg': 0., 'pitch_deg': 0., 'eye_height_m': 1.6}


def obj(v):
    return {'position_grid_m': [.05, 0., v], 'dimensions_m': [.8, 1.6, .2]}


class MultiviewObjectProxyRendererTests(unittest.TestCase):
    def test_box_appears_and_nearer_wall_occludes_it(self):
        plain = renderer.ObjectGridRenderer(scene(), (41, 31), 70)
        image = np.asarray(plain.render_object(player(), obj(1.5)))
        self.assertTrue(np.any(np.all(image == renderer.OBJECT_RGB, axis=2)))
        blocked = renderer.ObjectGridRenderer(scene(True), (41, 31), 70)
        image = np.asarray(blocked.render_object(player(), obj(4.0)))
        self.assertFalse(np.any(np.all(image == renderer.OBJECT_RGB, axis=2)))

    def test_runtime_scene_removes_only_checked_residual_voxels(self):
        data = scene(); data['static_geometry']['voxels_xzh'] = [[0, 0, 0], [1, 0, 0]]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); scene_path=root/'scene.json'; replay_run=root/'replay'; replay_run.mkdir()
            proxy_path=root/'proxy.json'; scene_path.write_text(json.dumps(data))
            proxy_doc={'proxy':{'residual_object_voxels_xzh':[[0,0,0]]}}
            proxy_path.write_text(json.dumps(proxy_doc))
            record={'scene_path':str(scene_path),'scene_sha256':renderer.sha(scene_path),
                    'proxy_path':str(proxy_path),'proxy_sha256':renderer.sha(proxy_path)}
            (replay_run/'replay.json').write_text(json.dumps(record))
            with patch.object(renderer.replay_mod,'check',return_value={'passed':True}):
                *_,runtime,_=renderer._verified(scene_path,replay_run)
            self.assertEqual(runtime['static_geometry']['voxels_xzh'], [[1,0,0]])

    def test_manifest_detects_frame_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out/'00000.png').write_bytes(b'frame')
            (out/'render.json').write_text(json.dumps({'schema':renderer.SCHEMA,'frames':[{'index':0}],
                'scene_path':'/missing/scene.json','replay_run_dir':'/missing/replay'}))
            (out/'manifest.json').write_text(json.dumps({'schema':renderer.SCHEMA,'outputs_sha256':{'render.json':'bad','00000.png':'bad'}}))
            result=renderer.check(out)
            self.assertFalse(result['passed'])
            self.assertFalse(result['checks']['output_hashes'])


if __name__ == '__main__':
    unittest.main()
