import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.indoor_static import room_video_loop_graph as graph


def drifted_return():
    # A periodic camera path with 1 cm/frame systematic dead-reckoning bias.
    t = np.arange(71)
    truth = np.sin(t * np.pi / 20)
    poses = graph.matrices(np.column_stack((truth + .01*t, t*0, t*0)))
    edges = [dict(chained_world_to_camera=b.tolist(),
                  step_world_to_camera=(b @ np.linalg.inv(a)).tolist())
             for a, b in zip(poses, poses[1:])]
    loops = [dict(i=i, j=i+40, reason='verified', step=np.eye(3).tolist())
             for i in (0, 15, 30)]
    return truth, edges, loops


class LoopTest(unittest.TestCase):
    def test_return_correction(self):
        truth, edges, loops = drifted_return()
        result = graph.optimize(edges, loops)
        self.assertEqual(result['outcome'], 'loop_pose_diagnostic')
        rms = np.mean((np.array(result['poses'])[:, 0, 2]-truth)**2)**.5
        self.assertLess(rms, .15)

    def test_inconsistent_loop_abstains(self):
        _, edges, loops = drifted_return()
        loops[1]['step'][0][2] = 1.5
        result = graph.optimize(edges, loops)
        self.assertEqual(result['outcome'], 'abstained_insufficient_loops')
        self.assertEqual(loops[1]['reason'], 'uncorroborated')

    def test_retrieval_uses_distant_rgb(self):
        rng = np.random.default_rng(7)
        frames = [rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
                  .repeat(4, 0).repeat(4, 1).tobytes() for _ in range(46)]
        frames[45] = frames[0]
        proposals = graph.candidates(frames)
        self.assertTrue(all(p['j']-p['i'] >= 40 for p in proposals))
        self.assertEqual((proposals[0]['i'], proposals[0]['j']), (0, 45))
        self.assertEqual(proposals[0]['reason'], 'verified')

    def test_abstention(self):
        _, edges, loops = drifted_return()
        for few in ([], loops[:1]):
            result = graph.optimize(edges, few)
            self.assertEqual(result['outcome'], 'abstained_insufficient_loops')
            self.assertEqual(result['poses'][1:], [e['chained_world_to_camera'] for e in edges])

    def test_visual_alias_and_distinctive_views(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8).repeat(4, 0).repeat(4, 1)
        features = graph.describe(image)
        self.assertEqual(graph.verify(features, features)['reason'], 'verified')
        brick = np.tile(image[:24, :32], (10, 10, 1))
        false = graph.verify(graph.describe(brick), graph.describe(np.roll(brick, 8, axis=1)))
        self.assertEqual(false['reason'], 'insufficient_distinctive_spatial_support')

    def test_replay_detects_tampering(self):
        _, edges, loops = drifted_return()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'artifact.json').write_text(json.dumps(dict(source_path=tmp,
                frames=[{'tic': 1}], source_video_sha256='abc', edges=edges)))
            with patch.object(graph.vo, 'check', return_value={'passed': True}), patch.object(
                    graph.vo, 'authenticated_source', return_value=(None, None, None, [], [])), patch.object(
                    graph, 'candidates', side_effect=lambda _: copy.deepcopy(loops)):
                original = graph.compute(root)
                path = root/'graph.json'
                path.write_text(json.dumps(original))
                self.assertTrue(graph.check(root, path))
                for field in ('frames', 'proposals', 'poses'):
                    changed = copy.deepcopy(original)
                    changed[field].pop()
                    path.write_text(json.dumps(changed))
                    self.assertFalse(graph.check(root, path))
