import unittest

import numpy as np

from .room_video_fusion import project


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[160, 0, 160], [0, 160, 120], [0, 0, 1]])
        # Model units are half the true z depth for a horizontal floor.
        self.depth = np.broadcast_to(128 / np.maximum(np.arange(240)[:, None]-120, 1), (240, 320)).copy()
        self.mask = np.zeros_like(self.depth, dtype=bool)

    def test_world_transform_and_mask(self):
        pose = np.array([[0, -1, 2], [1, 0, 3], [0, 0, 1]])
        self.mask[4, 4] = True
        cloud, record = project(self.depth, self.k, pose, self.mask)
        self.assertEqual(len(cloud), 40*30-1)
        self.assertAlmostEqual(record['scale'], 2)
        # Last pixel at (316,236), world x = camera z - 3, world z = 2 - camera x.
        z = 256/116
        np.testing.assert_allclose(cloud[-1], [z-3, 0, 2-z*156/160], atol=1e-6)

    def test_mask_loses_support(self):
        self.mask[:, :80] = True
        with self.assertRaisesRegex(ValueError, 'coverage'):
            project(self.depth, self.k, np.eye(3), self.mask)

    def test_held_out_columns_reject_bad_depth(self):
        self.depth[:, 12::16] *= 2
        with self.assertRaisesRegex(ValueError, 'residual'):
            project(self.depth, self.k, np.eye(3), self.mask)

    def test_checked_windows_to_cloud_and_tamper(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from . import room_video_fusion as fusion

        chosen = fusion.pilot.select_indices(302)
        indices = fusion.pilot.plan_windows(chosen)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poses = {'source_video_sha256': 'video', 'source_manifest_sha256': 'manifest',
                     'frames': [{'tic': i + 1, 'time_seconds': (i + 1) / 35,
                                 'source_rgb_sha256': 'a' * 64} for i in range(302)],
                     'edges': [{'chained_world_to_camera': np.eye(3).tolist()}]*301}
            (root/'artifact.json').write_text(json.dumps(poses))
            model = {'source': {'video_sha256': 'video', 'manifest_sha256': 'manifest'},
                     'windows': []}
            for i, frames in enumerate(indices):
                folder = root/'windows'/f'{i:03d}'/'observation'
                folder.mkdir(parents=True)
                (folder/'run.json').write_text('{"input":{"manifest_sha256":"rgb"}}')
                model['windows'].append({'selected_source_indices': frames, 'rgb_manifest_sha256': 'rgb'})
                np.savez_compressed(folder/'prediction.npz', depth=[self.depth]*len(frames),
                                    intrinsics=[self.k]*len(frames))
            (root/'manifest.json').write_text(json.dumps(model))
            audit = {'passed': True, 'outcome': 'pose_diagnostic_complete'}
            out = root/'result'
            with patch.object(fusion.vo, 'check', return_value=audit), patch.object(
                    fusion.pilot, 'check', return_value=model):
                fusion.execute('run', root, root, out)
                self.assertEqual(fusion.execute('check', root, root, out)['frames'], len(chosen))
                points = np.load(out/'xyz.npy')
                points[-1, 2] += 1
                np.save(out/'xyz.npy', points)
                with self.assertRaisesRegex(ValueError, 'differs'):
                    fusion.execute('check', root, root, out)
                model['windows'][0]['rgb_manifest_sha256'] = 'another frame sequence'
                with self.assertRaisesRegex(ValueError, 'input differs'):
                    fusion.execute('check', root, root, out)
