"""Synthetic contracts for independent per-frame SAM2 proposal packaging."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('multiview_proposals', HERE / 'multiview_proposals.py')
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


class FramewiseProposals(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'multi'
        self.source.mkdir()
        frames = []
        for i in range(8):
            name = f'frame-{i:02d}.ppm'
            path = self.source / name
            Image.new('RGB', (32, 24), (i, 20, 30)).save(path)
            frames.append({'file': name, 'sha256': mp.sha(path), 'tic': i + 1})
        manifest = {'schema': 'pwm.rgb-observation.v1', 'mode': 'sparse-multiview',
                    'camera': {'format': 'RGB24', 'width': 32, 'height': 24, 'fov_degrees': 90},
                    'frames': frames}
        (self.source / 'manifest.json').write_text(json.dumps(manifest))
        self.weights = self.root / 'weights'
        self.weights.mkdir()
        (self.weights / 'model.safetensors').write_bytes(b'synthetic weights')

    def provider(self, rgb, weights, output, device):
        with Image.open(rgb) as image:
            color = np.asarray(image)[0, 0]
        mask = np.zeros((1, 24, 32), dtype=bool)
        mask[0, 4:8, 5:9] = True
        np.savez_compressed(output, masks=mask, scores=np.array([0.75]),
                            points_xy=np.array([[6., 6.]], dtype=np.float32))
        return output

    def test_eight_ordered_frames_roundtrip_and_hash_validation(self):
        out = self.root / 'proposals'
        result = mp.run(self.source, self.weights, out, 'cpu', self.provider)
        self.assertTrue(result['passed'])
        doc = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(len(doc['frames']), 8)
        self.assertEqual([x['source_file'] for x in doc['frames']],
                         [f'frame-{i:02d}.ppm' for i in range(8)])
        self.assertEqual(doc['source_manifest_sha256'], mp.sha(self.source / 'manifest.json'))
        self.assertEqual(mp.check(out, self.source)['frame_count'], 8)
        with (out / 'frame-03.npz').open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            mp.check(out, self.source)

    def test_checker_rehashes_weights_and_rejects_nonfinite_timing(self):
        out = self.root / 'proposals'
        mp.run(self.source, self.weights, out, 'cpu', self.provider)
        doc_path = out / 'manifest.json'
        doc = json.loads(doc_path.read_text())
        doc['inference_seconds_total'] = float('nan')
        doc_path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'total inference timing'):
            mp.check(out, self.source)
        doc['inference_seconds_total'] = float('inf')
        doc_path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'total inference timing'):
            mp.check(out, self.source)
        doc['inference_seconds_total'] = 1.0
        doc['frames'][0]['inference_seconds'] = float('nan')
        doc_path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'per-frame inference timing'):
            mp.check(out, self.source)
        doc['frames'][0]['inference_seconds'] = float('inf')
        doc_path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'per-frame inference timing'):
            mp.check(out, self.source)
        doc['frames'][0]['inference_seconds'] = True
        doc_path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'per-frame inference timing'):
            mp.check(out, self.source)
        doc['frames'][0]['inference_seconds'] = 0.1
        doc_path.write_text(json.dumps(doc))
        (self.weights / 'model.safetensors').write_bytes(b'tampered weights')
        with self.assertRaisesRegex(ValueError, 'weights path or hash mismatch'):
            mp.check(out, self.source)

    def test_run_rejects_provider_output_path_escape(self):
        def escaping_provider(rgb, weights, output, device):
            self.provider(rgb, weights, output, device)
            return self.root / 'outside.npz'
        with self.assertRaisesRegex(ValueError, 'unexpected output path'):
            mp.run(self.source, self.weights, self.root / 'escaped', 'cpu', escaping_provider)

    def test_source_manifest_change_fails_check(self):
        out = self.root / 'proposals'
        mp.run(self.source, self.weights, out, 'cpu', self.provider)
        manifest = json.loads((self.source / 'manifest.json').read_text())
        manifest['frames'].reverse()
        (self.source / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'manifest hash mismatch'):
            mp.check(out, self.source)

    def test_non_multiview_and_wrong_frame_count_are_rejected(self):
        manifest_path = self.source / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['mode'] = 'single'
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'sparse-multiview'):
            mp.read_source(self.source)

    def tearDown(self):
        self.tmp.cleanup()


if __name__ == '__main__':
    unittest.main()
