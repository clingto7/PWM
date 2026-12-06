import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.indoor_objects import da3_multiview_lowpoly as lowpoly


class MultiviewLowpolyTests(unittest.TestCase):
    def fixture(self, root):
        assoc, proposals, rgb, da3, scene, proxy_json = [root / x for x in
            ('assoc', 'proposals', 'rgb', 'da3', 'scene', 'proxy.json')]
        for path in (assoc, proposals, rgb, da3, scene): path.mkdir(parents=True)
        image = np.zeros((32, 32, 3), dtype=np.uint8); image[8:24, 9:23] = [220, 30, 50]
        Image.fromarray(image).save(rgb / 'frame.png')
        rgb_doc = {'schema':'pwm.rgb-observation.v1','frames':[{'file':'frame.png','sha256':lowpoly.sha(rgb/'frame.png')} ]}
        (rgb/'manifest.json').write_text(json.dumps(rgb_doc))
        mask = np.zeros((32,32),bool); mask[8:24,9:23]=True
        np.savez_compressed(proposals/'frame-00.npz', masks=np.stack([mask]))
        pdoc={'schema':'pwm.sam2-framewise-proposals.v1','frames':[{'file':'frame-00.npz','sha256':lowpoly.sha(proposals/'frame-00.npz')} ]}
        (proposals/'manifest.json').write_text(json.dumps(pdoc))
        member={'frame_index':0,'proposal_index':0,'mask_sha256':'unused'}
        (assoc/'association.json').write_text(json.dumps({'selected':{'members':[member]}}))
        (da3/'x').write_text(''); (scene/'x').write_text('')
        lineage={'selected_members':[{'frame_index':0,'proposal_mask_sha256':__import__('hashlib').sha256(np.packbits(mask.reshape(-1),bitorder='little').tobytes()).hexdigest()}]}
        proxy_doc={'mask_lineage':lineage,'proxy':{'dimensions_m':[1.,2.,3.],'center_world_m':[4.,5.,6.],
            'collision_mesh':{'type':'box','dimensions_m':[1.,2.,3.],'center_world_m':[4.,5.,6.]}}}
        proxy_json.write_text(json.dumps(proxy_doc))
        return assoc,proposals,rgb,da3,scene,proxy_json

    def run_stage(self, root, provider=None):
        assoc,proposals,rgb,da3,scene,proxy_json=self.fixture(root)
        with patch.object(lowpoly.proxy,'check',return_value={'status':'complete'}):
            result=lowpoly.build(assoc,proposals,rgb,da3,scene,proxy_json,root/'out',provider_fn=provider)
        return result, (assoc,proposals,rgb,da3,scene,proxy_json)

    def test_missing_provider_keeps_box_fallback_and_records_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); result,inputs=self.run_stage(root)
            self.assertEqual(result['status'],'fallback')
            self.assertEqual(result['visual']['type'],'box')
            self.assertIn('unavailable',result['failure'])
            with patch.object(lowpoly.proxy,'check',return_value={'status':'complete'}):
                self.assertEqual(lowpoly.check(root/'out',*inputs)['status'],'complete')
                (root/'out/extra.txt').write_text('unexpected')
                self.assertEqual(lowpoly.check(root/'out',*inputs)['status'],'failed')

    def test_existing_v1_fallback_remains_checkable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); record, inputs = self.run_stage(root)
            record['schema'] = lowpoly.LEGACY_SCHEMA
            (root/'out/artifact.json').write_text(json.dumps(record))
            with patch.object(lowpoly.proxy, 'check', return_value={'status':'complete'}):
                self.assertEqual(lowpoly.check(root/'out', *inputs)['status'], 'complete')

    def test_invalid_association_proposal_index_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs=self.fixture(root)
            assoc,proposals,rgb,da3,scene,proxy_json=inputs
            (assoc/'association.json').write_text(json.dumps({'selected':{'members':[
                {'frame_index':0,'proposal_index':32}]}}))
            with patch.object(lowpoly.proxy,'check',return_value={'status':'complete'}):
                with self.assertRaisesRegex(ValueError,'proposal index'):
                    lowpoly.build(assoc,proposals,rgb,da3,scene,proxy_json,root/'out')

    def test_selected_proposal_uses_manifest_filename_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs=self.fixture(root)
            assoc,proposals,rgb,da3,scene,proxy_json=inputs
            proxy_doc=json.loads(proxy_json.read_text())
            index,frame,mask=lowpoly._associated_frame(assoc,proposals,rgb,proxy_doc)
            self.assertEqual(index,0)
            self.assertEqual(frame.name,'frame.png')
            self.assertEqual(mask.sum(),224)
            (proposals/'frame-00.npz').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'manifest hash'):
                lowpoly._associated_frame(assoc,proposals,rgb,proxy_doc)

    def test_proxy_checker_failure_prevents_provider_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs=self.fixture(root)
            provider=lambda *_: self.fail('provider must not run')
            with patch.object(lowpoly.proxy,'check',return_value={'status':'failed'}):
                with self.assertRaisesRegex(ValueError,'checker did not pass'):
                    lowpoly.build(*inputs[:5],inputs[5],root/'out',provider_fn=provider)

    def test_checker_rejects_missing_malformed_and_unknown_status_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs=self.fixture(root); out=root/'out'; out.mkdir()
            self.assertEqual(lowpoly.check(out,*inputs[:5],inputs[5])['status'],'failed')
            (out/'artifact.json').write_text('{')
            self.assertEqual(lowpoly.check(out,*inputs[:5],inputs[5])['status'],'failed')
            (out/'artifact.json').write_text(json.dumps({'status':'invented'}))
            result=lowpoly.check(out,*inputs[:5],inputs[5])
            self.assertEqual(result['status'],'failed')
            self.assertFalse(result['checks']['artifact_status'])

    def test_checked_push_comparison(self):
        from experiments.indoor_static import da3_multiview_object_replay as replay
        from experiments.indoor_static.test_da3_multiview_object_proxy_renderer import player, scene
        try:
            import trimesh
        except ImportError:
            self.skipTest('trimesh unavailable')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self.fixture(root)
            scene_path = inputs[4]/'scene.json'
            runtime = scene()
            runtime['floor']['cell_size_m'] = 1.
            scene_path.write_text(json.dumps(runtime))
            proxy_path = inputs[5]
            proxy_doc = json.loads(proxy_path.read_text())
            proxy_doc['proxy']['residual_object_voxels_xzh'] = []
            proxy_path.write_text(json.dumps(proxy_doc))
            run = root/'replay'
            run.mkdir()
            dims = proxy_doc['proxy']['dimensions_m']
            before = {'player': player(), 'object': {'position_grid_m': [0., 0., 5.], 'dimensions_m': dims}}
            after = {**before, 'index': 0, 'object': {**before['object'], 'position_grid_m': [.2, 0., 5.]},
                     'contacts': [{'type': 'object_push'}]}
            record = {'scene_path': str(scene_path), 'scene_sha256': lowpoly.sha(scene_path),
                      'proxy_path': str(proxy_path), 'proxy_sha256': lowpoly.sha(proxy_path),
                      'initial': before, 'steps': [after], 'actions_sha256': 'checked-actions'}
            replay_path = run/'replay.json'
            replay_path.write_text(json.dumps(record))

            def provider(_rgba, path, _weights):
                trimesh.creation.icosphere(subdivisions=1).export(path)
                return {}

            out = root/'out'
            with patch.object(lowpoly.proxy, 'check', return_value={'status': 'complete'}), \
                    patch.object(replay, 'check', return_value={'passed': True}) as audit:
                result = lowpoly.build(*inputs, out, provider_fn=provider, replay_run=run)
                self.assertEqual(result['replay']['steps'], [
                    {'index': -1, 'position_grid_m': [0., 0., 5.]},
                    {'index': 0, 'position_grid_m': [.2, 0., 5.]}])
                self.assertEqual(lowpoly.check(out, *inputs, replay_run=run)['status'], 'complete')
                self.assertEqual(audit.call_count, 2)
                self.assertEqual(lowpoly.check(out, *inputs)['status'], 'failed')
                image_path = out/lowpoly.COMPARISON
                with Image.open(image_path) as image:
                    pixels = np.asarray(image)
                    for row in np.array_split(pixels, 2):
                        box, candidate = np.array_split(row, 2, axis=1)
                        self.assertTrue(np.any(box != candidate))
                        self.assertTrue(np.any(np.all(candidate == [210, 135, 62], axis=2)))
                image_path.write_bytes(b'changed')
                result['comparison']['sha256'] = lowpoly.sha(image_path)
                (out/'artifact.json').write_text(json.dumps(result))
                self.assertFalse(lowpoly.check(out, *inputs, replay_run=run)['checks']['comparison'])
                replay_path.write_text(json.dumps({**record, 'proxy_sha256': 'different'}))
                with self.assertRaisesRegex(ValueError, 'different proxy'):
                    lowpoly.build(*inputs, root/'other', replay_run=run)
                audit.return_value = {'passed': False}
                with self.assertRaisesRegex(ValueError, 'replay failed'):
                    lowpoly.build(*inputs, root/'unchecked', replay_run=run)

    def test_provider_output_is_fitted_and_hash_bound(self):
        try:
            import trimesh
        except ImportError:
            self.skipTest('trimesh unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def provider(_rgba, output, _weights):
                trimesh.creation.box(extents=[2.,1.,.5]).export(output)
                return {'model_revision':'mock-r1','weights_sha256':'mock','parameters':{'seed':1}}
            result,inputs=self.run_stage(root,provider)
            self.assertEqual(result['status'],'candidate')
            self.assertEqual(result['visual']['dimensions_m'],[1.,2.,3.])
            self.assertEqual(result['visual']['center_world_m'],[4.,5.,6.])
            with patch.object(lowpoly.proxy,'check',return_value={'status':'complete'}):
                checked=lowpoly.check(root/'out',*inputs)
                self.assertEqual(checked['status'],'complete')
                self.assertEqual(result['decimation']['faces_after'], 12)
                result['decimation']['faces_after'] = 11
                (root/'out/artifact.json').write_text(json.dumps(result))
                self.assertFalse(lowpoly.check(root/'out',*inputs)['checks']['face_budget'])
                result['decimation']['faces_after'] = 12
                (root/'out/artifact.json').write_text(json.dumps(result))
                (root/'out/visual_input.png').write_bytes(b'tampered')
                self.assertEqual(lowpoly.check(root/'out',*inputs)['status'],'failed')


if __name__ == '__main__': unittest.main()
