"""RGB fixture contracts for conservative indoor object inference and replay."""
import importlib.util
import copy
import json
import math
import tempfile
import unittest
import contextlib
import sys
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('object_physics',HERE/'object_physics.py')
op=importlib.util.module_from_spec(spec); spec.loader.exec_module(op)


class ObjectPhysics(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.scene={'schema':'pwm.indoor-static-scene.v1','camera':{'fov_degrees':90,'image_width':160,'image_height':120},
          'scale_prior':{'player_eye_height_m':1.6},'static_collision':{'floor_y_m':0.,'wall_segments_m':[[[-4,12],[4,12]]]},
          'trusted_extent':{'polygon_xz_m':[[-4,-2],[4,-2],[4,14],[-4,14]]},
          'visual_geometry':{'floor_rgb':[80,90,70],'wall_rgb':[130,110,90],'wall_height_m':2.8},
          'evidence':{'anchor_view':'frame.png'}}
        self.rgb_path=self.root/'frame.png'; image=Image.new('RGB',(160,120),(130,110,90)); d=ImageDraw.Draw(image)
        d.rectangle((0,60,159,119),fill=(80,90,70)); d.rectangle((70,84,89,103),fill=(220,45,30)); image.save(self.rgb_path)
        self.scene['evidence']['anchor_sha256']=op.sha(self.rgb_path)
        self.scene_path=self.root/'scene.json'; self.scene_path.write_text(json.dumps(self.scene))

    def test_sam2_cpu_device_is_applied_without_cuda_calls(self):
        weights=self.root/'weights'; weights.mkdir(); (weights/'model.safetensors').write_bytes(b'fixture')
        class Tensor:
            def __init__(self, value=None, device=None): self.value=value; self.device=device
            def float(self): return self
            def to(self, device):
                self.device=device; seen['tensor_devices'].append(device); return self
            def cpu(self): return self
            def numpy(self):
                if self.value is None: return np.tile([.1,.8,.2],(144,1))
                return np.asarray(self.value)
            def __getitem__(self, key):
                if self.value is None and key == 0: return Tensor(np.tile([.1,.8,.2],(144,1)),self.device)
                return Tensor(np.zeros((144,1,1)),self.device)
            def gt(self, value): return Tensor(np.zeros((144,1,1),dtype=bool),self.device)
        seen={'tensor_devices':[],'arange_device':None,'model_device':None}
        class FakeModel:
            def to(self, device): seen['model_device']=device; return self
            def eval(self): return self
            def __call__(self, **kwargs):
                self.args=kwargs
                return type('Result',(),{'iou_scores':Tensor(), 'pred_masks':Tensor()})()
        fake_model=FakeModel()
        class FakeSam2:
            @staticmethod
            def from_pretrained(*args,**kwargs): return fake_model
        class FakeTorch:
            @staticmethod
            def from_numpy(value): return Tensor(value)
            @staticmethod
            def arange(length,device=None): seen['arange_device']=device; return Tensor(np.arange(length),device)
            @staticmethod
            def inference_mode(): return contextlib.nullcontext()
            @staticmethod
            def cuda(*args,**kwargs): raise AssertionError('CPU inference touched CUDA')
        from unittest.mock import patch
        fake_transformers=type('Transformers',(),{'Sam2Model':FakeSam2})
        with patch.dict(sys.modules,{'torch':FakeTorch,'transformers':fake_transformers}):
            op.sam2_proposals(self.rgb_path,weights,self.root/'proposals.npz',device='cpu')
        self.assertEqual(seen['model_device'],'cpu')
        self.assertEqual(seen['arange_device'],'cpu')
        self.assertTrue(seen['tensor_devices'])
        self.assertEqual(set(seen['tensor_devices']),{'cpu'})

    def test_sam2_device_option_requires_proposal_generation(self):
        from unittest.mock import patch
        with patch.object(sys,'argv',['object_physics.py','run','scene','rgb','actions','out','--sam2-device','cpu']):
            with self.assertRaises(SystemExit) as exc:
                op.main()
        self.assertEqual(exc.exception.code,2)

    def test_sam2_prefers_complete_enclosing_object_over_color_patch(self):
        patch_mask=np.zeros((120,160),dtype=bool)
        patch_mask[84:104,70:90]=True
        object_mask=np.zeros((120,160),dtype=bool)
        object_mask[75:111,65:95]=True
        proposals=self.root/'nested_masks.npz'
        np.savez_compressed(proposals,masks=np.stack((patch_mask,patch_mask,object_mask,object_mask)),
                            scores=np.array([.93,.92,.98,.97]),
                            points_xy=np.array([[80.,94.],[81.,94.],[80.,95.],[81.,96.]]))
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path,proposals)
        self.assertEqual(obj['inference']['bbox_xyxy_px'],[65,75,95,111])
        self.assertEqual(obj['inference']['mask_proposal_index'],2)
        with self.assertRaisesRegex(ValueError,'multiple similarly supported'):
            op.infer_object(self.scene,self.rgb_path,self.scene_path,proposals,
                            selection_policy='legacy_v1')
        actions=self.root/'nested_actions.json'
        actions.write_text(json.dumps({'actions':[{'move':{},'dt_s':.1}]}))
        output=self.root/'nested_run'
        op.run(self.scene_path,self.rgb_path,actions,output,proposals)
        self.assertEqual(json.loads((output/'replay.json').read_text())['object_selection_policy'],
                         'enclosing_v2')
        self.assertTrue(op.check(output)['passed'])
        # A previous revision did not record the policy. Its hashes still
        # authenticate the artifact, and either published rule can replay it.
        record=json.loads((output/'replay.json').read_text())
        record.pop('object_selection_policy')
        op.save(output/'replay.json',record)
        manifest=json.loads((output/'manifest.json').read_text())
        manifest['outputs_sha256']['replay.json']=op.sha(output/'replay.json')
        op.save(output/'manifest.json',manifest)
        self.assertTrue(op.check(output)['passed'])

    def tearDown(self): self.tmp.cleanup()

    def test_inference_push_no_contact_and_deterministic_artifact(self):
        obj=op.infer_object(self.scene,self.rgb_path)
        self.assertEqual(obj['shape'],'box_proxy'); self.assertGreater(obj['mass_kg'],0)
        x,_,z=obj['pose']['position_m']
        actions={'initial_position_m':[x,0,z-obj['dimensions_m'][2]/2-.18-1.0],'actions':[{'move':{},'look_delta_deg':[0,0],'jump':False,'dt_s':.1},
                            {'move':{'forward':1},'dt_s':.1},
                            {'move':{},'dt_s':.1}]}
        action_path=self.root/'actions.json'; action_path.write_text(json.dumps(actions))
        out=self.root/'run'; result=op.run(self.scene_path,self.rgb_path,action_path,out)
        self.assertEqual(result['steps'][0]['contact']['type'],'no_contact')
        self.assertEqual(result['steps'][0]['object']['pose'],result['steps'][2]['object']['pose'])
        self.assertTrue(op.check(out)['passed'])
        self.assertTrue((out/'scene/object.obj').is_file())
        self.assertEqual(len(list((out/'proxy').glob('*.png'))),3)
        self.assertEqual(json.loads((out/'visual_candidate.json').read_text())['status'],'fallback')

    def test_incremental_session_matches_replay_and_preserves_static_collision(self):
        obj=op.infer_object(self.scene,self.rgb_path)
        x,_,z=obj['pose']['position_m']; half_z=obj['dimensions_m'][2]/2
        cases=(
            {'initial_position_m':[x,0,z-half_z-.18-1.0], 'actions':[
                {'move':{},'dt_s':.1}, {'move':{},'jump':True,'dt_s':.1}]},
            {'initial_position_m':[x,0,z-half_z-.18-.08], 'actions':[
                {'move':{'forward':1},'look_delta_deg':[0,0],'jump':False,'dt_s':.1}]},
        )
        original_static=copy.deepcopy(self.scene['static_collision'])
        replay_runs=[]
        for actions in cases:
            session=op.ObjectSession(copy.deepcopy(self.scene),copy.deepcopy(obj),actions)
            self.assertEqual(session.frames,[])
            self.assertEqual(session.state['position_m'],actions['initial_position_m'])
            with self.assertRaisesRegex(ValueError, 'declared order'):
                session.advance(actions['actions'][0],1)
            expected=op.replay(copy.deepcopy(self.scene),copy.deepcopy(obj),actions)
            replay_runs.append(expected)
            for index,action in enumerate(actions['actions']):
                frame=session.advance(action,index)
                self.assertEqual(frame,expected[index])
            self.assertEqual(session.frames,expected)
        self.assertEqual(self.scene['static_collision'],original_static)
        self.assertEqual(replay_runs[0][0]['contact']['type'],'no_contact')
        self.assertGreater(replay_runs[0][1]['player']['position_m'][1],0)
        self.assertEqual(replay_runs[1][0]['contact']['type'],'player_object_contact')
        self.assertIn('object_push',[event['type'] for event in replay_runs[1][0]['contacts']])

    def test_segment_aabb_contact_handles_axes_diagonals_endpoints_and_epsilon(self):
        box=(-1.,-1.,1.,1.)
        cases=(
            (((-2.,0.),(2.,0.)),True),       # horizontal crossing
            (((0.,-2.),(0.,2.)),True),       # vertical crossing
            (((-2.,-2.),(2.,2.)),True),      # diagonal crossing
            (((1.,1.),(2.,2.)),True),        # endpoint/edge contact
            (((1.00000005,0.),(2.,0.)),True),# epsilon contact
            (((1.001,0.),(2.,0.)),False),    # clear separation
        )
        for (a,b),expected in cases:
            with self.subTest(a=a,b=b):
                self.assertEqual(op._segment_intersects_aabb(a,b,*box),expected)

    def test_push_is_not_blocked_by_wall_inside_aabb_circumscribed_circle(self):
        scene=copy.deepcopy(self.scene)
        scene['static_collision']['wall_segments_m']=[[[.56,-.1],[.56,.1]]]
        obj={'id':'fixture','dimensions_m':[.8,.6,1.0],
             'pose':{'position_m':[0.,.5,0.]}}
        action={'move':{'right':1},'look_delta_deg':[0,0],'jump':False,'dt_s':.1}
        session=op.ObjectSession(scene,obj,{'initial_position_m':[-.581,0.,0.],
                                             'actions':[action]})
        frame=session.advance(action,0)
        self.assertLess(op._segment_distance(.15,0.,[.56,-.1],[.56,.1]),
                        math.hypot(.8,1.0)/2)
        self.assertFalse(op._segment_intersects_aabb([.56,-.1],[.56,.1],-.25,-.5,.55,.5))
        self.assertEqual([event['type'] for event in frame['contacts']].count('object_push'),1)
        self.assertAlmostEqual(frame['object']['pose']['position_m'][0],.15)

    def test_visual_provider_failure_falls_back_and_checker_keeps_exact_inventory(self):
        obj=op.infer_object(self.scene,self.rgb_path)
        out=self.root/'fallback'; out.mkdir(); (out/'scene').mkdir()
        op.write_obj(out/'scene/object.obj',obj)
        record=op.build_visual_candidate(self.rgb_path,None,obj,out,scene=self.scene,
                                         provider_fn=lambda *_: (_ for _ in ()).throw(RuntimeError('fixture failure')))
        self.assertEqual(record['status'],'fallback')
        self.assertIn('selected mask',record['failure'])
        self.assertTrue((out/'scene/object.obj').is_file())

    def test_fake_provider_candidate_when_trimesh_exists(self):
        try:
            import trimesh  # noqa: F401
        except ImportError:
            self.skipTest('trimesh is not installed; no dependency installation requested')
        mask=np.zeros((120,160),dtype=np.uint8); mask[84:104,70:90]=255
        mask_path=self.root/'selected.png'; Image.fromarray(mask).save(mask_path)
        # Build through the existing proposal mechanism, whose chosen mask is
        # identical to this crop fixture.
        proposals=self.root/'fixture_visual_masks.npz'
        np.savez_compressed(proposals,masks=mask[None].astype(bool),scores=np.array([.93]),points_xy=np.array([[80.,94.]]))
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path,proposals)
        out=self.root/'fake-visual'; out.mkdir(); (out/'scene').mkdir(); op.write_obj(out/'scene/object.obj',obj)
        rec=op.build_visual_candidate(self.rgb_path,proposals,obj,out,scene=self.scene,
                                      provider='fake',provider_fn=op.fake_provider)
        self.assertEqual(rec['status'],'candidate')
        self.assertEqual(rec['model_revision'],'fake-provider-fixture-v1')
        self.assertEqual(rec['collision_source'],'#36 axis aligned box proxy')
        self.assertTrue((out/'visual_comparison.png').is_file())
        self.assertEqual(rec['decimation']['faces_after'],op.validate_visual_glb(out/'visual_candidate.glb')['triangles'])

    def test_checker_accepts_legacy_v1_run_without_visual_record(self):
        obj=op.infer_object(self.scene,self.rgb_path); x,_,z=obj['pose']['position_m']
        actions=self.root/'legacy-actions.json'; actions.write_text(json.dumps({'initial_position_m':[x,0,z-1], 'actions':[{'move':{},'dt_s':.1}]}))
        out=self.root/'legacy'; op.run(self.scene_path,self.rgb_path,actions,out)
        replay=json.loads((out/'replay.json').read_text()); replay.pop('visual_candidate'); op.save(out/'replay.json',replay)
        for name in ('visual_candidate.json','visual_input.png'):
            (out/name).unlink(missing_ok=True)
        manifest=json.loads((out/'manifest.json').read_text()); manifest['outputs_sha256'].pop('visual_candidate.json',None); manifest['outputs_sha256'].pop('visual_input.png',None); op.save(out/'manifest.json',manifest)
        manifest=json.loads((out/'manifest.json').read_text()); manifest['outputs_sha256']['replay.json']=op.sha(out/'replay.json'); op.save(out/'manifest.json',manifest)
        before={str(p.relative_to(out)) for p in out.rglob('*')}
        with mock.patch.object(op.tempfile,'TemporaryDirectory',side_effect=AssertionError('checker attempted a temporary write')):
            checked=op.check(out)
        self.assertTrue(checked['passed'],checked)
        self.assertEqual(before,{str(p.relative_to(out)) for p in out.rglob('*')})

    def test_candidate_checker_recomputes_selected_mask_crop(self):
        try: import trimesh  # noqa: F401
        except ImportError: self.skipTest('trimesh not installed')
        mask=np.zeros((1,120,160),dtype=bool); mask[0,84:104,70:90]=True
        proposal=self.root/'crop-mask.npz'; np.savez_compressed(proposal,masks=mask,scores=np.array([.93]),points_xy=np.array([[80.,94.]]))
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path,proposal); x,_,z=obj['pose']['position_m']
        actions=self.root/'crop-actions.json'; actions.write_text(json.dumps({'initial_position_m':[x,0,z-1], 'actions':[{'move':{},'dt_s':.1}]}))
        out=self.root/'candidate-check'; result=op.run(self.scene_path,self.rgb_path,actions,out,proposal,op.fake_provider)
        checked=op.check(out); self.assertTrue(checked['passed'],checked)
        crop=Image.open(out/'visual_input.png').convert('RGBA'); crop.putpixel((0,0),(1,2,3,4)); crop.save(out/'visual_input.png')
        manifest=json.loads((out/'manifest.json').read_text()); manifest['outputs_sha256']['visual_input.png']=op.sha(out/'visual_input.png'); op.save(out/'manifest.json',manifest)
        self.assertFalse(op.check(out)['passed'])

    def test_fixture_mask_backend_and_derived_collision_layer(self):
        mask=np.zeros((1,120,160),dtype=bool); mask[0,84:104,70:90]=True
        proposals=self.root/'fixture_masks.npz'; np.savez_compressed(proposals,masks=mask,scores=np.array([.93]),points_xy=np.array([[80.,94.]]))
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path,proposals)
        self.assertEqual(obj['inference']['mask_backend'],'sam2_uniform_points')
        layer=op.derive_collision_layer(self.scene,obj)
        self.assertEqual(layer['schema'],op.COLLISION_SCHEMA)
        self.assertEqual(self.scene['static_collision']['wall_segments_m'],[[[-4,12],[4,12]]])
        fixture_scene={**self.scene,'static_collision':{**self.scene['static_collision'],'wall_segments_m':[[[-4,obj['pose']['position_m'][2]],[4,obj['pose']['position_m'][2]]]]}}
        layer=op.derive_collision_layer(fixture_scene,obj)
        self.assertEqual(len(layer['removed_wall_segments_m']),1)
        actions={'initial_position_m':[obj['pose']['position_m'][0],0,obj['pose']['position_m'][2]-obj['dimensions_m'][2]/2-.18-.08],
                 'actions':[{'move':{'forward':1},'look_delta_deg':[0,0],'jump':False,'dt_s':.1}]}
        action_path=self.root/'mask-actions.json'; action_path.write_text(json.dumps(actions))
        out=self.root/'mask-run'; op.run(self.scene_path,self.rgb_path,action_path,out,proposals)
        checked=op.check(out)
        self.assertTrue(checked['passed'],checked)
        self.assertTrue((out/'collision_layer.json').is_file())

    def test_clipped_collision_layer_survives_json_save_reload_and_checker(self):
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path)
        x0,z0,x1,z1=op.box2d(obj)
        z=(z0+z1)/2
        # Cross the inferred footprint so derivation emits both retained and
        # removed clipped segments (the tuple-producing path that regressed).
        self.scene['static_collision']['wall_segments_m']=[[[x0-1,z],[x1+1,z]]]
        self.scene_path.write_text(json.dumps(self.scene))
        actions={'initial_position_m':[obj['pose']['position_m'][0],0,
                                      obj['pose']['position_m'][2]-obj['dimensions_m'][2]/2-.18-.08],
                 'actions':[{'move':{},'dt_s':.1}]}
        action_path=self.root/'clipped-actions.json'
        action_path.write_text(json.dumps(actions))
        out=self.root/'clipped-run'
        artifact=op.run(self.scene_path,self.rgb_path,action_path,out)
        layer=artifact['collision_layer']
        self.assertTrue(layer['removed_wall_segments_m'])
        self.assertTrue(layer['wall_segments_m'])
        for segment in layer['wall_segments_m']+layer['removed_wall_segments_m']:
            self.assertIsInstance(segment,list)
            self.assertTrue(all(isinstance(point,list) for point in segment))
        self.assertEqual(json.loads((out/'collision_layer.json').read_text()),layer)
        checked=op.check(out)
        self.assertTrue(checked['checks']['collision_layer_recomputed'],checked)
        self.assertNotIn('current component inference abstains',checked['limitation'])
        self.assertTrue(checked['passed'],checked)

    def test_shortened_wall_contacts_report_original_scene_index(self):
        mask=np.zeros((1,120,160),dtype=bool); mask[0,84:104,70:90]=True
        proposal=self.root/'index_masks.npz'; np.savez_compressed(proposal,masks=mask,scores=np.array([.93]),points_xy=np.array([[80.,94.]]))
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path,proposal)
        x,_,z=obj['pose']['position_m']; x0,z0,x1,z1=op.box2d(obj)
        source={'static_collision':{**self.scene['static_collision'],'wall_segments_m':[
            [[x-.1,z],[x+.1,z]], [[-4,z],[4,z]] ]},'trusted_extent':self.scene['trusted_extent'],
            'camera':self.scene['camera'],'scale_prior':self.scene['scale_prior']}
        layer=op.derive_collision_layer(source,obj)
        self.assertEqual(layer['wall_segment_source_indices'],[1,1])
        geometry=op.ObjectGeometry(source,obj,layer)
        contacts=geometry.contact(x0-.12,0,z)
        self.assertEqual(contacts['wall_segment_indices'],[1])
        self.assertEqual(source['static_collision']['wall_segments_m'],[[[x-.1,z],[x+.1,z]],[[-4,z],[4,z]]])

    def test_checker_returns_failure_for_missing_mask_provenance(self):
        mask=np.zeros((1,120,160),dtype=bool); mask[0,84:104,70:90]=True
        proposal=self.root/'missing-provenance-masks.npz'; np.savez_compressed(proposal,masks=mask,scores=np.array([.93]),points_xy=np.array([[80.,94.]]))
        obj=op.infer_object(self.scene,self.rgb_path,self.scene_path,proposal); x,_,z=obj['pose']['position_m']
        actions={'initial_position_m':[x,0,z-obj['dimensions_m'][2]/2-.18-.08],
                 'actions':[{'move':{},'look_delta_deg':[0,0],'jump':False,'dt_s':.1}]}
        action_path=self.root/'missing-provenance-actions.json'; action_path.write_text(json.dumps(actions))
        out=self.root/'missing-provenance-run'; op.run(self.scene_path,self.rgb_path,action_path,out,proposal)
        artifact=json.loads((out/'replay.json').read_text()); artifact['mask_path']=None
        (out/'replay.json').write_text(json.dumps(artifact,sort_keys=True,indent=2)+'\n')
        manifest=json.loads((out/'manifest.json').read_text()); manifest['outputs_sha256']['replay.json']=op.sha(out/'replay.json')
        (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
        checked=op.check(out)
        self.assertFalse(checked['passed'])
        self.assertFalse(checked['checks']['inputs'])

    def test_player_pushes_candidate_without_changing_static_geometry(self):
        obj=op.infer_object(self.scene,self.rgb_path); x,_,z=obj['pose']['position_m']
        action_path=self.root/'push.json'; action_path.write_text(json.dumps({'initial_position_m':[x,0,z-obj['dimensions_m'][2]/2-.18-.08],'actions':[
            {'move':{'forward':1},'look_delta_deg':[0,0],'jump':False,'dt_s':.1}]}))
        result=op.run(self.scene_path,self.rgb_path,action_path,self.root/'push-run')
        self.assertEqual(result['steps'][0]['contact']['type'],'player_object_contact')
        self.assertIn('object_push',[x['type'] for x in result['steps'][0]['contacts']])
        self.assertNotEqual(result['steps'][0]['object']['pose']['position_m'][2],z)
        self.assertEqual(result['static_collision_sha256'],op.hashlib.sha256(json.dumps(self.scene['static_collision'],sort_keys=True).encode()).hexdigest())
        self.assertTrue(op.check(self.root/'push-run')['passed'])

    def test_checker_rejects_retagged_intermediate_tamper(self):
        obj=op.infer_object(self.scene,self.rgb_path); x,_,z=obj['pose']['position_m']
        action_path=self.root/'actions.json'; action_path.write_text(json.dumps({'initial_position_m':[x,0,z-obj['dimensions_m'][2]/2-.18-.05],'actions':[{'move':{},'look_delta_deg':[0,0],'jump':False,'dt_s':.1}]}))
        out=self.root/'run'; op.run(self.scene_path,self.rgb_path,action_path,out)
        artifact=json.loads((out/'replay.json').read_text()); artifact['steps'][0]['player']['position_m'][0]+=0.5
        (out/'replay.json').write_text(json.dumps(artifact,sort_keys=True,indent=2)+'\n')
        manifest=json.loads((out/'manifest.json').read_text()); manifest['outputs_sha256']['replay.json']=op.sha(out/'replay.json')
        (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
        self.assertFalse(op.check(out)['passed'])

    def test_abstains_when_no_separable_candidate(self):
        plain=self.root/'plain.png'; Image.new('RGB',(160,120),(130,110,90)).save(plain)
        plain_scene={**self.scene,'evidence':{'anchor_view':'plain.png','anchor_sha256':op.sha(plain)}}
        with self.assertRaisesRegex(ValueError,'no complete'): op.infer_object(plain_scene,plain)

    def test_rejects_non_anchor_rgb(self):
        other=self.root/'other.png'; Image.open(self.rgb_path).save(other)
        with self.assertRaisesRegex(ValueError,'must be the scene anchor'): op.infer_object(self.scene,other)
        duplicate_dir=self.root/'duplicate'; duplicate_dir.mkdir(); duplicate=duplicate_dir/'frame.png'
        Image.new('RGB',(160,120),(0,0,0)).save(duplicate)
        with self.assertRaisesRegex(ValueError,'anchor hash'): op.infer_object(self.scene,duplicate)

    def test_rejects_edge_truncated_color_patch(self):
        image=Image.new('RGB',(160,120),(130,110,90)); d=ImageDraw.Draw(image)
        d.rectangle((0,60,159,119),fill=(80,90,70)); d.rectangle((140,100,159,106),fill=(220,45,30)); image.save(self.rgb_path)
        scene={**self.scene,'evidence':{'anchor_view':'frame.png','anchor_sha256':op.sha(self.rgb_path)}}
        with self.assertRaisesRegex(ValueError,'no complete, compact'): op.infer_object(scene,self.rgb_path)

    def test_proxy_uses_camera_orientation(self):
        obj=op.infer_object(self.scene,self.rgb_path); obj['rgb_color']=[220,45,30]
        state={'position_m':[0,0,0],'eye_height_m':1.6,'yaw_deg':0,'pitch_deg':0}
        front=np.asarray(op.render(self.scene,obj,state))
        turned=np.asarray(op.render(self.scene,obj,{**state,'yaw_deg':90}))
        self.assertFalse(np.array_equal(front,turned))


if __name__=='__main__': unittest.main()
