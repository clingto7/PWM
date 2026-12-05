"""RGB fixture contracts for conservative indoor object inference and replay."""
import importlib.util
import json
import tempfile
import unittest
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
