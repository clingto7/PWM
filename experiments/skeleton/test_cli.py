"""External seam checks: the checker CLI reads and judges a run directory."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from gates import THRESHOLDS

CHECK=Path(__file__).with_name('check.py')
RUN=CHECK.with_name('run.py')
CONCLUDE=CHECK.with_name('conclude.py')


class CheckCliTest(unittest.TestCase):
    def test_saved_session_rejects_scene_or_observation_hash_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rec=self.fixture(root)
            image=root/'inputs/input.jpg'; image.parent.mkdir()
            image.write_bytes(b'original observation')
            rec['inputs']['image']={'path':'inputs/input.jpg',
                                    'sha256':hashlib.sha256(image.read_bytes()).hexdigest()}
            scene=json.loads((root/'scene.json').read_text())
            scene['car']['mass_kg']=1200.0
            (root/'scene.json').write_text(json.dumps(scene))
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            session={'schema':1, 'scene_sha256':rec['outputs']['scene.json'], 'mass_kg':1200.0}
            (root/'physics_session.json').write_text(json.dumps(session))
            rec['outputs']['physics_session.json']=hashlib.sha256((root/'physics_session.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            valid=json.loads(self.invoke(root).stdout)
            self.assertTrue(valid['integrity']['physics_session_scene'])
            self.assertTrue(valid['integrity']['physics_session_mass'])
            self.assertTrue(valid['integrity']['input:image'])
            session['mass_kg']=900.0
            (root/'physics_session.json').write_text(json.dumps(session))
            rec['outputs']['physics_session.json']=hashlib.sha256((root/'physics_session.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            bad=json.loads(self.invoke(root).stdout)
            self.assertFalse(bad['integrity']['physics_session_mass'])
            self.assertFalse(bad['checks']['hashes'])
            session['mass_kg']=1200.0
            session['scene_sha256']='0'*64
            (root/'physics_session.json').write_text(json.dumps(session))
            rec['outputs']['physics_session.json']=hashlib.sha256((root/'physics_session.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            bad=json.loads(self.invoke(root).stdout)
            self.assertFalse(bad['integrity']['physics_session_scene'])
            self.assertFalse(bad['checks']['hashes'])
            image.write_bytes(b'changed observation')
            bad=json.loads(self.invoke(root).stdout)
            self.assertFalse(bad['integrity']['input:image'])

    def test_incomplete_historical_heightmap_uses_legacy_rest_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            (root/'car_collision_hull.obj').write_text('v 0 0 0\n')
            np.savez_compressed(root/'heightmap.npz',ground_z_m=np.zeros((2,2),dtype=float))
            rec['outputs']['heightmap.npz']=hashlib.sha256((root/'heightmap.npz').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['heightmap.npz']=rec['outputs']['heightmap.npz']
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertTrue(result.stdout,result.stderr)
            report=json.loads(result.stdout)
            self.assertEqual(report['metrics']['final_resting_height_error_m'],0)

    def test_contact_fit_gate_keeps_full_support_error_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            scene=json.loads((root/'scene.json').read_text())
            scene['ground']['rms_m']=.0356
            scene['ground']['contact_fit']={'rms_m':.0068,'sample_count':21000,
                'coverage_fraction':.30,'radius_m':2.0,
                'method':'metric-radius observed support around subject ground-contact ray'}
            (root/'scene.json').write_text(json.dumps(scene))
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            report=json.loads(result.stdout)
            self.assertTrue(report['checks']['ground_fit'])
            self.assertAlmostEqual(report['metrics']['ground_fit_rms_m'],.0356)
            self.assertAlmostEqual(report['metrics']['contact_fit_rms_m'],.0068)
            subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            conclusion=json.loads((root/'first_round_conclusion.json').read_text())
            self.assertTrue(conclusion['conditions']['ground_fit']['decision'])
            self.assertAlmostEqual(conclusion['conditions']['ground_fit']['full_support_rms_m'],.0356)
            scene['ground']['contact_fit']['coverage_fraction']=.01
            (root/'scene.json').write_text(json.dumps(scene))
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            (root/'run.json').write_text(json.dumps(rec))
            report=json.loads(self.invoke(root).stdout)
            self.assertFalse(report['checks']['ground_fit'])

    def test_conclusion_cli_hash_unset_gates_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            rec['timings_s']={'ground_fit':1.25,'total':4.5}
            (root/'run.json').write_text(json.dumps(rec))
            (root/'gates.json').write_text(json.dumps({'initial_mask_iou_min':None,'road_false_positive_ratio_max':None}))
            process=subprocess.run([sys.executable,str(CONCLUDE),str(root),'--gates',str(root/'gates.json')],capture_output=True,text=True)
            self.assertEqual(process.returncode,1,process.stderr)
            report=json.loads((root/'first_round_conclusion.json').read_text())
            digest=report.pop('content_sha256')
            canonical=json.dumps(report,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            self.assertEqual(digest,hashlib.sha256(canonical).hexdigest())
            self.assertEqual(report['conditions']['vehicle_silhouette']['decision'],'未设')
            self.assertEqual(report['conditions']['ground_fit']['decision'],True)
            self.assertEqual(report['conditions']['road_obstacles']['decision'],'未设')
            self.assertEqual(report['conditions']['solver']['decision'],'未设')
            self.assertEqual(report['overall_decision'],'未设')
            self.assertEqual(report['timings_s']['total'],4.5)

    def test_conclusion_preserves_untrusted_fit_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            scene=json.loads((root/'scene.json').read_text())
            scene['car']['mesh_fit']={'fit_trusted':False}
            (root/'scene.json').write_text(json.dumps(scene))
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            (root/'run.json').write_text(json.dumps(rec))
            process=subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            # Legacy fixture has no Hunyuan input, so fit evidence is reported without mesh checks.
            self.assertEqual(process.returncode,1,process.stderr)
            report=json.loads((root/'first_round_conclusion.json').read_text())
            self.assertFalse(report['fit_evidence']['trusted'])
            (root/'depth/0000.png').write_bytes(b'tampered')
            subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            report=json.loads((root/'first_round_conclusion.json').read_text())
            self.assertFalse(report['source_integrity_passed'])
            self.assertFalse(report['conditions']['ground_fit']['decision'])

    def test_conclusion_records_render_only_proxy_usability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.obstacle_fixture(root,render_only=True)
            process=subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            self.assertEqual(process.returncode,1,process.stderr)
            road=json.loads((root/'first_round_conclusion.json').read_text())['conditions']['road_obstacles']
            self.assertEqual(road['false_positive_ratio'],0)
            self.assertTrue(road['render_only_fallback'])
            self.assertTrue(road['proxy_signal_usable'])
            self.assertTrue(road['decision'])

    def test_conclusion_fallback_requires_render_only_and_proxy_evidence(self):
        for render_only in (False, True):
            with self.subTest(render_only=render_only),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);rec=self.obstacle_fixture(root,render_only)
                with np.load(root/'obstacles.npz') as data:
                    arrays={key:data[key] for key in data.files}
                arrays['road_cells'][:]=0;arrays['road_cells'][0,0]=1
                np.savez_compressed(root/'obstacles.npz',**arrays)
                scene=json.loads((root/'scene.json').read_text())
                scene['obstacles'].update(road_false_positive_cells=1,road_cells=1,road_false_positive_ratio=1.0)
                (root/'scene.json').write_text(json.dumps(scene))
                rec['measurements'].update(road_false_positive_cells=1,road_cells=1,road_false_positive_ratio=1.0)
                for name in ('scene.json','obstacles.npz'):
                    rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
                rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
                for stage in ('simulation_replay','proxy_render_video'):
                    rec['stages'][stage]['inputs']['obstacles.npz']=rec['outputs']['obstacles.npz']
                (root/'run.json').write_text(json.dumps(rec))
                subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
                report=json.loads((root/'first_round_conclusion.json').read_text())
                self.assertEqual(report['conditions']['road_obstacles']['decision'],render_only)

    def test_conclusion_fallback_does_not_recover_bad_ratio_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.obstacle_fixture(root,render_only=True)
            rec['measurements']['road_false_positive_ratio']=1.0
            (root/'run.json').write_text(json.dumps(rec))
            subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            report=json.loads((root/'first_round_conclusion.json').read_text())
            self.assertTrue(report['conditions']['road_obstacles']['proxy_signal_usable'])
            self.assertFalse(report['conditions']['road_obstacles']['decision'])

    def test_conclusion_fallback_requires_mode_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.obstacle_fixture(root,render_only=True)
            with np.load(root/'obstacles.npz') as data:
                arrays={key:data[key] for key in data.files}
            arrays['road_cells'][:]=0;arrays['road_cells'][0,0]=1
            np.savez_compressed(root/'obstacles.npz',**arrays)
            scene=json.loads((root/'scene.json').read_text())
            scene['obstacles'].update(road_false_positive_cells=1,road_cells=1,road_false_positive_ratio=1.0)
            scene['obstacles']['components'][0]['collision_enabled']=True
            (root/'scene.json').write_text(json.dumps(scene))
            rec['measurements'].update(road_false_positive_cells=1,road_cells=1,road_false_positive_ratio=1.0)
            for name in ('scene.json','obstacles.npz'):
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            for stage in ('simulation_replay','proxy_render_video'):
                rec['stages'][stage]['inputs']['obstacles.npz']=rec['outputs']['obstacles.npz']
            (root/'run.json').write_text(json.dumps(rec))
            subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            report=json.loads((root/'first_round_conclusion.json').read_text())
            self.assertTrue(report['conditions']['road_obstacles']['proxy_signal_usable'])
            self.assertFalse(report['conditions']['road_obstacles']['decision'])

    def test_conclusion_rejects_missing_required_gaussian_with_separate_checker_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            rec['required_renderers']=['raster','gaussian']
            (root/'run.json').write_text(json.dumps(rec))
            process=subprocess.run([sys.executable,str(CONCLUDE),str(root)],capture_output=True,text=True)
            self.assertEqual(process.returncode,1,process.stderr)
            report=json.loads((root/'first_round_conclusion.json').read_text())
            self.assertTrue(report['source_integrity_passed'])
            self.assertFalse(report['pipeline_checker_passed'])
            self.assertTrue(report['conditions']['vehicle_silhouette']['decision'])
            self.assertEqual(report['conditions']['solver']['decision'],'未设')
            self.assertFalse(report['overall_decision'])

    def test_conclusion_rejects_nonfinite_gate_overrides_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            for value in ('NaN','Infinity','-Infinity'):
                with self.subTest(value=value):
                    (root/'gates.json').write_text('{"initial_mask_iou_min":'+value+'}')
                    process=subprocess.run([sys.executable,str(CONCLUDE),str(root),'--gates',str(root/'gates.json')],capture_output=True,text=True)
                    self.assertEqual(process.returncode,2)
                    self.assertIn('gates must be known names',process.stderr)
                    self.assertNotIn('Traceback',process.stderr)
                    self.assertFalse((root/'first_round_conclusion.json').exists())
    def test_gaussian_comparison_is_measured_from_frames_and_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rec=self.fixture(root)
            for directory in ('gaussian_depth','gaussian_instance_id','gaussian_edge_mixing'):
                (root/directory).mkdir()
            raster_ids=np.array([[1,1,0],[2,3,0]],dtype=np.uint16)
            gaussian_ids=np.array([[1,0,0],[2,3,0]],dtype=np.uint16)
            for name,array in (('instance_id/0000.png',raster_ids),('gaussian_instance_id/0000.png',gaussian_ids),('depth/0000.png',np.array([[1000,1000,0],[2000,3000,0]],dtype=np.uint16)),('gaussian_depth/0000.png',np.array([[1100,0,0],[2100,2900,0]],dtype=np.uint16)),('gaussian_edge_mixing/0000.png',np.array([[0,0,0],[255,0,0]],dtype=np.uint8))):
                Image.fromarray(array).save(root/name)
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ('heightmap.npz','obstacles.npz','fitted_car.obj'):
                (root/name).write_bytes(b'fixture')
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            rec['schema']=1
            rec['required_renderers']=['raster','gaussian']
            rec['gaussian']={'sampling':{'method':'geometry only','seed':42,'no_optimization':True},'entity_counts':{'1':2,'2':3,'3':1},'frame_times_s':[.02], 'raster_frame_times_s':[.01], 'alpha_threshold':.1,'feature_method':'one-hot RGB+ED','depth_method':'expected optical depth'}
            gaussian_outputs={name:hashval for name,hashval in rec['outputs'].items() if name.startswith('gaussian_')}
            rec['stages']['gaussian_render']={'inputs':{name:rec['outputs'][name] for name in ('scene.json','heightmap.npz','obstacles.npz','fitted_car.obj','trajectory.json')},'outputs':gaussian_outputs}
            (root/'run.json').write_text(json.dumps(rec))
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            result=self.invoke(root)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            metrics=json.loads(result.stdout)['metrics']['gaussian_comparison']
            self.assertEqual(metrics['iou_by_id']['1'],.5)
            self.assertAlmostEqual(metrics['depth_mae_m_on_overlap'],.1)
            self.assertEqual(metrics['crack_pixels'],1)
            self.assertEqual(metrics['edge_mixing_pixels'],1)
            self.assertEqual(metrics['raster_mean_frame_s'],.01)
            self.assertEqual(metrics['gaussian_mean_frame_s'],.02)
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})
            stage=rec['stages'].pop('gaussian_render')
            (root/'run.json').write_text(json.dumps(rec))
            self.assertFalse(json.loads(self.invoke(root).stdout)['checks']['gaussian_stage_provenance'])
            rec['stages']['gaussian_render']=stage
            (root/'run.json').write_text(json.dumps(rec))
            (root/'gaussian_depth/0000.png').rename(root/'missing.png')
            self.assertFalse(json.loads(self.invoke(root).stdout)['checks']['gaussian_frames'])
            (root/'missing.png').rename(root/'gaussian_depth/0000.png')
            Image.fromarray(np.zeros_like(gaussian_ids)).save(root/'gaussian_instance_id/0000.png')
            rec['outputs']['gaussian_instance_id/0000.png']=hashlib.sha256((root/'gaussian_instance_id/0000.png').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            changed=json.loads(self.invoke(root).stdout)['metrics']['gaussian_comparison']
            self.assertEqual(changed['iou_by_id']['1'],0)
            self.assertEqual(changed['crack_pixels'],4)

    def test_requested_gaussian_run_cannot_pass_without_stage_or_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            rec['schema']=1;rec['required_renderers']=['raster','gaussian']
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(json.loads(result.stdout)['checks']['gaussian_required'])

    def test_reproduce_rejects_modified_bundle_and_nested_output(self):
        reproduce=RUN.with_name('reproduce.py')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'bundle';(root/'inputs').mkdir(parents=True)
            names={'image':'input.jpg','da3':'prediction.npz','sam_car':'car_mask.png','hunyuan_mesh':'car_shape.glb'}
            paths={name:'inputs/'+filename for name,filename in names.items()}
            for path in paths.values(): (root/path).write_bytes(b'original')
            manifest={'schema':1,'inputs':paths,'source_sha256':{name:hashlib.sha256(b'original').hexdigest() for name in names},'revision':'wrong','arguments':{}}
            (root/'bundle.json').write_text(json.dumps(manifest))
            nested=subprocess.run([sys.executable,str(reproduce),str(root),str(root/'new')],capture_output=True,text=True)
            self.assertNotEqual(nested.returncode,0)
            self.assertIn('outside the source bundle',nested.stderr)
            (root/paths['image']).write_bytes(b'changed')
            corrupted=subprocess.run([sys.executable,str(reproduce),str(root),str(Path(tmp)/'new')],capture_output=True,text=True)
            self.assertNotEqual(corrupted.returncode,0)
            self.assertIn('hash mismatch',corrupted.stderr)

    def test_portable_inputs_and_raster_replay_through_run_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';rec=self.fixture(root)
            (root/'inputs').mkdir()
            (root/'inputs/input.jpg').write_bytes(b'portable image')
            rec['inputs']['image']={'path':'inputs/input.jpg','sha256':hashlib.sha256(b'portable image').hexdigest()}
            (root/'raster_replay/depth').mkdir(parents=True)
            (root/'raster_replay/instance_id').mkdir()
            for channel in ('depth','instance_id'):
                name=f'raster_replay/{channel}/0000.png'
                (root/name).write_bytes((root/channel/'0000.png').read_bytes())
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            rec['raster_replay']={'depth_dir':'raster_replay/depth','instance_id_dir':'raster_replay/instance_id'}
            rec['stages']['raster_replay']={'inputs':{},'outputs':{name:value for name,value in rec['outputs'].items() if name.startswith('raster_replay/')}}
            for name in ('scene.json','heightmap.npz','obstacles.npz','fitted_car.obj','trajectory.json'):
                rec['stages']['raster_replay']['inputs'][name]=rec['outputs'].get(name)
            (root/'run.json').write_text(json.dumps(rec))
            good=json.loads(self.invoke(root).stdout)
            self.assertTrue(good['checks']['raster_depth_replay_bytes'])
            self.assertTrue(good['checks']['raster_instance_id_replay_bytes'])
            (root/'raster_replay/depth/0000.png').write_bytes(b'changed')
            bad=json.loads(self.invoke(root).stdout)
            self.assertFalse(bad['checks']['raster_depth_replay_bytes'])
            self.assertEqual(bad['metrics']['raster_depth_replay_mismatched_frames'],[0])

    def fixture(self,root):
        root.mkdir(exist_ok=True)
        (root/'depth').mkdir();(root/'instance_id').mkdir()
        (root/'depth/0000.png').write_bytes(b'depth')
        (root/'instance_id/0000.png').write_bytes(b'id')
        scene={'car':{'size_m':[1,2,1],'initial_position_m':[0,0,.5]},'ground':{'plane_z_ax_by_c':[0,0,0],'flat_world_z_m':0,'rms_m':.008,'height_m':1.69,'pitch_deg':7.6}}
        trajectory=[[0,0,.5,0,0,0,1,0,0,0,0,0,0] for _ in range(8)]
        (root/'scene.json').write_text(json.dumps(scene));(root/'trajectory.json').write_text(json.dumps(trajectory));(root/'replay_trajectory.json').write_text(json.dumps(trajectory))
        projection={'reference_runs_y_x0_x1':[[1,1,3]],'rendered_runs_y_x0_x1':[[1,1,3]],'reference_bbox_xyxy':[1,1,3,2],'rendered_bbox_xyxy':[1,1,3,2],'intersection_pixels':2,'union_pixels':2,'mask_iou':1.0,'frame':'instance_id/0000.png'}
        (root/'initial_projection.json').write_text(json.dumps(projection))
        files=['initial_projection.json','scene.json','trajectory.json','replay_trajectory.json','depth/0000.png','instance_id/0000.png']
        rec={'schema':1,'outputs':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files},'inputs':{},'parameters':{'seconds':1/30,'video_fps':30,'radius_m':27,'angle_deg':95},'measurements':{'max_contact_penetration_m':0,'replay_trajectory_identical':True,'initial_projection_bbox_xyxy':[1,1,3,2],'initial_projection_mask_iou':1.0}}
        rec['stages']={'scene':{'inputs':{},'outputs':{'scene.json':rec['outputs']['scene.json']}}}
        (root/'run.json').write_text(json.dumps(rec))
        return rec

    def invoke(self,root):
        return subprocess.run([sys.executable,str(CHECK),str(root)],capture_output=True,text=True)

    def obstacle_fixture(self,root,render_only=False):
        rec=self.fixture(root)
        grid=np.array([[3,3,0],[0,0,0],[0,0,0]],dtype=np.uint16)
        road=np.zeros((3,3),dtype=np.uint8);road[2,2]=1
        footprint=np.zeros((3,3),dtype=np.uint8);footprint[1,1]=1
        surface=np.zeros((3,3),dtype=np.float32);surface[0,:2]=.5
        votes=np.zeros((3,3),dtype=np.int32);votes[0,:2]=3
        provenance=np.full((3,3),2,dtype=np.uint8);provenance[0,:2]=1;provenance[1,1]=3
        np.savez_compressed(root/'heightmap.npz',surface_z_m=surface,valid=np.ones((3,3),dtype=np.uint8),surface_votes=votes,surface_provenance=provenance)
        np.savez_compressed(root/'obstacles.npz',instance_id=grid,candidate=(surface>.35).astype(np.uint8),road_cells=road,car_footprint=footprint)
        Image.fromarray(np.array([[3,3,0],[1,2,0]],dtype=np.uint16)).save(root/'instance_id/0000.png')
        scene=json.loads((root/'scene.json').read_text())
        scene['obstacles']={'components':[{'instance_id':3,'cells':2,'collision_enabled':not render_only,'collision_shape_count':0 if render_only else 1}], 'detection':{'height_above_plane_m':.35,'min_pixels_per_cell':3,'min_cells_per_component':2},'render_only':render_only,'road_cells':1,'road_false_positive_cells':0,'road_false_positive_ratio':0.0,'car_footprint_obstacle_cells':0}
        (root/'scene.json').write_text(json.dumps(scene))
        rec['parameters'].update({'obstacle_height_m':.35,'obstacle_min_pixels':3,'obstacle_min_cells':2,'obstacles_render_only':render_only})
        rec['measurements'].update({'road_false_positive_ratio':0.0,'road_false_positive_cells':0,'road_cells':1,'obstacle_component_sizes_cells':[2],'obstacle_component_count':1})
        for name in ('scene.json','heightmap.npz','obstacles.npz','instance_id/0000.png'):
            rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
        rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
        rec['stages']['simulation_replay']={'inputs':{'obstacles.npz':rec['outputs']['obstacles.npz']},'outputs':{}}
        rec['stages']['proxy_render_video']={'inputs':{'obstacles.npz':rec['outputs']['obstacles.npz']},'outputs':{}}
        (root/'run.json').write_text(json.dumps(rec))
        return rec

    def test_obstacle_record_and_render_only_fallback_at_checker_seam(self):
        for render_only in (False,True):
            with self.subTest(render_only=render_only),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.obstacle_fixture(root,render_only)
                before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
                result=self.invoke(root)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                report=json.loads(result.stdout)
                self.assertEqual(report['metrics']['obstacle_component_sizes_cells'],[2])
                self.assertEqual(report['metrics']['obstacle_rendered_ids'],[3])
                self.assertEqual(report['metrics']['road_false_positive_ratio'],0.0)
                self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_checker_rejects_car_footprint_obstacle_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.obstacle_fixture(root)
            grid=np.array([[3,3,0],[0,3,0],[0,0,0]],dtype=np.uint16)
            road=np.zeros((3,3),dtype=np.uint8);road[2,2]=1
            footprint=np.zeros((3,3),dtype=np.uint8);footprint[1,1]=1
            np.savez_compressed(root/'obstacles.npz',instance_id=grid,candidate=np.array([[1,1,0],[0,1,0],[0,0,0]],dtype=np.uint8),road_cells=road,car_footprint=footprint)
            rec['outputs']['obstacles.npz']=hashlib.sha256((root/'obstacles.npz').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(json.loads(result.stdout)['checks']['car_footprint_clear'])

    def test_checker_accounts_for_obstacle_ids_across_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.obstacle_fixture(root)
            Image.fromarray(np.array([[1,2,0]],dtype=np.uint16)).save(root/'instance_id/0000.png')
            Image.fromarray(np.array([[3,1,2]],dtype=np.uint16)).save(root/'instance_id/0001.png')
            (root/'depth/0001.png').write_bytes(b'depth')
            rec['parameters']['seconds']=2/30
            for name in ('instance_id/0000.png','instance_id/0001.png','depth/0001.png'):
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertTrue(result.stdout,result.stderr)
            report=json.loads(result.stdout)
            self.assertTrue(report['checks']['obstacle_render_ids'])
            self.assertEqual(report['metrics']['missing_obstacle_render_ids'],[])
            Image.fromarray(np.array([[1,2,0]],dtype=np.uint16)).save(root/'instance_id/0001.png')
            rec['outputs']['instance_id/0001.png']=hashlib.sha256((root/'instance_id/0001.png').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            report=json.loads(self.invoke(root).stdout)
            self.assertFalse(report['checks']['obstacle_render_ids'])
            self.assertEqual(report['metrics']['missing_obstacle_render_ids'],[3])

    def test_passes_good_run_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            result=self.invoke(root)
            self.assertEqual(result.returncode,0,result.stderr+result.stdout)
            report=json.loads(result.stdout)
            self.assertTrue(report['checks']['penetration'])
            self.assertTrue(report['checks']['replay'])
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_schema_two_requires_three_cases_and_impulse_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            self.assertEqual(self.invoke(root).returncode,0)
            rec['schema']=2
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(json.loads(result.stdout)['checks']['three_case_record'])

    def test_rejects_tampered_trajectory_even_if_metrics_claim_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            (root/'trajectory.json').write_text('[]')
            result=self.invoke(root)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(json.loads(result.stdout)['checks']['hashes'])

    def test_rejects_replay_mismatch_despite_claimed_boolean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            replay=json.loads((root/'replay_trajectory.json').read_text())
            replay[0][0]=1
            (root/'replay_trajectory.json').write_text(json.dumps(replay))
            rec['outputs']['replay_trajectory.json']=hashlib.sha256((root/'replay_trajectory.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertFalse(json.loads(result.stdout)['checks']['replay'])

    def test_rejects_motion_before_first_rendered_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            for name in ('trajectory.json','replay_trajectory.json'):
                rows=json.loads((root/name).read_text())
                rows[0][7]=.1
                (root/name).write_text(json.dumps(rows))
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertFalse(json.loads(result.stdout)['checks']['initial_stationary_pose'])

    def test_rejects_forged_initial_projection_iou_with_valid_file_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            projection=json.loads((root/'initial_projection.json').read_text())
            projection['mask_iou']=.9
            (root/'initial_projection.json').write_text(json.dumps(projection))
            rec['outputs']['initial_projection.json']=hashlib.sha256((root/'initial_projection.json').read_bytes()).hexdigest()
            rec['measurements']['initial_projection_mask_iou']=.9
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertFalse(json.loads(result.stdout)['checks']['initial_projection_record'])

    def test_rejects_projection_worse_than_published_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            projection=json.loads((root/'initial_projection.json').read_text())
            projection['rendered_runs_y_x0_x1']=[[2,1,3]]
            projection['rendered_bbox_xyxy']=[1,2,3,3]
            projection['intersection_pixels']=0
            projection['union_pixels']=4
            projection['mask_iou']=0.0
            (root/'initial_projection.json').write_text(json.dumps(projection))
            rec['outputs']['initial_projection.json']=hashlib.sha256((root/'initial_projection.json').read_bytes()).hexdigest()
            rec['measurements']['initial_projection_bbox_xyxy']=[1,2,3,3]
            rec['measurements']['initial_projection_mask_iou']=0.0
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertFalse(json.loads(result.stdout)['checks']['initial_projection_improved'])

    def test_rejects_stage_hash_mapping_inconsistent_with_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            rec['stages']['scene']['outputs']['scene.json']='0'*64
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertFalse(json.loads(result.stdout)['checks']['hashes'])

    def test_rejects_resting_error_above_measured_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            for name in ('trajectory.json','replay_trajectory.json'):
                rows=json.loads((root/name).read_text())
                rows[-1][2]=.511
                (root/name).write_text(json.dumps(rows))
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertFalse(json.loads(result.stdout)['checks']['resting_height'])

    def test_rejects_penetration_with_intact_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            rec['measurements']['max_contact_penetration_m']=.1
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(json.loads(result.stdout)['checks']['penetration'])

    def test_three_case_checker_reports_independent_analytic_errors_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.obstacle_fixture(root)
            rec['schema']=2
            scene=json.loads((root/'scene.json').read_text())
            scene['camera']={'forward':[0,1,0],'up':[0,0,1],'intrinsics':[[100,0,252],[0,100,140],[0,0,1]]}
            scene['contact_friction']={'ground_lateral_friction':.5,'car_lateral_friction':1.0,'effective_ground_car_friction':.5,'obstacle_lateral_friction':0.0}
            scene['physics_sleep']={'car_activation_state':'enable_sleeping','activation_state_value':1}
            (root/'scene.json').write_text(json.dumps(scene))
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            rec['parameters'].update({'derived_mass_kg':1000,'friction':.5,'car_lateral_friction':1.0,'effective_ground_car_friction':.5,'car_sleep_activation_state':'enable_sleeping','obstacle_min_speed_m_s':6})
            initial=[0,0,.5,0,0,0,1,0,0,0,0,0,0]
            coast=[initial]+[[0,min(i/240,.8),.5,0,0,0,1,0,0,0,0,0,0] for i in range(1,241)]
            ballistic=[initial]
            for i in range(1,241):
                t=i/240
                airborne=t<4/9.81
                ballistic.append([0,t if airborne else .4,.5+max(0,2*t-9.81*t*t/2) if airborne else .5,0,0,0,1,0,1 if airborne else 0,2-9.81*t if airborne else 0,0,0,0])
            obstacle=[initial]+[[min(i/240,.2),0,.5,0,0,0,1,0,0,0,0,0,0] for i in range(1,241)]
            specs={}
            for name,rows,velocity,target in (('coast',coast,[0,1,0],None),('ballistic',ballistic,[0,1,2],None),('obstacle',obstacle,[1,0,0],3)):
                prefix='' if name=='coast' else name+'/'
                (root/name).mkdir(exist_ok=True) if prefix else None
                for filename in ('trajectory.json','replay_trajectory.json'):
                    path=root/(prefix+filename);path.write_text(json.dumps(rows))
                    rec['outputs'][prefix+filename]=hashlib.sha256(path.read_bytes()).hexdigest()
                magnitude=1000*sum(v*v for v in velocity)**.5
                specs[name]={'delta_velocity_m_s':velocity,'magnitude_n_s':magnitude,'direction':[v/(magnitude/1000) for v in velocity],'application_point':'center_of_mass','application_point_world_m':[0,0,.5],'target_obstacle_id':target}
                rec.setdefault('impulse_cases',{})[name]={'trajectory':prefix+'trajectory.json','replay':prefix+'replay_trajectory.json','impulse':specs[name],'inertia_diagonal_kg_m2':[100,100,100],'max_contact_penetration_m':0,'obstacle_contact_samples_by_id':{'3':1} if name=='obstacle' else {}}
            (root/'impulses.json').write_text(json.dumps(specs))
            rec['outputs']['impulses.json']=hashlib.sha256((root/'impulses.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            result=self.invoke(root)
            self.assertTrue(result.stdout,result.stderr)
            report=json.loads(result.stdout)
            cases=report['metrics']['impulse_cases']
            self.assertAlmostEqual(cases['coast']['metrics']['expected_distance_m'],1/9.81)
            self.assertAlmostEqual(cases['ballistic']['metrics']['expected_flight_time_s'],4/9.81)
            self.assertTrue(cases['ballistic']['checks']['analytical_flight'])
            self.assertLess(cases['ballistic']['metrics']['max_prelanding_vertical_residual_m'],.01)
            self.assertTrue(cases['obstacle']['checks']['solid_target'])
            self.assertFalse(cases['coast']['checks']['analytical_distance'])
            self.assertGreater(cases['coast']['metrics']['distance_error_m'],.5)
            def altered_case(name,modify):
                path=root/(('' if name=='coast' else name+'/')+'trajectory.json')
                original=path.read_bytes()
                rows=json.loads(original);modify(rows)
                path.write_text(json.dumps(rows))
                rec['outputs'][str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
                (root/'run.json').write_text(json.dumps(rec))
                result=self.invoke(root)
                self.assertTrue(result.stdout,result.stderr)
                report=json.loads(result.stdout)
                path.write_bytes(original)
                rec['outputs'][str(path.relative_to(root))]=hashlib.sha256(original).hexdigest()
                (root/'run.json').write_text(json.dumps(rec))
                return report['metrics']['impulse_cases'][name]
            expected_coast=1/9.81
            coast_limit=THRESHOLDS['coast_distance_error_m']
            def bounce_after_impact(rows):
                impact=next(i for i in range(2,len(rows)) if rows[i][9]-rows[i-1][9]>1)
                for i in range(impact+1,min(impact+35,len(rows))):
                    rows[i][2]=.53
                    rows[i][1]=rows[impact][1]+.2
                rows[min(impact+35,len(rows)-1)][2]=.5
            bounced=altered_case('ballistic',bounce_after_impact)
            self.assertTrue(bounced['checks']['analytical_flight'])
            near=altered_case('coast',lambda rows:rows[-1].__setitem__(1,expected_coast+coast_limit-.001))
            far=altered_case('coast',lambda rows:rows[-1].__setitem__(1,expected_coast+coast_limit+.001))
            self.assertTrue(near['checks']['analytical_distance'])
            self.assertFalse(far['checks']['analytical_distance'])
            uphill=altered_case('coast',lambda rows:(rows[-1].__setitem__(2,.509),
                rows[-1].__setitem__(1,expected_coast-.009/.5-coast_limit+.001)))
            uphill_far=altered_case('coast',lambda rows:(rows[-1].__setitem__(2,.509),
                rows[-1].__setitem__(1,expected_coast-.009/.5-coast_limit-.001)))
            self.assertTrue(uphill['checks']['analytical_distance'])
            self.assertFalse(uphill_far['checks']['analytical_distance'])
            self.assertAlmostEqual(uphill['metrics']['expected_distance_m'],expected_coast-.009/.5)
            landing=int(cases['ballistic']['metrics']['flight_time_s']*240)
            range_near=altered_case('ballistic',lambda rows:rows[landing].__setitem__(1,4/9.81+.049))
            range_far=altered_case('ballistic',lambda rows:rows[landing].__setitem__(1,4/9.81+.051))
            self.assertTrue(range_near['checks']['analytical_flight'])
            self.assertFalse(range_far['checks']['analytical_flight'])
            z_near=altered_case('ballistic',lambda rows:rows[20].__setitem__(2,rows[20][2]+.009))
            z_far=altered_case('ballistic',lambda rows:rows[20].__setitem__(2,rows[20][2]+.011))
            self.assertTrue(z_near['checks']['analytical_flight'])
            self.assertFalse(z_far['checks']['analytical_flight'])
            xy_near=altered_case('ballistic',lambda rows:rows[20].__setitem__(1,rows[20][1]+.9e-6))
            xy_far=altered_case('ballistic',lambda rows:rows[20].__setitem__(1,rows[20][1]+1.1e-6))
            self.assertTrue(xy_near['checks']['analytical_flight'])
            self.assertFalse(xy_far['checks']['analytical_flight'])
            def land_at(index):
                def change(rows):
                    for row in rows[index:]:
                        row[2]=.5
                        row[9]=0
                return change
            time_near=altered_case('ballistic',land_at(94))
            time_far=altered_case('ballistic',land_at(92))
            self.assertTrue(time_near['checks']['analytical_flight'])
            self.assertFalse(time_far['checks']['analytical_flight'])
            angular_near=altered_case('obstacle',lambda rows:rows[-1].__setitem__(10,.0009))
            angular_far=altered_case('obstacle',lambda rows:rows[-1].__setitem__(10,.0011))
            self.assertTrue(angular_near['checks']['final_angular_rest'])
            self.assertFalse(angular_far['checks']['final_angular_rest'])
            rec['parameters']['effective_ground_car_friction']=.36
            (root/'run.json').write_text(json.dumps(rec))
            mismatched=json.loads(self.invoke(root).stdout)
            self.assertFalse(mismatched['metrics']['impulse_cases']['coast']['checks']['friction_record'])
            rec['parameters']['effective_ground_car_friction']=.5
            for filename in ('trajectory.json','replay_trajectory.json'):
                path=root/'obstacle'/filename
                changed=json.loads(path.read_text());changed[-1][10]=2
                path.write_text(json.dumps(changed))
                rec['outputs']['obstacle/'+filename]=hashlib.sha256(path.read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            report=json.loads(self.invoke(root).stdout)
            angular=report['metrics']['impulse_cases']['obstacle']
            self.assertEqual(angular['metrics']['final_speed_m_s'],0)
            self.assertEqual(angular['metrics']['final_angular_speed_rad_s'],2)
            self.assertTrue(angular['checks']['final_rest'])
            self.assertFalse(angular['checks']['final_angular_rest'])
            replay=json.loads((root/'obstacle/replay_trajectory.json').read_text());replay[-1][0]=.3
            (root/'obstacle/replay_trajectory.json').write_text(json.dumps(replay))
            rec['outputs']['obstacle/replay_trajectory.json']=hashlib.sha256((root/'obstacle/replay_trajectory.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            report=json.loads(self.invoke(root).stdout)
            self.assertFalse(report['metrics']['impulse_cases']['obstacle']['checks']['replay'])
    def test_rejects_changed_mesh_artifact_through_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            (root/'fitted_car.obj').write_text('v 0 0 0\n')
            rec['outputs']['fitted_car.obj']=hashlib.sha256((root/'fitted_car.obj').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            (root/'fitted_car.obj').write_text('v 1 0 0\n')
            result=self.invoke(root)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(json.loads(result.stdout)['checks']['hashes'])

    def test_mesh_run_records_fit_hull_and_actual_first_frame(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow is required for PNG seam fixture')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.fixture(root)
            im=Image.new('L',(4,4),0);im.putpixel((1,1),2);im.putpixel((2,1),2)
            im.save(root/'instance_id/0000.png')
            fit={'scale':1.0,'yaw_rad':0.0,'position_m':[0,0,.5], 'size_m':[1,2,1],
                 'fit_trusted':True, 'diagnostics':{stage:{'rendered_silhouette_iou':.9,
                     'visible_depth_mae_m':.1,'support_contact_gap_m':0,
                     'support_penetration_m':0}
                     for stage in ('before','after')}}
            scene=json.loads((root/'scene.json').read_text())
            scene['car'].update(mesh_fit=fit,collision_shape='convex hull of fitted Hunyuan mesh')
            (root/'scene.json').write_text(json.dumps(scene))
            rec['measurements']['mesh_fit']=fit
            rec['inputs']['hunyuan_mesh']={'path':str(root/'source.glb'),'sha256':hashlib.sha256(b'mesh').hexdigest()}
            (root/'source.glb').write_bytes(b'mesh')
            for name in ('fitted_car.obj','car_collision_hull.obj'):
                (root/name).write_text('v 0 0 0\n')
            for name in ('scene.json','instance_id/0000.png','fitted_car.obj','car_collision_hull.obj'):
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            rec['stages']['scene']['parameters']={'fit_evidence':'image_depth_support'}
            rec['stages']['simulation_replay']={'inputs':{name:rec['outputs'][name] for name in ('fitted_car.obj','car_collision_hull.obj')},'outputs':{}}
            rec['stages']['proxy_render_video']={'inputs':{'fitted_car.obj':rec['outputs']['fitted_car.obj']},'outputs':{}}
            (root/'run.json').write_text(json.dumps(rec))
            good=self.invoke(root)
            self.assertEqual(good.returncode,0,good.stderr+good.stdout)
            self.assertTrue(json.loads(good.stdout)['checks']['fit_evidence_record'])
            self.assertTrue(json.loads(good.stdout)['checks']['rendered_silhouette_record'])
            scene['car']['mesh_fit']['diagnostics']['after']['support_contact_gap_m']=.16
            (root/'scene.json').write_text(json.dumps(scene))
            rec['measurements']['mesh_fit']=scene['car']['mesh_fit']
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            (root/'run.json').write_text(json.dumps(rec))
            self.assertFalse(json.loads(self.invoke(root).stdout)['checks']['fit_evidence_record'])
            scene['car']['mesh_fit']['diagnostics']['after']['support_contact_gap_m']=0
            (root/'scene.json').write_text(json.dumps(scene))
            rec['measurements']['mesh_fit']=scene['car']['mesh_fit']
            rec['outputs']['scene.json']=hashlib.sha256((root/'scene.json').read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            (root/'run.json').write_text(json.dumps(rec))
            del rec['stages']['simulation_replay']['inputs']['car_collision_hull.obj']
            (root/'run.json').write_text(json.dumps(rec))
            missing=self.invoke(root)
            self.assertFalse(json.loads(missing.stdout)['checks']['mesh_stage_provenance'])
            rec['stages']['simulation_replay']['inputs']['car_collision_hull.obj']=rec['outputs']['car_collision_hull.obj']
            im.putpixel((2,1),0);im.save(root/'instance_id/0000.png')
            rec['outputs']['instance_id/0000.png']=hashlib.sha256((root/'instance_id/0000.png').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(rec))
            bad=self.invoke(root)
            self.assertFalse(json.loads(bad.stdout)['checks']['rendered_silhouette_record'])

    def test_combined_mesh_and_obstacle_run_at_checker_seam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=self.obstacle_fixture(root)
            ids=np.array([[3,3,0,0],[1,2,2,0]],dtype=np.uint16)
            Image.fromarray(ids).save(root/'instance_id/0000.png')
            fit={'scale':1.0,'yaw_rad':0.0,'position_m':[0,0,.5], 'size_m':[1,2,1],
                 'fit_trusted':True, 'diagnostics':{stage:{'rendered_silhouette_iou':.9,
                     'visible_depth_mae_m':.1,'support_contact_gap_m':0,
                     'support_penetration_m':0}
                     for stage in ('before','after')}}
            scene=json.loads((root/'scene.json').read_text())
            scene['car'].update(mesh_fit=fit,collision_shape='convex hull of fitted Hunyuan mesh')
            (root/'scene.json').write_text(json.dumps(scene))
            rec['measurements']['mesh_fit']=fit
            (root/'source.glb').write_bytes(b'mesh')
            rec['inputs']['hunyuan_mesh']={'path':str(root/'source.glb'),'sha256':hashlib.sha256(b'mesh').hexdigest()}
            for name in ('fitted_car.obj','car_collision_hull.obj'):
                (root/name).write_text('v 0 0 0\n')
            for name in ('scene.json','instance_id/0000.png','fitted_car.obj','car_collision_hull.obj'):
                rec['outputs'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            rec['stages']['scene']['outputs']['scene.json']=rec['outputs']['scene.json']
            rec['stages']['simulation_replay']={'inputs':{name:rec['outputs'][name] for name in ('fitted_car.obj','car_collision_hull.obj','obstacles.npz')},'outputs':{}}
            rec['stages']['proxy_render_video']={'inputs':{name:rec['outputs'][name] for name in ('fitted_car.obj','obstacles.npz')},'outputs':{}}
            (root/'run.json').write_text(json.dumps(rec))
            report=json.loads(self.invoke(root).stdout)
            self.assertTrue(report['passed'],report)
            self.assertTrue(report['checks']['mesh_stage_provenance'])
            self.assertTrue(report['checks']['rendered_silhouette_record'])
            self.assertTrue(report['checks']['obstacle_render_ids'])


@unittest.skipUnless(os.environ.get('PWM_RUN_INTEGRATION')=='1','requires the pinned PyBullet first-image environment')
class PipelineObstacleTest(unittest.TestCase):
    def test_height_filter_and_render_only_modes_through_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports=[]
            for name,options in (('default',[]),('high',['--obstacle-height','.9']),('filtered',['--obstacle-min-cells','1000']),('fallback',['--obstacles-render-only'])):
                root=Path(tmp)/name
                run=subprocess.run([sys.executable,str(RUN),str(root),'--seconds','.034',*options],capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr+run.stdout)
                checked=subprocess.run([sys.executable,str(CHECK),str(root)],capture_output=True,text=True)
                report=json.loads(checked.stdout)
                scene=json.loads((root/'scene.json').read_text())
                projection=json.loads((root/'initial_projection.json').read_text())
                self.assertEqual(projection['reference_bbox_xyxy'],scene['car']['box_fit']['reference_bbox_xyxy'])
                self.assertTrue(report['checks']['initial_projection_record'],checked.stdout)
                self.assertTrue(all(report['checks'][key] for key in ('obstacle_parameters','obstacle_components','obstacle_heightmap','obstacle_road_ratio','car_footprint_clear','obstacle_render_ids','obstacle_collision_mode')),checked.stdout)
                self.assertTrue(all((count==0)==report['metrics']['obstacles_render_only'] for count in report['metrics']['obstacle_collision_shape_counts']))
                reports.append(report)
            self.assertGreater(len(reports[0]['metrics']['obstacle_component_sizes_cells']),0)
            self.assertEqual(reports[1]['metrics']['obstacle_component_sizes_cells'],[])
            self.assertEqual(reports[2]['metrics']['obstacle_component_sizes_cells'],[])
            self.assertEqual(reports[0]['metrics']['obstacle_component_sizes_cells'],reports[3]['metrics']['obstacle_component_sizes_cells'])
            self.assertEqual(reports[3]['metrics']['obstacle_rendered_ids'],reports[0]['metrics']['obstacle_rendered_ids'])
            self.assertTrue(reports[3]['metrics']['obstacles_render_only'])


if __name__=='__main__': unittest.main()
