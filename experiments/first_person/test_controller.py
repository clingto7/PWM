"""External behavior tests for the engine-neutral player contract."""
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location('fp_controller', HERE/'controller.py')
fp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fp)


def scene_data():
    # #32 saved-scene JSON contract, using synthetic geometry so tests need no
    # A800 files and do not encode any particular doorway or room layout.
    return {'schema':'pwm.indoor-static-scene.v1', 'implementation':'fixture',
            'coordinate_frame':'anchor_camera_ground_m; +z forward, +x right, +y up',
            'camera':{'position_m':[0,1.6,0], 'yaw_deg':0, 'pitch_deg':0,
                      'pose_source':'eye_height_prior_and_rgb',
                      'fov_degrees':90, 'image_width':96, 'image_height':72},
            'scale_prior':{'player_eye_height_m':1.6, 'source':'scene_independent_prior',
                           'metric_depth_available':False},
            'player_prior':{'radius_m':0.18, 'gravity_m_s2':9.81,
                            'move_dt_s':0.1, 'shape':'upright_capsule_proxy'},
            'static_collision':{'floor_y_m':0.0,
                'type':'floor_plane_and_radial_wall_segments', 'dynamic_mass':None,
                'floor_polygon_xz_m':[[-3,0],[3,0],[3,8],[-3,8]],
                'wall_segments_m':[[[-3,5],[3,5]]]},
            'trusted_extent':{'polygon_xz_m':[[-3,0],[3,0],[3,8],[-3,8]],
                              'area_m2':48,'source':'two_or_more_registered_RGB_floor_masks',
                              'unobserved_outside':True},
            'visual_geometry':{'type':'floor_fan_and_wall_strip','mesh':'visual.obj',
                               'floor_rgb':[80,90,70], 'wall_rgb':[130,110,90],
                               'wall_height_m':2.8},
            'evidence':{'anchor_view':'frame.ppm','contributing_views':['a.ppm','b.ppm'],
                        'view_decisions':[],'boundary_rays':[], 'limitations':[]}}


class ControllerBehavior(unittest.TestCase):
    def test_local_translation_yaw_pitch_jump_gravity_and_contacts(self):
        geometry = fp.SceneGeometry([[-3,0],[3,0],[3,8],[-3,8]], [[[-3,5],[3,5]]])
        state = {'position_m':[0,0,1], 'velocity_y_m_s':0, 'yaw_deg':0,
                 'pitch_deg':0, 'grounded':True, 'upright':True}
        moved = fp.step(geometry, state, {'move':{'forward':1}, 'look_delta_deg':[90,20]}, .1)
        self.assertAlmostEqual(moved['yaw_deg'], 90)
        self.assertAlmostEqual(moved['pitch_deg'], 20)
        self.assertGreater(moved['position_m'][0], 0)  # forward follows updated yaw
        jumped = fp.step(geometry, state, {'jump':True}, .1)
        self.assertGreater(jumped['position_m'][1], 0)
        self.assertGreater(jumped['velocity_y_m_s'], 0)
        self.assertTrue(jumped['upright'])
        stale = fp.step(geometry, {**jumped, 'grounded':True}, {'jump':True}, .1)
        self.assertLess(stale['velocity_y_m_s'], jumped['velocity_y_m_s'])
        rising = fp.step(geometry, jumped, {}, .3)
        self.assertGreater(rising['position_m'][1], jumped['position_m'][1])
        falling = fp.step(geometry, rising, {}, .2)
        self.assertLess(falling['velocity_y_m_s'], 0)
        floor_state = {**state, 'position_m':[0,0,1]}
        settled = fp.step(geometry, floor_state, {}, .1)
        self.assertTrue(settled['grounded'])
        wall = fp.step(geometry, {**state, 'position_m':[0,0,4.7]}, {'move':{'forward':1}}, .2)
        self.assertLessEqual(wall['position_m'][2], 4.82)
        self.assertTrue(any(c['type']=='wall' for c in wall['contacts']))
        edge = fp.step(geometry, {**state, 'position_m':[0,0,7.6]}, {'move':{'forward':1}}, .2)
        self.assertLessEqual(edge['position_m'][2], 7.82)
        self.assertTrue(any(c['type']=='trusted_boundary' for c in edge['contacts']))

    def test_script_artifact_external_checker_and_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene_path, actions_path, output = root/'scene.json', root/'actions.json', root/'artifact'
            scene_path.write_text(json.dumps(scene_data()))
            actions = {'initial_position_m':[0,0,1], 'actions':[
                {'move':{'forward':1}, 'look_delta_deg':[0,0], 'jump':False, 'dt_s':.1},
                {'move':{'right':.3}, 'look_delta_deg':[25,-10], 'jump':True, 'dt_s':.1},
                {'move':{'forward':1}, 'look_delta_deg':[0,0], 'jump':False, 'dt_s':.1}]}
            actions_path.write_text(json.dumps(actions))
            cp = subprocess.run([sys.executable, HERE/'controller.py','run',scene_path,actions_path,output],capture_output=True,text=True)
            self.assertEqual(cp.returncode,0,cp.stderr)
            before = {p.relative_to(output):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.rglob('*') if p.is_file()}
            original_mkdir = Path.mkdir
            def forbid_mkdir(path, *args, **kwargs):
                if Path(path).resolve().is_relative_to(output.resolve()):
                    raise AssertionError('checker attempted to write inside artifact')
                return original_mkdir(path, *args, **kwargs)
            with mock.patch.object(Path, 'mkdir', forbid_mkdir):
                report = fp.check(output)
            check = subprocess.CompletedProcess([], 0 if report['passed'] else 1,
                                                json.dumps(report), '')
            self.assertEqual(check.returncode,0,check.stderr+check.stdout)
            report=json.loads(check.stdout)
            self.assertTrue(report['passed'],report)
            artifact=json.loads((output/'replay.json').read_text())
            self.assertEqual(len(artifact['steps']),3)
            self.assertEqual(artifact['initial']['position_m'], [0.0, 0.0, 1.0])
            for frame in artifact['steps']:
                with Image.open(output/'proxy'/f"{frame['index']:05d}.png") as image:
                    self.assertEqual(image.mode,'RGB')
                    self.assertEqual(hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),frame['rgb_sha256'])
            after = {p.relative_to(output):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            forged_extra = output/'extra.txt'
            forged_extra.write_text('unexpected output')
            extra_manifest = json.loads((output/'manifest.json').read_text())
            extra_manifest['outputs_sha256']['extra.txt'] = hashlib.sha256(forged_extra.read_bytes()).hexdigest()
            (output/'manifest.json').write_text(json.dumps(extra_manifest))
            self.assertFalse(fp.check(output)['checks']['output_hashes'])
            forged_extra.unlink()
            extra_manifest['outputs_sha256'].pop('extra.txt')
            (output/'manifest.json').write_text(json.dumps(extra_manifest))
            # Retag altered state so hashes alone pass; semantic rerun must fail.
            artifact['steps'][0]['player']['position_m'][0] += 1
            (output/'replay.json').write_text(json.dumps(artifact,sort_keys=True,indent=2)+'\n')
            manifest=json.loads((output/'manifest.json').read_text())
            manifest['outputs_sha256']['replay.json']=hashlib.sha256((output/'replay.json').read_bytes()).hexdigest()
            (output/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
            forged=subprocess.run([sys.executable,HERE/'controller.py','check',output],capture_output=True,text=True)
            self.assertEqual(forged.returncode,1)
            self.assertFalse(json.loads(forged.stdout)['checks']['deterministic_replay'])

    def test_explicit_start_must_be_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene_path, actions_path = root/'scene.json', root/'actions.json'
            scene_path.write_text(json.dumps(scene_data()))
            for height in (0.5, -0.5):
                actions_path.write_text(json.dumps({'initial_position_m':[0,height,1],
                                                     'actions':[{'dt_s':0.1}]}))
                with self.assertRaisesRegex(ValueError, 'supported initial'):
                    fp.run(scene_path, actions_path, root/'artifact')

    def test_grid_route_replays_as_local_semantic_actions(self):
        # A self-contained floor fixture with a wall opening. No scene file or
        # hand-edited geometry from an external experiment is consumed.
        floor = [[-3,0],[3,0],[3,8],[-3,8]]
        walls = [[[-3,5],[-.5,5]], [[.5,5],[3,5]]]
        geometry = fp.SceneGeometry(floor, walls, floor)
        resolution = .1
        start, goal = (0.,1.), (0.,7.)
        frontier, previous = [start], {start:None}
        while frontier and goal not in previous:
            x,z = frontier.pop(0)
            for nxt in ((round(x+resolution,1),z),(round(x-resolution,1),z),
                        (x,round(z+resolution,1)),(x,round(z-resolution,1))):
                if nxt not in previous and geometry.can_occupy(*nxt):
                    previous[nxt]=(x,z); frontier.append(nxt)
        self.assertIn(goal, previous)
        route=[]; node=goal
        while node is not None:
            route.append(node); node=previous[node]
        route.reverse()
        state={'position_m':[0,0,1], 'velocity_y_m_s':0, 'yaw_deg':0,
               'pitch_deg':0, 'grounded':True, 'upright':True}
        yaw=0.
        for (x0,z0),(x1,z1) in zip(route,route[1:]):
            target=math.degrees(math.atan2(x1-x0,z1-z0))
            delta=(target-yaw+180)%360-180
            state=fp.step(geometry,state,{'move':{'forward':1},
                'look_delta_deg':[delta,0], 'jump':False},resolution/3)
            yaw=target
        self.assertAlmostEqual(state['position_m'][0],goal[0],delta=.08)
        self.assertAlmostEqual(state['position_m'][2],goal[1],delta=.08)

if __name__=='__main__': unittest.main()
