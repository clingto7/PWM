"""CPU-only contract tests for the first-person online model adapter."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess
import hashlib
import importlib.util

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import edenlive_online as online
from test_controller import scene_data


def make_video(path, frames, fps, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi',
        '-i', f'color=c=red:s={size}:r={fps}', '-frames:v', str(frames),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True)


def write_complete_model_fixture(feed, output, frames):
    """Write valid CPU model/chunk artifacts matching the feed's spans."""
    output = Path(output)
    latent_count = (frames - 1) // 4 + 1
    next_latent = feed.spans[-1]['latent_start'] + feed.spans[-1]['latent_count'] if feed.spans else 0
    while next_latent < latent_count:
        amount = min(3, latent_count - next_latent)
        samples = [4 * index for index in range(next_latent, next_latent + amount)]
        feed.spans.append({'latent_start': next_latent, 'latent_count': amount,
            'source_frame_indices': samples, 'physics_frames_through': samples[-1],
            'proxy_sha256': [feed.events[index]['proxy_sha256'] for index in samples],
            'resize_wall_s': 0.0, 'model_condition_ready_wall_s': 0.0})
        next_latent += amount
    model_path = output/'model/final.mp4'
    make_video(model_path, frames, 24, '1280x704')
    chunks = []; decoded_start = 0
    for index, span in enumerate(feed.spans):
        preview = output/'model/conditions'/f"{span['latent_start']:04d}.mp4"
        make_video(preview, span['latent_count'], 6, '1280x704')
        span['condition_preview'] = str(preview.relative_to(output))
        span['condition_preview_sha256'] = hashlib.sha256(preview.read_bytes()).hexdigest()
        decoded_end = 4 * (span['latent_start'] + span['latent_count'] - 1) + 1
        chunk_path = output/'model/chunks'/f'{index:04d}.mp4'
        make_video(chunk_path, decoded_end - decoded_start, 24, '1280x704')
        chunks.append({'chunk_index': index, 'latent_start': span['latent_start'],
            'latent_count': span['latent_count'], 'decoded_frame_start': decoded_start,
            'decoded_frame_end_exclusive': decoded_end,
            'video': f'chunks/{index:04d}.mp4',
            'sha256': hashlib.sha256(chunk_path.read_bytes()).hexdigest()})
        decoded_start = decoded_end
    (output/'model/chunks.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in chunks))
    (output/'result.json').write_text(json.dumps({'chunks': chunks, 'timeline': None}))
    return model_path


class ImageTensor:
    def __init__(self, image):
        self.image = image


class Video:
    def __init__(self, values):
        self.values = values
    def unsqueeze(self, axis):
        assert axis == 0
        return self


class Ops:
    @staticmethod
    def to_tensor(image):
        return ImageTensor(image)

    @staticmethod
    def stack(values, dim):
        assert dim == 1
        return Video(values)


class OnlineAdapterTests(unittest.TestCase):
    def setup_files(self, root):
        scene, actions = root / 'scene.json', root / 'actions.json'
        scene.write_text(json.dumps(scene_data()))
        actions.write_text(json.dumps({'initial_position_m': [0, 0, 1], 'actions': [
            {'move': {'forward': 1}, 'dt_s': .1},
            {'move': {'right': .2}, 'dt_s': .1},
            {'move': {'forward': 1}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1}]}))
        return scene, actions

    def test_object_run_is_authenticated_before_model_and_advances_lazily(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene_path, actions_path = self.setup_files(root)
            scene = json.loads(scene_path.read_text()); actions_doc = json.loads(actions_path.read_text())
            obj_root = root / 'object-run'; obj_root.mkdir()
            replay_path, manifest_path = obj_root/'replay.json', obj_root/'manifest.json'
            artifact = {'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                        'actions_sha256': hashlib.sha256(actions_path.read_bytes()).hexdigest(),
                        'object': {'pose': {'position_m': [0, .5, 1]}, 'id': 'box'},
                        'collision_layer': {}}
            replay_path.write_text(json.dumps(artifact)); manifest_path.write_text('{}')

            class Session:
                def __init__(self, _scene, obj, _actions, _layer):
                    self.obj = obj; self.state = {'position_m': [0, 0, 1]}
                    self.geometry = online.SceneGeometry.from_scene(_scene)
                def advance(self, action, index):
                    # The first requested frame pushes the box forward. Calls
                    # beyond the requested model window must remain lazy.
                    self.obj['pose']['position_m'][2] += action['move'].get('forward', 0) * .1
                    return {'player': self.state, 'object': json.loads(json.dumps(self.obj)),
                            'contacts': [{'type': 'player_object_contact'}],
                            'contact': {'type': 'player_object_contact', 'object_id': 'box'}}

            fake_physics = types.SimpleNamespace(check=lambda _root: {'passed': True},
                ObjectSession=Session,
                render=lambda _scene, obj, _player, size: __import__('PIL.Image', fromlist=['Image']).new(
                    'RGB', size, (int(obj['pose']['position_m'][2] * 10), 0, 0)))
            output = root/'out'; observed = []
            with patch.dict(sys.modules, {'indoor_objects.object_physics': fake_physics}):
                def model(feed):
                    self.assertEqual(len(feed.events), 0)
                    feed.chunk(0, 1)
                    self.assertEqual(len(feed.events), 1)
                    observed.append(feed.events[0])
                    target = output/'model/final.mp4'; target.parent.mkdir(parents=True)
                    target.write_bytes(b'fake generated model video')
                online.run_online(scene_path, actions_path, output, model,
                    resize_rgb=lambda image: image.resize((48, 36)), tensor_ops=Ops,
                    object_run=obj_root)
            self.assertEqual(observed[0]['object']['pose']['position_m'][2], 1.1)
            self.assertIn('contact', observed[0])
            self.assertEqual(len(list((output/'proxy').glob('*.png'))), 13)
            self.assertEqual(json.loads((output/'action_timeline.json').read_text())['object_run']['replay_sha256'],
                             hashlib.sha256(replay_path.read_bytes()).hexdigest())

    def test_object_run_rejects_scene_hash_mismatch_before_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root)
            obj_root = root/'object'; obj_root.mkdir()
            (obj_root/'replay.json').write_text(json.dumps({'scene_sha256': 'wrong',
                'actions_sha256': hashlib.sha256(actions.read_bytes()).hexdigest()}))
            (obj_root/'manifest.json').write_text('{}')
            fake = types.SimpleNamespace(check=lambda _root: {'passed': True})
            called = []
            with patch.dict(sys.modules, {'indoor_objects.object_physics': fake}):
                with self.assertRaisesRegex(ValueError, 'scene/actions hashes'):
                    online.run_online(scene, actions, root/'out', lambda _feed: called.append(True),
                        resize_rgb=lambda image: image, tensor_ops=Ops, object_run=obj_root)
            self.assertEqual(called, [])

    def test_da3_observed_grid_feed_advances_only_on_fake_chunk_requests_and_checks(self):
        experiments = str(HERE.parent)
        if experiments not in sys.path:
            sys.path.insert(0, experiments)
        from indoor_static import da3_scene_builder
        from indoor_static.da3_first_person import replay as da3_replay
        scene_doc = {'schema': 'pwm.da3-indoor-static-scene.v1',
            'coordinate_convention': {'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'},
            'camera': {'image_width': 48, 'image_height': 36},
            'floor': {'plane': [0., 1., 0., 0.], 'cell_size_m': .1,
                'cells_xz': [[x, z] for x in range(12) for z in range(12)]},
            'static_geometry': {'voxels_xzh': []}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene_run = root/'scene'; scene_run.mkdir()
            scene_path = scene_run/'scene.json'; scene_path.write_text(json.dumps(scene_doc))
            for name in ('visual.obj', 'collision.obj'):
                (scene_run/name).write_text('# test\n')
            output_hashes = {name: hashlib.sha256((scene_run/name).read_bytes()).hexdigest()
                             for name in ('scene.json', 'visual.obj', 'collision.obj')}
            obs_dir = root/'observation'; obs_dir.mkdir()
            (obs_dir/'run.json').write_text('{}')
            scene_record = {'schema': 'pwm.da3-indoor-static-scene-run.v1', 'status': 'complete',
                'outputs': output_hashes, 'observation_dir': str(obs_dir),
                'observation_run_sha256': hashlib.sha256((obs_dir/'run.json').read_bytes()).hexdigest(),
                'observation_manifest_sha256': 'a'*64}
            (scene_run/'run.json').write_text(json.dumps(scene_record))
            actions = root/'actions.json'
            actions_doc = {'initial_position_grid_m': [.55, .55], 'actions': [
                {'move': {}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1}
                for _ in range(13)]}
            actions.write_text(json.dumps(actions_doc))
            output = root/'online'; requested = []
            with patch.object(da3_scene_builder, 'check', return_value=scene_record):
                bad_feed = online.DA3ObservedGridFeed(scene_doc, actions_doc, root/'bad',
                    scene_run=scene_run, actions_path=actions, resize_rgb=lambda image: image,
                    tensor_ops=Ops)
                with self.assertRaisesRegex(ValueError, 'latent order'):
                    bad_feed.chunk(1, 1)
                self.assertEqual(bad_feed.events, [])
                def model(feed):
                    self.assertEqual(feed.events, [])
                    feed.chunk(0, 1)
                    self.assertEqual([row['index'] for row in feed.events], [0])
                    requested.append(1)
                    feed.chunk(1, 2)
                    self.assertEqual([row['index'] for row in feed.events], list(range(9)))
                    requested.append(2)
                    feed.chunk(3, 1)
                    self.assertEqual(len(feed.events), 13)
                    requested.append(3)
                    return write_complete_model_fixture(feed, output, 13)

                online.run_online(scene_path, actions, output, model,
                    resize_rgb=lambda image: image.resize((32, 24)), tensor_ops=Ops,
                    feed_factory=lambda scene, doc, target, *_: online.DA3ObservedGridFeed(
                        scene, doc, target, scene_run=scene_run, actions_path=actions,
                        resize_rgb=lambda image: image.resize((32, 24)), tensor_ops=Ops))
                self.assertEqual(requested, [1, 2, 3])
                events = [json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
                expected = da3_replay(scene_doc, actions_doc)['steps']
                self.assertEqual([event['player'] for event in events],
                                 [step['player'] for step in expected])
                self.assertTrue(all(event['physics_wall_s'] >= 0 and
                                    event['proxy_render_wall_s'] >= 0 and
                                    event['proxy_save_wall_s'] >= 0 for event in events))
                checker_spec = importlib.util.spec_from_file_location(
                    'pwm_da3_online_checker', HERE/'edenlive_online_check.py')
                checker_module = importlib.util.module_from_spec(checker_spec)
                checker_spec.loader.exec_module(checker_module)
                checked = checker_module.check(output, scene_path, actions)
                self.assertEqual(checked['frames'], 13)
                ledger = json.loads((output/'action_timeline.json').read_text())
                self.assertEqual(ledger['observed_grid']['scene_sha256'],
                                 hashlib.sha256(scene_path.read_bytes()).hexdigest())
                original_timeline = (output/'action_timeline.json').read_bytes()
                ledger['observed_grid']['observation_manifest_sha256'] = 'bad'
                (output/'action_timeline.json').write_text(json.dumps(ledger))
                with self.assertRaisesRegex(ValueError, 'lineage'):
                    checker_module.check(output, scene_path, actions)
                (output/'action_timeline.json').write_bytes(original_timeline)
                ledger = json.loads(original_timeline)
                ledger['action_physics_proxy'][0]['physics_wall_s'] = float('nan')
                (output/'action_timeline.json').write_text(json.dumps(ledger))
                (output/'steps.jsonl').write_text(''.join(
                    json.dumps(row) + '\n' for row in ledger['action_physics_proxy']))
                with self.assertRaisesRegex(ValueError, 'timing'):
                    checker_module.check(output, scene_path, actions)
                (output/'action_timeline.json').write_bytes(original_timeline)
                ledger = json.loads(original_timeline)
                (output/'steps.jsonl').write_text(''.join(
                    json.dumps(row) + '\n' for row in ledger['action_physics_proxy']))
                ledger['spans'][0]['resize_wall_s'] = True
                (output/'action_timeline.json').write_text(json.dumps(ledger))
                with self.assertRaisesRegex(ValueError, 'timing'):
                    checker_module.check(output, scene_path, actions)

    def test_real_object_physics_artifact_drives_lazy_online_proxy(self):
        # This is the same small RGB-only indoor scene used by #36's CPU tests.
        import numpy as np
        from PIL import Image, ImageDraw
        experiments = str(HERE.parent)
        if experiments not in sys.path:
            sys.path.insert(0, experiments)
        import indoor_objects.object_physics as object_physics
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = {'schema': 'pwm.indoor-static-scene.v1',
                'camera': {'fov_degrees': 90, 'image_width': 160, 'image_height': 120},
                'scale_prior': {'player_eye_height_m': 1.6},
                'static_collision': {'floor_y_m': 0., 'wall_segments_m': [[[-4, 12], [4, 12]]]},
                'trusted_extent': {'polygon_xz_m': [[-4, -2], [4, -2], [4, 14], [-4, 14]]},
                'visual_geometry': {'floor_rgb': [80, 90, 70], 'wall_rgb': [130, 110, 90],
                                    'wall_height_m': 2.8},
                'evidence': {'anchor_view': 'frame.png'}}
            rgb_path = root/'frame.png'
            image = Image.new('RGB', (160, 120), (130, 110, 90)); draw = ImageDraw.Draw(image)
            draw.rectangle((0, 60, 159, 119), fill=(80, 90, 70))
            draw.rectangle((70, 84, 89, 103), fill=(220, 45, 30)); image.save(rgb_path)
            scene['evidence']['anchor_sha256'] = object_physics.sha(rgb_path)
            scene_path = root/'scene.json'; scene_path.write_text(json.dumps(scene))
            obj = object_physics.infer_object(scene, rgb_path, scene_path)
            x, _, z = obj['pose']['position_m']; half_z = obj['dimensions_m'][2]/2
            actions_doc = {'initial_position_m': [x, 0, z-half_z-.18-.08], 'actions': [
                {'move': {'forward': 1}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1},
                *[{'move': {}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1}
                  for _ in range(12)]]}
            actions_path = root/'actions.json'; actions_path.write_text(json.dumps(actions_doc))
            object_run = root/'object-run'
            artifact = object_physics.run(scene_path, rgb_path, actions_path, object_run)
            self.assertTrue(object_physics.check(object_run)['passed'])

            output = root/'online'; seen = []
            def model(feed):
                self.assertEqual(feed.events, [])
                feed.chunk(0, 1)
                self.assertEqual([event['index'] for event in feed.events], [0])
                seen.extend(feed.events)
                feed.chunk(1, 2)
                self.assertEqual(len(feed.events), 9)
                feed.chunk(3, 1)
                feed.finish()
                return write_complete_model_fixture(feed, output, 13)
            ledger = online.run_online(scene_path, actions_path, output, model,
                resize_rgb=lambda frame: frame.resize((48, 36)), tensor_ops=Ops,
                object_run=object_run)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0]['contact']['type'], 'player_object_contact')
            self.assertIn('object_push', [event['type'] for event in seen[0]['contacts']])
            self.assertNotEqual(seen[0]['object']['pose']['position_m'],
                                artifact['object']['pose']['position_m'])
            with Image.open(output/'proxy/00000.png') as actual:
                expected = object_physics.render(scene, seen[0]['object'], seen[0]['player'],
                                                 size=actual.size)
                self.assertTrue(np.array_equal(np.asarray(actual.convert('RGB')),
                                               np.asarray(expected.convert('RGB'))))
            self.assertEqual(ledger['object_run']['replay_sha256'],
                             object_physics.sha(object_run/'replay.json'))
            self.assertEqual(ledger['object_run']['manifest_sha256'],
                             object_physics.sha(object_run/'manifest.json'))
            import importlib.util
            checker_spec = importlib.util.spec_from_file_location(
                'pwm_real_object_online_checker', HERE/'edenlive_online_check.py')
            checker_module = importlib.util.module_from_spec(checker_spec)
            checker_spec.loader.exec_module(checker_module)
            check_online = checker_module.check
            checked = check_online(output, scene_path, actions_path)
            self.assertEqual(checked['frames'], 13)
            # Keep JSONL and embedded ledger mutually consistent while altering
            # the event, so the deterministic #36 replay comparison catches it.
            timeline_path = output/'action_timeline.json'
            original_timeline = timeline_path.read_bytes()
            original_steps = (output/'steps.jsonl').read_bytes()
            tampered_ledger = json.loads(original_timeline)
            tampered_events = tampered_ledger['action_physics_proxy']
            tampered_events[0]['object']['pose']['position_m'][2] += .2
            tampered_ledger['steps_jsonl'] = tampered_events
            timeline_path.write_text(json.dumps(tampered_ledger))
            (output/'steps.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in tampered_events))
            with self.assertRaisesRegex(ValueError, 'object/player/contact replay differs'):
                check_online(output, scene_path, actions_path)
            timeline_path.write_bytes(original_timeline)
            (output/'steps.jsonl').write_bytes(original_steps)
            # The #36 checker accepts harmless manifest formatting, allowing
            # the #37 source binding to detect the changed manifest bytes.
            manifest_path = object_run/'manifest.json'
            manifest_path.write_bytes(manifest_path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'replay or manifest SHA'):
                check_online(output, scene_path, actions_path)

    def test_model_requests_drive_incremental_proxy_and_correspondence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root / 'out'
            seen = []
            def model(feed):
                seen.append(feed.chunk(0, 3))
                self.assertEqual(len(feed.events), 9)
                self.assertEqual(feed.chunk(3, 1).values[0].image.size, (48, 36))
                self.assertEqual(len(feed.events), 13)
                final = output / 'model' / 'final.mp4'
                final.parent.mkdir()
                final.write_bytes(b'fake generated model video')
                return final
            ledger = online.run_online(scene, actions, output, model,
                resize_rgb=lambda image: image.resize((48, 36)), tensor_ops=Ops)
            self.assertEqual(ledger['status'], 'complete')
            self.assertEqual(ledger['spans'][0]['source_frame_indices'], [0, 4, 8])
            self.assertEqual(len(list((output / 'proxy').glob('*.png'))), 13)
            steps = [json.loads(line) for line in (output / 'steps.jsonl').read_text().splitlines()]
            self.assertEqual([x['index'] for x in steps], list(range(13)))
            self.assertEqual(seen[0].values[0].image.size, (48, 36))
            self.assertTrue(all('physics_wall_s' in x and 'proxy_sha256' in x for x in steps))
            self.assertTrue((output / ledger['proxy_review_video']).is_file())
            self.assertTrue(ledger['model_output_sha256'])

    def test_model_exception_persists_failure_stage_and_partial_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root / 'out'
            def fail(feed):
                feed.chunk(0, 1)
                raise RuntimeError('fake model failure')
            with self.assertRaisesRegex(RuntimeError, 'fake model failure'):
                online.run_online(scene, actions, output, fail,
                    resize_rgb=lambda image: image.resize((48, 36)), tensor_ops=Ops)
            ledger = json.loads((output / 'action_timeline.json').read_text())
            self.assertEqual(ledger['status'], 'failed')
            self.assertEqual(ledger['failure_stage'], 'model_chunks')
            self.assertEqual(len(list((output / 'proxy').glob('*.png'))), 1)

    def test_real_skeleton_bridge_accepts_initialized_caller_feed_before_model_load(self):
        class FakeRunner:
            module = None
            resize_proxy_cuda = staticmethod(lambda image: image.resize((32, 24)))
            def run_with_feed(self, first, output, config, feed, *, frames, prompt,
                              initialized_output_contract=None):
                # This calls the actual skeleton bridge; load_model is mocked
                # before its implementation can import any EdenLive modules.
                return self.module.run_with_feed(first, output, config, feed,
                    frames=frames, prompt=prompt,
                    initialized_output_contract=initialized_output_contract)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root)
            first = root / 'first.png'; first.write_bytes(b'fake first frame')
            config = {'inference': {'strategy': 'chunk_causal', 'chunk_size': 3,
                'guidance_scale': 1, 'pack_first_frame': True, 'height': 704,
                'width': 1280, 'fps': 24, 'num_inference_steps': 1},
                'model': {'proxy_dino': {'enabled': True, 'video_context_time_axis': 'latent'}}}
            config_path = root / 'config.yaml'; config_path.write_text('fake: config')
            output = root / 'out'
            fake_model = types.SimpleNamespace()
            fake_runtime = types.SimpleNamespace(device='cpu', cache={})
            import importlib.util
            module_name = 'pwm_test_skeleton_online_bridge'
            spec = importlib.util.spec_from_file_location(
                module_name, HERE.parent / 'skeleton' / 'edenlive_online.py')
            skeleton_online = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = skeleton_online
            sys.path.insert(0, str(HERE.parent / 'skeleton'))
            spec.loader.exec_module(skeleton_online)
            skeleton_online.load_model = lambda _config: (fake_model, fake_runtime)
            FakeRunner.module = skeleton_online
            with patch.object(skeleton_online, 'load_model', return_value=(fake_model, fake_runtime)):
                # Remaining model internals are unreachable after this mock. The
                # key regression assertion is that the output guard is passed.
                with patch.dict(sys.modules, {'torch': types.SimpleNamespace(
                        no_grad=lambda: __import__('contextlib').nullcontext()),
                        'edenlive.core.types': types.SimpleNamespace(
                        ConditionBundle=object, ModalityPayload=object),
                        'edenlive.inference.strategies.utils': types.SimpleNamespace(
                            generator_from_params=lambda *args: (_ for _ in ()).throw(RuntimeError('past guard')),
                            resolve_guidance=lambda _params: None),
                        'edenlive.inference.io': types.SimpleNamespace(_save_video_array=lambda *args, **kwargs: None),
                        'edenlive.runtime.cache': types.SimpleNamespace(ChunkCausalGenerationManager=object),
                        'edenlive.schedulers': types.SimpleNamespace(InferenceSchedulerSpec=object,
                            build_inference_scheduler=lambda *args: None)}), \
                     patch.object(online, 'load_runner', return_value=FakeRunner()), \
                     patch.dict(sys.modules, {'yaml': types.SimpleNamespace(
                         safe_load=lambda _text: config)}):
                        with self.assertRaisesRegex(RuntimeError, 'past guard'):
                            online.run_edenlive(scene, actions, first, output, config_path,
                                                runner=FakeRunner(), tensor_ops=Ops)
            ledger = json.loads((output / 'action_timeline.json').read_text())
            self.assertEqual(ledger['failure_stage'], 'model_chunks')
            self.assertEqual(ledger['error'], 'past guard')
            self.assertFalse((output / 'steps.jsonl').exists())

    def test_public_skeleton_bridge_rejects_nonempty_output_without_contract(self):
        import importlib.util
        module_name = 'pwm_test_skeleton_public_guard'
        spec = importlib.util.spec_from_file_location(
            module_name, HERE.parent / 'skeleton' / 'edenlive_online.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        sys.path.insert(0, str(HERE.parent / 'skeleton'))
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'out'; output.mkdir()
            (output/'keep.txt').write_text('existing')
            stubs = {'torch': types.SimpleNamespace(),
                'edenlive.core.types': types.SimpleNamespace(ConditionBundle=object, ModalityPayload=object),
                'edenlive.inference.io': types.SimpleNamespace(_save_video_array=None),
                'edenlive.inference.strategies.utils': types.SimpleNamespace(
                    generator_from_params=None, resolve_guidance=None),
                'edenlive.runtime.cache': types.SimpleNamespace(ChunkCausalGenerationManager=object),
                'edenlive.schedulers': types.SimpleNamespace(InferenceSchedulerSpec=object,
                    build_inference_scheduler=None)}
            with patch.dict(sys.modules, stubs):
                with self.assertRaisesRegex(ValueError, 'output directory must be empty'):
                    config = {'inference': {'strategy': 'chunk_causal', 'chunk_size': 3,
                        'guidance_scale': 1, 'pack_first_frame': True,
                        'height': 704, 'width': 1280, 'fps': 24},
                        'model': {'proxy_dino': {'enabled': True,
                            'video_context_time_axis': 'latent'}}}
                    module.run_with_feed('first.png', output, config, object(), frames=9)
            self.assertEqual((output/'keep.txt').read_text(), 'existing')

    def test_failure_ledger_preserves_every_available_step_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root / 'out'
            def fail(feed):
                feed.chunk(0, 3)
                raise RuntimeError('after steps')
            with self.assertRaisesRegex(RuntimeError, 'after steps'):
                online.run_online(scene, actions, output, fail,
                    resize_rgb=lambda image: image, tensor_ops=Ops)
            ledger = json.loads((output/'action_timeline.json').read_text())
            self.assertEqual(len(ledger['action_physics_proxy']), 9)
            self.assertEqual(len(ledger['steps_jsonl']), 9)

    def test_concrete_runner_entrypoint_returns_video_artifact(self):
        class FakeRunner:
            resize_proxy_cuda = staticmethod(lambda image: image.resize((32, 24)))
            def run_with_feed(self, first_frame, output, config, feed, *, frames, prompt,
                              initialized_output_contract=None):
                assert frames == 13
                assert prompt == 'indoor'
                first_chunk = feed.chunk(0, 3)
                assert first_chunk.values[0].image.size == (32, 24)
                target = Path(output) / 'model' / 'final.mp4'
                target.parent.mkdir(parents=True)
                target.write_bytes(b'fake generated video')
                return target

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root)
            first = root / 'first.png'; first.write_bytes(b'fake first frame')
            config = root / 'config.yaml'; config.write_text('fake: config')
            output = root / 'out'
            fake = FakeRunner()
            with patch.object(online, 'load_runner', return_value=fake), \
                 patch.dict(sys.modules, {'yaml': types.SimpleNamespace(
                     safe_load=lambda _text: {'inference': {}, 'model': {}})}):
                ledger = online.run_edenlive(scene, actions, first, output, config,
                                              prompt='indoor', runner=fake,
                                              tensor_ops=Ops)
            self.assertEqual(ledger['status'], 'complete')
            self.assertTrue((output / 'model' / 'final.mp4').is_file())
            self.assertEqual(Path(ledger['model_result']), output.resolve() / 'model' / 'final.mp4')

    def test_first_person_checker_verifies_completed_run_and_detects_tamper(self):
        from experiments.first_person.edenlive_online_check import check
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root/'out'
            observed = {}
            def model(feed):
                # Chunk size 3 latent frames covers all 13 decoded action frames.
                feed.chunk(0, 3)
                feed.finish()
                observed['output'] = write_complete_model_fixture(feed, output, 13)
                return observed['output']
            # The adapter's proxy review encoding is real ffmpeg; model and
            # condition videos are also valid, tiny lavfi CPU fixtures.
            ledger = online.run_online(scene, actions, output, model,
                resize_rgb=lambda image: image.resize((1280, 704)), tensor_ops=Ops)
            self.assertEqual(check(output, scene, actions)['frames'], 13)
            proxy = output/'proxy/00000.png'
            proxy.write_bytes(proxy.read_bytes() + b'tamper')
            with self.assertRaisesRegex(ValueError, 'proxy PNG hash'):
                check(output, scene, actions)

    def test_checker_rejects_modified_action_script_hash(self):
        from experiments.first_person.edenlive_online_check import check
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root/'out'
            def model(feed):
                feed.chunk(0, 3)
                target = output/'model/final.mp4'
                make_video(target, 13, 24, '1280x704')
                for span in feed.spans:
                    preview = output/'model/conditions'/f"{span['latent_start']:04d}.mp4"
                    make_video(preview, span['latent_count'], 6, '1280x704')
                    span['condition_preview'] = str(preview.relative_to(output))
                    span['condition_preview_sha256'] = hashlib.sha256(preview.read_bytes()).hexdigest()
                (output/'result.json').write_text(json.dumps({'chunks': [{'fixture': True}], 'timeline': None}))
                return target
            online.run_online(scene, actions, output, model,
                resize_rgb=lambda image: image.resize((1280, 704)), tensor_ops=Ops)
            payload = json.loads(actions.read_text()); payload['actions'][0]['dt_s'] = .2
            actions.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, 'scene or action script hash'):
                check(output, scene, actions)


if __name__ == '__main__':
    unittest.main()
