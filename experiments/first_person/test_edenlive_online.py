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

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import edenlive_online as online
from test_controller import scene_data


def make_video(path, frames, fps, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi',
        '-i', f'color=c=red:s={size}:r={fps}', '-frames:v', str(frames),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True)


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
        from edenlive_online_check import check
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root/'out'
            observed = {}
            def model(feed):
                # Chunk size 3 latent frames covers all 13 decoded action frames.
                feed.chunk(0, 3)
                feed.finish()
                model_path = output/'model/final.mp4'
                make_video(model_path, 13, 24, '1280x704')
                for span in feed.spans:
                    preview = output/'model/conditions'/f"{span['latent_start']:04d}.mp4"
                    make_video(preview, span['latent_count'], 6, '1280x704')
                    span['condition_preview'] = str(preview.relative_to(output))
                    span['condition_preview_sha256'] = hashlib.sha256(preview.read_bytes()).hexdigest()
                feed.spans.append({'latent_start': 3, 'latent_count': 1,
                    'source_frame_indices': [12], 'physics_frames_through': 12,
                    'proxy_sha256': [feed.events[12]['proxy_sha256']],
                    'condition_preview': 'model/conditions/0003.mp4',
                    'condition_preview_sha256': ''})
                make_video(output/'model/conditions/0003.mp4', 1, 6, '1280x704')
                feed.spans[-1]['condition_preview_sha256'] = hashlib.sha256(
                    (output/'model/conditions/0003.mp4').read_bytes()).hexdigest()
                chunk_dir = output/'model/chunks'; chunk_dir.mkdir(parents=True)
                first_chunk, last_chunk = chunk_dir/'0000.mp4', chunk_dir/'0001.mp4'
                make_video(first_chunk, 9, 24, '1280x704')
                make_video(last_chunk, 4, 24, '1280x704')
                chunk_events = [
                    {'chunk_index': 0, 'latent_start': 0, 'latent_count': 3,
                     'decoded_frame_start': 0, 'decoded_frame_end_exclusive': 9,
                     'video': 'chunks/0000.mp4', 'sha256': hashlib.sha256(first_chunk.read_bytes()).hexdigest()},
                    {'chunk_index': 1, 'latent_start': 3, 'latent_count': 1,
                     'decoded_frame_start': 9, 'decoded_frame_end_exclusive': 13,
                     'video': 'chunks/0001.mp4', 'sha256': hashlib.sha256(last_chunk.read_bytes()).hexdigest()}]
                (output/'model/chunks.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in chunk_events))
                (output/'result.json').write_text(json.dumps({'chunks': chunk_events, 'timeline': None}))
                observed['output'] = model_path
                return model_path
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
        from edenlive_online_check import check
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
