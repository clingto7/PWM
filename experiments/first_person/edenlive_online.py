"""Feed first-person action-script RGB frames to EdenLive in AR chunks.

This module adapts the engine-neutral #33 controller to the existing online
EdenLive chunk interface. Physics and proxy rendering happen lazily as each
model chunk requests conditions; no complete proxy video is an input.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

from controller import PLAYER, SceneGeometry, _render, step


def validate_frame_count(count):
    if count < 9 or (count - 1) % 4:
        raise ValueError('frames must be at least 9 and have form 4n+1')
    return (count - 1) // 4 + 1


class ActionProxyFeed:
    """Advance the #33 simulation only through the current model window."""

    def __init__(self, scene, actions_doc, output, *, resize_rgb, tensor_ops,
                 initial_state=None, object_session=None, object_physics=None,
                 object_run=None):
        self.scene = scene
        self.geometry = object_session.geometry if object_session is not None else SceneGeometry.from_scene(scene)
        self.actions = iter(actions_doc['actions'])
        self.frame_count = len(actions_doc['actions'])
        self.output = Path(output)
        self.resize_rgb = resize_rgb
        self.tensor_ops = tensor_ops
        self.object_session, self.object_physics = object_session, object_physics
        self.object_run = str(Path(object_run).resolve()) if object_run else None
        self.next_frame = 0
        self.started = time.perf_counter()
        self.events = []
        self.spans = []
        self.next_latent = 0
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'proxy').mkdir(exist_ok=True)
        if object_session is not None:
            if initial_state is not None:
                raise ValueError('object-aware feed uses the authenticated #36 initial state')
            self.state = object_session.state
        else:
            start = initial_state or actions_doc.get('initial_position_m')
            if start is None:
                start = next(([0.0, self.geometry.floor_y, z]
                              for z in [i / 100 for i in range(35, 101, 5)]
                              if self.geometry.can_occupy(0, z)), None)
            if (start is None or len(start) != 3
                    or abs(float(start[1]) - self.geometry.floor_y) > 1e-6
                    or not self.geometry.can_occupy(float(start[0]), float(start[2]))):
                raise ValueError('no supported initial player position in inferred trusted geometry')
            self.state = {'position_m': list(map(float, start)), 'velocity_y_m_s': 0.0,
                          'yaw_deg': float(scene['camera'].get('yaw_deg', 0)),
                          'pitch_deg': float(scene['camera'].get('pitch_deg', 0)),
                          'grounded': True, 'upright': True,
                          'eye_height_m': float(scene['scale_prior']['player_eye_height_m'])}

    def _advance(self):
        index = self.next_frame
        action_started = time.perf_counter()
        action = next(self.actions)
        object_frame = None
        if self.object_session is not None:
            object_frame = self.object_session.advance(action, index)
            self.state = object_frame['player']
        else:
            self.state = step(self.geometry, self.state, action, float(action['dt_s']),
                              {**PLAYER, 'radius_m': self.geometry.radius,
                               'eye_height_m': self.state['eye_height_m']})
        physics_elapsed = time.perf_counter() - action_started
        render_started = time.perf_counter()
        size = (self.scene['camera']['image_width'], self.scene['camera']['image_height'])
        image = (self.object_physics.render(self.scene, object_frame['object'], self.state, size=size)
                 if object_frame is not None else _render(self.scene, self.state, size))
        render_elapsed = time.perf_counter() - render_started
        proxy_path = self.output / 'proxy' / f'{index:05d}.png'
        proxy_started = time.perf_counter()
        image.save(proxy_path)
        review_frame = self.output / 'proxy_frames' / f'{index:04d}'
        review_frame.mkdir(parents=True, exist_ok=True)
        image.save(review_frame / 'proxy_rgb.png')
        proxy_elapsed = time.perf_counter() - proxy_started
        row = {'index': index, 'action': action, 'dt_s': float(action['dt_s']),
               'action_received_wall_s': action_started - self.started,
               'player': {k: v for k, v in self.state.items()},
               'physics_wall_s': physics_elapsed, 'proxy_render_wall_s': render_elapsed,
               'proxy_save_wall_s': proxy_elapsed,
               'proxy_png': str(proxy_path.relative_to(self.output)),
               'proxy_sha256': hashlib.sha256(proxy_path.read_bytes()).hexdigest()}
        if object_frame is not None:
            row.update({'object': object_frame['object'], 'contact': object_frame['contact'],
                        'contacts': object_frame['contacts']})
        self.events.append(row)
        with (self.output / 'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        self.next_frame += 1
        return image

    def chunk(self, latent_start, latent_count):
        if (not isinstance(latent_start, int) or isinstance(latent_start, bool)
                or not isinstance(latent_count, int) or isinstance(latent_count, bool)
                or latent_count < 1 or latent_count > 3 or latent_start != self.next_latent):
            raise ValueError('online proxy chunks must be requested once, in latent order, in sizes 1..3')
        samples = [4 * index for index in range(latent_start, latent_start + latent_count)]
        if (not samples or samples[-1] >= self.frame_count
                or (self.spans and latent_start != self.spans[-1]['latent_start'] +
                    self.spans[-1]['latent_count'])):
            raise ValueError('online proxy chunks must arrive once, in latent order')
        sampled = []
        while self.next_frame <= samples[-1]:
            sampled.append(self._advance())
        chosen = [sampled[index - (self.next_frame - len(sampled))]
                  for index in samples]
        resize_started = time.perf_counter()
        resized = [self.resize_rgb(image) for image in chosen]
        resize_elapsed = time.perf_counter() - resize_started
        tensors = [self.tensor_ops.to_tensor(image) for image in resized]
        control = self.tensor_ops.stack(tensors, dim=1).unsqueeze(0)
        span = {'latent_start': latent_start, 'latent_count': latent_count,
                'source_frame_indices': samples, 'physics_frames_through': self.next_frame - 1,
                'proxy_sha256': [self.events[i]['proxy_sha256'] for i in samples],
                'resize_wall_s': resize_elapsed,
                'model_condition_ready_wall_s': time.perf_counter() - self.started}
        self.spans.append(span)
        self.next_latent = latent_start + latent_count
        return control

    def finish(self):
        while self.next_frame < self.frame_count:
            self._advance()


class DA3ObservedGridFeed(ActionProxyFeed):
    """Chunk-lazy first-person feed over an authenticated DA3 observed grid."""

    def __init__(self, scene, actions_doc, output, *, scene_run, actions_path,
                 resize_rgb, tensor_ops):
        experiments = str(Path(__file__).resolve().parents[1])
        if experiments not in sys.path:
            sys.path.insert(0, experiments)
        from indoor_static import da3_first_person, da3_scene_builder, da3_proxy_renderer

        self.scene, self.actions_doc = scene, actions_doc
        self.geometry = da3_first_person.DA3GridGeometry(scene)
        self.physics = da3_first_person
        self.actions = iter(actions_doc['actions'])
        self.frame_count = len(actions_doc['actions'])
        self.output = Path(output)
        self.resize_rgb, self.tensor_ops = resize_rgb, tensor_ops
        self.object_session = self.object_physics = self.object_run = None
        self.next_frame = 0
        self.started = time.perf_counter()
        self.events, self.spans = [], []
        self.next_latent = 0
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'proxy').mkdir(exist_ok=True)
        self.state = da3_first_person.initial_state(self.geometry, actions_doc)
        camera = scene.get('camera', {})
        self.renderer = da3_proxy_renderer.GridRenderer(scene,
            (camera.get('image_width', 160), camera.get('image_height', 120)))
        scene_run = Path(scene_run).resolve()
        scene_record = da3_scene_builder.check(scene_run)
        scene_path = scene_run / 'scene.json'
        if json.loads(scene_path.read_text()) != scene:
            raise ValueError('DA3 scene-run scene differs from requested scene input')
        self.lineage = {
            'scene_run_path': str(scene_run),
            'scene_run_sha256': hashlib.sha256((scene_run / 'run.json').read_bytes()).hexdigest(),
            'observation_run_path': str(Path(scene_record['observation_dir']).resolve() / 'run.json'),
            'observation_run_sha256': scene_record['observation_run_sha256'],
            'observation_manifest_sha256': scene_record['observation_manifest_sha256'],
            'scene_path': str(scene_path.resolve()),
            'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
            'actions_path': str(Path(actions_path).resolve()),
            'actions_sha256': hashlib.sha256(Path(actions_path).read_bytes()).hexdigest(),
            'physics': 'da3-observed-grid-capsule-v1',
        }

    def _advance(self):
        index = self.next_frame
        action_started = time.perf_counter()
        action = next(self.actions)
        step = self.physics.advance(self.geometry, self.state, action, index)
        self.state = step['player']
        physics_elapsed = time.perf_counter() - action_started
        render_started = time.perf_counter()
        image = self.renderer.render(self.state)
        render_elapsed = time.perf_counter() - render_started
        proxy_path = self.output / 'proxy' / f'{index:05d}.png'
        save_started = time.perf_counter()
        image.save(proxy_path)
        review_frame = self.output / 'proxy_frames' / f'{index:04d}'
        review_frame.mkdir(parents=True, exist_ok=True)
        image.save(review_frame / 'proxy_rgb.png')
        save_elapsed = time.perf_counter() - save_started
        row = {'index': index, 'action': action, 'dt_s': float(action['dt_s']),
               'action_received_wall_s': action_started - self.started,
               'player': step['player'], 'support': step['support'],
               'obstacle': step['obstacle'],
               'physics_wall_s': physics_elapsed, 'proxy_render_wall_s': render_elapsed,
               'proxy_save_wall_s': save_elapsed,
               'proxy_png': str(proxy_path.relative_to(self.output)),
               'proxy_sha256': hashlib.sha256(proxy_path.read_bytes()).hexdigest()}
        self.events.append(row)
        with (self.output / 'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        self.next_frame += 1
        return image


class DA3MultiviewObjectFeed(DA3ObservedGridFeed):
    """Chunk-lazy feed from an authenticated multiview object replay."""

    def __init__(self, scene, actions_doc, output, *, scene_path, actions_path,
                 replay_run, resize_rgb, tensor_ops):
        experiments = str(Path(__file__).resolve().parents[1])
        if experiments not in sys.path:
            sys.path.insert(0, experiments)
        indoor_static = str(Path(experiments) / 'indoor_static')
        if indoor_static not in sys.path:
            sys.path.insert(0, indoor_static)
        indoor_objects = str(Path(experiments) / 'indoor_objects')
        if indoor_objects not in sys.path:
            sys.path.insert(0, indoor_objects)
        from indoor_static import (da3_multiview_object_replay as replay_mod,
                                   da3_multiview_object_proxy_renderer as renderer_mod)

        scene_path, actions_path, replay_run = map(
            lambda value: Path(value).resolve(), (scene_path, actions_path, replay_run))
        verified_scene, verified_run, _scene_doc, runtime_scene, replay_record = renderer_mod._verified(
            scene_path, replay_run)
        if verified_scene != scene_path or verified_run != replay_run:
            raise ValueError('checked replay is bound to a different scene or replay directory')
        if json.loads(scene_path.read_text()) != scene:
            raise ValueError('checked DA3 replay scene differs from requested scene input')
        if Path(replay_record['actions_path']).resolve() != actions_path:
            raise ValueError('checked DA3 replay is bound to different action input')
        actions_hash = hashlib.sha256(actions_path.read_bytes()).hexdigest()
        if replay_record['actions_sha256'] != actions_hash:
            raise ValueError('checked DA3 replay action hash differs from requested actions')
        if actions_doc != json.loads(actions_path.read_text()):
            raise ValueError('requested action document differs from authenticated action input')
        proxy_path = Path(replay_record['proxy_path']).resolve()
        proxy_artifact = json.loads(proxy_path.read_text())
        shape = proxy_artifact.get('proxy', {})
        if len(actions_doc.get('actions', [])) != len(replay_record.get('steps', [])):
            raise ValueError('checked replay frame count differs from requested actions')

        self.scene, self.actions_doc = scene, actions_doc
        self.physics = replay_mod
        self.actions = iter(actions_doc['actions'])
        self.frame_count = len(actions_doc['actions'])
        self.output = Path(output)
        self.resize_rgb, self.tensor_ops = resize_rgb, tensor_ops
        self.object_session = replay_mod.ObjectPlayerSession(scene, shape, proxy_artifact, actions_doc)
        camera = scene.get('camera', {})
        self.renderer = renderer_mod.ObjectGridRenderer(runtime_scene,
            (camera.get('image_width', 160), camera.get('image_height', 120)))
        self.next_frame = 0
        self.started = time.perf_counter()
        self.events, self.spans = [], []
        self.next_latent = 0
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'proxy').mkdir(exist_ok=True)
        self.state = self.object_session.state
        self.simulation_time_s = 0.0
        self.lineage = {
            'mode': 'da3-multiview-object-session-v1',
            'scene_path': str(scene_path), 'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
            'actions_path': str(actions_path), 'actions_sha256': actions_hash,
            'replay_run_path': str(replay_run),
            'replay_sha256': hashlib.sha256((replay_run / 'replay.json').read_bytes()).hexdigest(),
            'proxy_path': str(proxy_path), 'proxy_sha256': hashlib.sha256(proxy_path.read_bytes()).hexdigest(),
            'scene_builder_run_path': replay_record['scene_builder_run_path'],
            'scene_builder_run_sha256': replay_record['scene_builder_run_sha256'],
            'scene_dir_path': replay_record['scene_dir_path'],
            'scene_run_sha256': replay_record['scene_run_sha256'],
            'da3_run_path': replay_record['da3_run_path'],
            'da3_run_sha256': replay_record['da3_run_sha256'],
            'association_run_path': replay_record['association_run_path'],
            'association_sha256': replay_record['association_sha256'],
            'proposal_run_path': replay_record['proposal_run_path'],
            'proposal_manifest_sha256': replay_record['proposal_manifest_sha256'],
            'rgb_source_path': replay_record['rgb_source_path'],
            'rgb_manifest_sha256': replay_record['rgb_manifest_sha256'],
        }

    def _advance(self):
        index = self.next_frame
        frame_started = time.perf_counter()
        action_started = time.perf_counter()
        action = next(self.actions)
        player_object_started = time.perf_counter()
        step = self.object_session.advance(action)
        player_object_elapsed = time.perf_counter() - player_object_started
        self.state = step['player']
        render_started = time.perf_counter()
        image = self.renderer.render_object(step['player'], step['object'])
        render_elapsed = time.perf_counter() - render_started
        proxy_path = self.output / 'proxy' / f'{index:05d}.png'
        save_started = time.perf_counter()
        image.save(proxy_path)
        review_frame = self.output / 'proxy_frames' / f'{index:04d}'
        review_frame.mkdir(parents=True, exist_ok=True)
        image.save(review_frame / 'proxy_rgb.png')
        save_elapsed = time.perf_counter() - save_started
        self.simulation_time_s += float(action['dt_s'])
        row = {'index': index, 'action': action, 'dt_s': float(action['dt_s']),
               'frame_time_s': round(self.simulation_time_s, 9),
               'action_received_wall_s': action_started - self.started,
               'player': step['player'], 'object': step['object'],
               'contacts': step['contacts'], 'player_object_wall_s': player_object_elapsed,
               'proxy_render_wall_s': render_elapsed, 'proxy_save_wall_s': save_elapsed,
               'frame_wall_s': time.perf_counter() - frame_started,
               'proxy_png': str(proxy_path.relative_to(self.output)),
               'proxy_sha256': hashlib.sha256(proxy_path.read_bytes()).hexdigest()}
        self.events.append(row)
        with (self.output / 'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        self.next_frame += 1
        return image


def run_online(scene_path, actions_path, output, model_runner, *, resize_rgb,
               tensor_ops, initial_state=None, feed_factory=None, object_run=None,
               first_frame=None, multiview_object_replay_run=None):
    """Run a supplied chunk model callback and always leave a stage ledger.

    ``model_runner(feed)`` must call ``feed.chunk(start, count)`` in latent
    order and return the final video path or a model-specific result. The
    callback is the narrow bridge to ``experiments/skeleton/edenlive_online``;
    it keeps model imports and CUDA requirements out of the reusable adapter.
    """
    scene_path, actions_path, output = map(lambda p: Path(p).resolve(),
                                          (scene_path, actions_path, output))
    scene = json.loads(scene_path.read_text())
    actions_doc = json.loads(actions_path.read_text())
    if multiview_object_replay_run is not None and (object_run is not None or initial_state is not None):
        raise ValueError('multiview object replay mode does not accept legacy object-run or initial-state inputs')
    first_frame = Path(first_frame).resolve() if first_frame is not None else None
    first_frame_sha256 = hashlib.sha256(first_frame.read_bytes()).hexdigest() if first_frame else None
    object_module = object_session = object_artifact = None
    object_binding = None
    if object_run is not None:
        object_path = Path(object_run).resolve()
        experiments = str(Path(__file__).resolve().parents[1])
        if experiments not in sys.path:
            sys.path.insert(0, experiments)
        import importlib
        object_module = importlib.import_module('indoor_objects.object_physics')
        audit = object_module.check(object_path)
        if not audit.get('passed'):
            raise ValueError(f'#36 object run failed authentication: {audit}')
        replay_path, manifest_path = object_path / 'replay.json', object_path / 'manifest.json'
        object_artifact = json.loads(replay_path.read_text())
        if (object_artifact.get('scene_sha256') != hashlib.sha256(scene_path.read_bytes()).hexdigest()
                or object_artifact.get('actions_sha256') != hashlib.sha256(actions_path.read_bytes()).hexdigest()):
            raise ValueError('#36 object run scene/actions hashes do not match current inputs')
        object_session = object_module.ObjectSession(scene, json.loads(json.dumps(object_artifact['object'])),
            actions_doc, object_artifact['collision_layer'])
        object_binding = {'path': str(object_path), 'replay_sha256': hashlib.sha256(replay_path.read_bytes()).hexdigest(),
                          'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    if not isinstance(actions_doc.get('actions'), list) or not actions_doc['actions']:
        raise ValueError('action script must contain a nonempty actions list')
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ledger = {'schema': 'pwm.first-person-edenlive-online.v1',
              'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
              'actions_sha256': hashlib.sha256(actions_path.read_bytes()).hexdigest(),
              'frame_count': len(actions_doc['actions']), 'fps': 24,
              'model': 'EdenLive online chunk runner', 'status': 'running'}
    if object_binding:
        ledger['object_run'] = object_binding
    if first_frame is not None:
        ledger['first_frame_path'] = str(first_frame)
        ledger['first_frame_sha256'] = first_frame_sha256
    (output / 'action_timeline.json').write_text(json.dumps(ledger, indent=2, sort_keys=True) + '\n')
    stage = 'physics_proxy'
    feed = None
    try:
        if feed_factory:
            feed = feed_factory(scene, actions_doc, output, object_session, object_module, object_run)
        elif multiview_object_replay_run is not None:
            feed = DA3MultiviewObjectFeed(scene, actions_doc, output,
                scene_path=scene_path, actions_path=actions_path,
                replay_run=multiview_object_replay_run,
                resize_rgb=resize_rgb, tensor_ops=tensor_ops)
        else:
            feed = (
                ActionProxyFeed(scene, actions_doc, output, resize_rgb=resize_rgb,
                                tensor_ops=tensor_ops, initial_state=initial_state,
                                object_session=object_session, object_physics=object_module,
                                object_run=object_run))
        if getattr(feed, 'lineage', None):
            ledger['observed_grid'] = feed.lineage
        stage = 'model_chunks'
        model_started = time.perf_counter()
        result = model_runner(feed)
        if feed.next_frame < feed.frame_count:
            stage = 'proxy_completion'
            feed.finish()
        ledger['model_wall_s'] = time.perf_counter() - model_started
        if not (output / 'model' / 'final.mp4').is_file():
            raise RuntimeError('model runner returned without writing model/final.mp4')
        ledger['model_output'] = 'model/final.mp4'
        ledger['model_output_sha256'] = hashlib.sha256(
            (output / 'model' / 'final.mp4').read_bytes()).hexdigest()
        stage = 'proxy_completion'
        feed.finish()
        review_started = time.perf_counter()
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-framerate', '24', '-i', str(output / 'proxy_frames' / '%04d/proxy_rgb.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        str(output / 'proxy_review.mp4')], check=True)
        ledger['proxy_video_wall_s'] = time.perf_counter() - review_started
        ledger['proxy_review_video'] = 'proxy_review.mp4'
        ledger['proxy_review_video_sha256'] = hashlib.sha256(
            (output / 'proxy_review.mp4').read_bytes()).hexdigest()
        result_path = output / 'result.json'
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            result.update({'action_timeline': 'action_timeline.json',
                           'proxy_review_video': 'proxy_review.mp4',
                           'proxy_review_video_sha256': ledger['proxy_review_video_sha256']})
            if first_frame is not None:
                result.update({'first_frame_path': str(first_frame),
                               'first_frame_sha256': ledger['first_frame_sha256']})
            result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
            ledger['model_chunks'] = result.get('chunks', [])
            ledger['model_timeline'] = result.get('timeline')
        ledger.update({'status': 'complete', 'failure_stage': None,
                       'action_physics_proxy': feed.events, 'spans': feed.spans,
                       'model_chunks': (json.loads((output / 'result.json').read_text()).get('chunks', [])
                                        if (output / 'result.json').is_file() else []),
                       'model_timeline': (json.loads((output / 'result.json').read_text()).get('timeline')
                                          if (output / 'result.json').is_file() else None),
                       'steps_jsonl': feed.events,
                       'total_wall_s': time.perf_counter() - started,
                       'model_result': str(result) if result is not None else None})
    except Exception as exc:
        ledger.update({'status': 'failed', 'failure_stage': stage,
                       'error_type': type(exc).__name__, 'error': str(exc),
                       'total_wall_s': time.perf_counter() - started,
                       'action_physics_proxy': feed.events if feed else [],
                       'steps_jsonl': [json.loads(line) for line in
                           (output / 'steps.jsonl').read_text().splitlines()]
                           if (output / 'steps.jsonl').is_file() else [],
                       'spans': feed.spans if feed else []})
        if feed is not None and getattr(feed, 'lineage', None):
            ledger['observed_grid'] = feed.lineage
        raise
    finally:
        (output / 'action_timeline.json').write_text(
            json.dumps(ledger, indent=2, sort_keys=True) + '\n')
    return ledger


def load_runner(path=None):
    """Load the checked-in skeleton runner by path, without CUDA imports yet."""
    runner_path = Path(path) if path else Path(__file__).parents[1] / 'skeleton' / 'edenlive_online.py'
    spec = importlib.util.spec_from_file_location('pwm_edenlive_online_runner', runner_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load EdenLive runner at {runner_path}')
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    if str(runner_path.parent) not in sys.path:
        sys.path.insert(0, str(runner_path.parent))
    spec.loader.exec_module(runner)
    return runner


def run_edenlive(scene_path, actions_path, first_frame, output, config_path, *,
                 prompt='', initial_state=None, runner=None, tensor_ops=None, object_run=None,
                 da3_scene_run=None, da3_multiview_object_replay_run=None):
    """Concrete entrypoint using the existing skeleton EdenLive model code."""
    import yaml
    import torch

    scene_path, actions_path, first_frame, output, config_path = map(
        lambda value: Path(value).resolve(),
        (scene_path, actions_path, first_frame, output, config_path))
    if da3_multiview_object_replay_run is not None:
        if da3_scene_run is not None or object_run is not None or initial_state is not None:
            raise ValueError('multiview object replay mode cannot be combined with other scene/object modes')
        da3_multiview_object_replay_run = Path(da3_multiview_object_replay_run).resolve()
    if da3_scene_run is not None:
        if object_run is not None or initial_state is not None:
            raise ValueError('DA3 observed-grid mode does not accept object-run or RGB initial-state inputs')
        da3_scene_run = Path(da3_scene_run).resolve()
        if scene_path != (da3_scene_run / 'scene.json').resolve():
            raise ValueError('--scene must be the scene.json inside --da3-scene-run')
    scene = json.loads(scene_path.read_text())
    actions_doc = json.loads(actions_path.read_text())
    validate_frame_count(len(actions_doc.get('actions', [])))
    config = yaml.safe_load(config_path.read_text())
    config['_source'] = str(config_path)
    model_runner = runner or load_runner()
    resize = model_runner.resize_proxy_cuda

    if tensor_ops is None:
        class TorchOps:
            @staticmethod
            def to_tensor(frame):
                return frame

            stack = staticmethod(torch.stack)
        tensor_ops = TorchOps

        def resize_frame(image):
            import numpy as np
            cuda_rgb = torch.from_numpy(np.asarray(image).copy()).to('cuda')
            return resize(cuda_rgb)
    else:
        resize_frame = resize

    feed_factory = (lambda scene_doc, actions_doc, root, session, physics, obj_path:
        DA3MultiviewObjectFeed(scene_doc, actions_doc, root,
            scene_path=scene_path, actions_path=actions_path,
            replay_run=da3_multiview_object_replay_run,
            resize_rgb=resize_frame, tensor_ops=tensor_ops)) if da3_multiview_object_replay_run is not None else (
        lambda scene_doc, actions_doc, root, session, physics, obj_path:
        DA3ObservedGridFeed(scene_doc, actions_doc, root, scene_run=da3_scene_run,
                            actions_path=actions_path, resize_rgb=resize_frame,
                            tensor_ops=tensor_ops)) if da3_scene_run is not None else (
        lambda scene_doc, actions_doc, root, session, physics, obj_path: ActionProxyFeed(
            scene_doc, actions_doc, root, resize_rgb=resize_frame,
            tensor_ops=tensor_ops, initial_state=initial_state,
            object_session=session, object_physics=physics, object_run=obj_path))
    return run_online(scene_path, actions_path, output,
                      lambda feed: model_runner.run_with_feed(
                          first_frame, output, config, feed,
                          frames=len(actions_doc['actions']), prompt=prompt,
                          initialized_output_contract=output),
                      resize_rgb=resize_frame, tensor_ops=tensor_ops,
                      initial_state=initial_state,
                      object_run=object_run, first_frame=first_frame,
                      feed_factory=feed_factory)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('actions', type=Path)
    parser.add_argument('first_frame', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--prompt', default='')
    parser.add_argument('--runner', type=Path, help='existing skeleton edenlive_online.py')
    parser.add_argument('--object-run', type=Path, help='authenticated #36 object physics artifact directory')
    parser.add_argument('--da3-scene-run', type=Path,
                        help='opt in to an authenticated DA3 observed-grid scene run')
    parser.add_argument('--da3-multiview-object-replay-run', type=Path,
                        help='opt in to an authenticated incremental DA3 multiview object replay')
    args = parser.parse_args()
    run_edenlive(args.scene, args.actions, args.first_frame, args.output, args.config,
                 prompt=args.prompt, runner=load_runner(args.runner) if args.runner else None,
                 object_run=args.object_run, da3_scene_run=args.da3_scene_run,
                 da3_multiview_object_replay_run=args.da3_multiview_object_replay_run)


if __name__ == '__main__':
    main()
