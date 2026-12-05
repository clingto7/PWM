"""Read-only audit for first-person online EdenLive artifacts."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nonnegative_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def video_info(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames', '-of', 'json',
        str(path)], check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1:
        raise ValueError(f'expected one video stream: {path}')
    return streams[0]


def require_video(path, frames, fps, size=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    info = video_info(path)
    if int(info['nb_frames']) != frames or info['r_frame_rate'] != f'{fps}/1':
        raise ValueError(f'wrong frame count or FPS in {path}: {info}')
    if size and (int(info['width']), int(info['height'])) != tuple(size):
        raise ValueError(f'wrong video size in {path}: {info}')


def read_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_multiview_object_events(root, scene_path, actions_path, actions_doc, events, binding):
    """Re-authenticate and replay the incremental multiview object feed."""
    root, scene_path, actions_path = map(lambda value: Path(value).resolve(),
                                         (root, scene_path, actions_path))
    experiments = str(Path(__file__).resolve().parents[1])
    if experiments not in sys.path:
        sys.path.insert(0, experiments)
    for package in ('indoor_static', 'indoor_objects'):
        package_path = str(Path(experiments) / package)
        if package_path not in sys.path:
            sys.path.insert(0, package_path)
    from indoor_static import (da3_multiview_object_replay as replay_mod,
                               da3_multiview_object_proxy_renderer as renderer_mod)

    replay_run = Path(binding.get('replay_run_path', '')).resolve()
    verified_scene, verified_run, scene_doc, runtime_scene, replay_record = renderer_mod._verified(
        scene_path, replay_run)
    if verified_scene != scene_path or verified_run != replay_run:
        raise ValueError('multiview object replay is bound to a different scene or replay run')
    replay_path = replay_run / 'replay.json'
    proxy_path = Path(replay_record['proxy_path']).resolve()
    actions_hash, scene_hash = digest(actions_path), digest(scene_path)
    expected_binding = {
        'mode': 'da3-multiview-object-session-v1',
        'scene_path': str(scene_path), 'scene_sha256': scene_hash,
        'actions_path': str(actions_path), 'actions_sha256': actions_hash,
        'replay_run_path': str(replay_run), 'replay_sha256': digest(replay_path),
        'proxy_path': str(proxy_path), 'proxy_sha256': digest(proxy_path),
    }
    for field in ('scene_builder_run_path', 'scene_builder_run_sha256',
                  'scene_dir_path', 'scene_run_sha256', 'da3_run_path', 'da3_run_sha256',
                  'association_run_path', 'association_sha256', 'proposal_run_path',
                  'proposal_manifest_sha256', 'rgb_source_path', 'rgb_manifest_sha256'):
        expected_binding[field] = replay_record[field]
    if any(binding.get(key) != value for key, value in expected_binding.items()):
        raise ValueError('multiview object scene/proxy/action lineage differs from online ledger')
    if replay_record.get('actions_path') != str(actions_path) or replay_record.get('actions_sha256') != actions_hash:
        raise ValueError('multiview object replay action binding differs from checker inputs')

    proxy_artifact = json.loads(proxy_path.read_text())
    expected_steps = replay_mod.replay(scene_doc, proxy_artifact['proxy'],
                                       proxy_artifact, actions_doc)['steps']
    if len(expected_steps) != len(events) or len(events) != len(actions_doc['actions']):
        raise ValueError('multiview object replay frame count differs from online events')
    camera = scene_doc.get('camera', {})
    renderer = renderer_mod.ObjectGridRenderer(runtime_scene,
        (camera.get('image_width', 160), camera.get('image_height', 120)))
    from PIL import Image
    import numpy as np

    elapsed = 0.0
    for index, (event, action, expected) in enumerate(zip(events, actions_doc['actions'], expected_steps)):
        if (event.get('index') != index or event.get('action') != action
                or event.get('dt_s') != float(action['dt_s'])):
            raise ValueError(f'multiview object action {index} is missing, reordered, or mismatched')
        if any(event.get(key) != expected[key] for key in ('player', 'object', 'contacts')):
            raise ValueError(f'multiview object/player/contact replay differs at step {index}')
        elapsed += float(action['dt_s'])
        if event.get('frame_time_s') != round(elapsed, 9):
            raise ValueError(f'multiview object frame timing differs at step {index}')
        if index and event.get('action_received_wall_s', -1) < events[index - 1].get('action_received_wall_s', -1):
            raise ValueError('multiview object event timing is out of order')
        timing_keys = ('action_received_wall_s', 'player_object_wall_s',
                       'proxy_render_wall_s', 'proxy_save_wall_s', 'frame_wall_s')
        if any(not nonnegative_time(event.get(key)) for key in timing_keys):
            raise ValueError(f'multiview object step {index} is missing nonnegative timing measurements')
        proxy_rel = Path(event.get('proxy_png', ''))
        if proxy_rel.is_absolute() or '..' in proxy_rel.parts:
            raise ValueError('unsafe proxy path in multiview object step ledger')
        proxy = root / proxy_rel
        with Image.open(proxy) as saved:
            actual = np.asarray(saved.convert('RGB'))
        expected_image = np.asarray(renderer.render_object(expected['player'], expected['object']).convert('RGB'))
        if not np.array_equal(actual, expected_image):
            raise ValueError(f'multiview object proxy pixels differ at step {index}')
        if digest(proxy) != event.get('proxy_sha256'):
            raise ValueError(f'proxy PNG hash differs at step {index}')


def check(root, scene_path, actions_path):
    root = Path(root).resolve()
    scene_path, actions_path = Path(scene_path).resolve(), Path(actions_path).resolve()
    ledger_path = root / 'action_timeline.json'
    ledger = json.loads(ledger_path.read_text())
    actions_doc = json.loads(actions_path.read_text())
    actions = actions_doc.get('actions')
    count = len(actions) if isinstance(actions, list) else 0
    latent_count = (count - 1) // 4 + 1 if count else 0
    if ledger.get('schema') != 'pwm.first-person-edenlive-online.v1' or ledger.get('status') != 'complete':
        raise ValueError('run is not a complete first-person online rollout')
    if ledger.get('scene_sha256') != digest(scene_path) or ledger.get('actions_sha256') != digest(actions_path):
        raise ValueError('scene or action script hash differs from the run ledger')
    if ('first_frame_sha256' in ledger) != ('first_frame_path' in ledger):
        raise ValueError('model first-frame path/hash binding is incomplete')
    if ledger.get('first_frame_sha256') is not None:
        first_frame = Path(ledger.get('first_frame_path', ''))
        if not first_frame.is_file() or digest(first_frame) != ledger['first_frame_sha256']:
            raise ValueError('model first-frame input hash differs from action timeline')
    if count < 9 or (count - 1) % 4 or ledger.get('frame_count') != count or ledger.get('fps') != 24:
        raise ValueError('invalid action count or run FPS')

    events = read_jsonl(root / 'steps.jsonl')
    embedded = ledger.get('action_physics_proxy')
    if events != embedded or len(events) != count:
        raise ValueError('step event ledger is incomplete or differs from steps.jsonl')
    object_binding = ledger.get('object_run')
    object_artifact = object_physics = replay = scene_doc = None
    if object_binding is not None:
        object_root = Path(object_binding.get('path', '')).resolve()
        experiments = str(Path(__file__).resolve().parents[1])
        if experiments not in sys.path:
            sys.path.insert(0, experiments)
        import importlib
        object_physics = importlib.import_module('indoor_objects.object_physics')
        audit = object_physics.check(object_root)
        if not audit.get('passed'):
            raise ValueError(f'#36 object run failed authentication: {audit}')
        replay_path, manifest_path = object_root / 'replay.json', object_root / 'manifest.json'
        if (digest(replay_path) != object_binding.get('replay_sha256')
                or digest(manifest_path) != object_binding.get('manifest_sha256')):
            raise ValueError('#36 object replay or manifest SHA differs from #37 ledger')
        object_artifact = json.loads(replay_path.read_text())
        if (object_artifact.get('scene_sha256') != digest(scene_path)
                or object_artifact.get('actions_sha256') != digest(actions_path)):
            raise ValueError('#36 object run scene/actions hashes do not match #37 inputs')
        scene_doc = json.loads(scene_path.read_text())
        replay = object_physics.replay(scene_doc,
            json.loads(json.dumps(object_artifact['object'])), actions_doc,
            object_artifact['collision_layer'])
    grid_binding = ledger.get('observed_grid')
    grid_replay = grid_renderer = grid_module = None
    input_scene_doc = json.loads(scene_path.read_text())
    is_da3_scene = input_scene_doc.get('schema') == 'pwm.da3-indoor-static-scene.v1'
    if is_da3_scene != (grid_binding is not None):
        raise ValueError('DA3 observed-grid runs require their authenticated lineage binding')
    if grid_binding is not None and object_binding is not None:
        raise ValueError('online run cannot mix DA3 observed-grid and #36 object bindings')
    if grid_binding is not None:
        if grid_binding.get('mode') == 'da3-multiview-object-session-v1':
            check_multiview_object_events(root, scene_path, actions_path, actions_doc,
                                          events, grid_binding)
        elif 'mode' in grid_binding:
            raise ValueError('unsupported observed-grid online mode')
        else:
            experiments = str(Path(__file__).resolve().parents[1])
            if experiments not in sys.path:
                sys.path.insert(0, experiments)
            from indoor_static import da3_first_person, da3_scene_builder, da3_proxy_renderer
            scene_run = Path(grid_binding.get('scene_run_path', '')).resolve()
            scene_run_record = da3_scene_builder.check(scene_run)
            scene_record_path = scene_run / 'run.json'
            scene_record = json.loads(scene_record_path.read_text())
            observation_record_path = Path(scene_record['observation_dir']).resolve() / 'run.json'
            scene_doc = input_scene_doc
            if (scene_path != (scene_run / 'scene.json').resolve()
                    or grid_binding.get('scene_path') != str(scene_path)
                    or grid_binding.get('scene_sha256') != digest(scene_path)
                    or grid_binding.get('scene_run_sha256') != digest(scene_record_path)
                    or grid_binding.get('observation_run_path') != str(observation_record_path)
                    or grid_binding.get('observation_run_sha256') != scene_record.get('observation_run_sha256')
                    or grid_binding.get('observation_manifest_sha256') != scene_record.get('observation_manifest_sha256')
                    or grid_binding.get('actions_path') != str(actions_path)
                    or grid_binding.get('actions_sha256') != digest(actions_path)
                    or grid_binding.get('physics') != 'da3-observed-grid-capsule-v1'):
                raise ValueError('DA3 observed-grid scene/observation/action lineage differs from online ledger')
            if not scene_run_record or not observation_record_path.is_file():
                raise ValueError('DA3 scene or observation lineage is incomplete')
            grid_module = da3_first_person
            grid_replay = da3_first_person.replay(scene_doc, actions_doc)
            camera = scene_doc.get('camera', {})
            grid_renderer = da3_proxy_renderer.GridRenderer(scene_doc,
                (camera.get('image_width', 160), camera.get('image_height', 120)))
    expected_actions = actions
    for index, (event, action) in enumerate(zip(events, expected_actions)):
        if event.get('index') != index or event.get('action') != action or event.get('dt_s') != float(action['dt_s']):
            raise ValueError(f'action step {index} is missing, reordered, or mismatched')
        proxy_rel = Path(event.get('proxy_png', ''))
        if proxy_rel.is_absolute() or '..' in proxy_rel.parts:
            raise ValueError('unsafe proxy path in step ledger')
        proxy = root / proxy_rel
        if replay is not None:
            expected = replay[index]
            if (event.get('player') != expected['player'] or event.get('object') != expected['object']
                    or event.get('contact') != expected['contact']
                    or event.get('contacts') != expected['contacts']):
                raise ValueError(f'#36 object/player/contact replay differs at step {index}')
            from PIL import Image
            import numpy as np
            with Image.open(proxy) as source_image:
                proxy_image = source_image.convert('RGB')
                expected_image = object_physics.render(scene_doc,
                    expected['object'], expected['player'], size=proxy_image.size)
                if not np.array_equal(np.asarray(proxy_image), np.asarray(expected_image)):
                    raise ValueError(f'object proxy pixels differ at step {index}')
        if index and event.get('action_received_wall_s', -1) < events[index - 1].get('action_received_wall_s', -1):
            raise ValueError('step event timing is out of order')
        step_timing = ('action_received_wall_s', 'proxy_render_wall_s', 'proxy_save_wall_s')
        if grid_binding is not None and grid_binding.get('mode') == 'da3-multiview-object-session-v1':
            step_timing += ('player_object_wall_s', 'frame_wall_s')
        else:
            step_timing += ('physics_wall_s',)
        if any(not nonnegative_time(event.get(key)) for key in step_timing):
            raise ValueError(f'step {index} is missing nonnegative online timing measurements')
        if grid_replay is not None:
            expected = grid_replay['steps'][index]
            if (event.get('player') != expected['player']
                    or event.get('support') != expected['support']
                    or event.get('obstacle') != expected['obstacle']):
                raise ValueError(f'DA3 observed-grid replay differs at step {index}')
            from PIL import Image
            import numpy as np
            with Image.open(proxy) as saved:
                actual = np.asarray(saved.convert('RGB'))
            expected_image = np.asarray(grid_renderer.render(expected['player']).convert('RGB'))
            if not np.array_equal(actual, expected_image):
                raise ValueError(f'DA3 observed-grid proxy pixels differ at step {index}')
        if digest(proxy) != event.get('proxy_sha256'):
            raise ValueError(f'proxy PNG hash differs at step {index}')

    spans = ledger.get('spans', [])
    if not spans:
        raise ValueError('no model condition spans recorded')
    chunks = ledger.get('model_chunks', [])
    if not chunks or len(chunks) != len(spans):
        raise ValueError('model chunk outputs are missing from completed stage ledger')
    chunk_events = read_jsonl(root / 'model/chunks.jsonl')
    if chunk_events != chunks:
        raise ValueError('model chunk JSONL differs from completed stage ledger')
    next_latent = next_decoded = 0
    for chunk_index, (span, event) in enumerate(zip(spans, chunks)):
        start, amount = span.get('latent_start'), span.get('latent_count')
        if type(start) is not int or type(amount) is not int or start != next_latent or amount < 1 or amount > 3:
            raise ValueError('sample spans are missing or out of chunk order')
        if any(not nonnegative_time(span.get(key))
               for key in ('resize_wall_s', 'model_condition_ready_wall_s')):
            raise ValueError('model condition span has invalid timing measurements')
        samples = [4 * i for i in range(start, start + amount)]
        if (span.get('source_frame_indices') != samples or
                span.get('physics_frames_through') != samples[-1] or
                span.get('proxy_sha256') != [events[i]['proxy_sha256'] for i in samples]):
            raise ValueError('span samples do not match step events')
        if span.get('condition_preview'):
            preview_rel = Path(span['condition_preview'])
            if preview_rel.is_absolute() or '..' in preview_rel.parts:
                raise ValueError('unsafe condition preview path')
            preview = root / preview_rel
            require_video(preview, amount, 6, (1280, 704))
            if digest(preview) != span.get('condition_preview_sha256'):
                raise ValueError('model condition video hash differs from span')
        else:
            raise ValueError('model condition video is missing from span')
        end = 4 * (start + amount - 1) + 1
        if (event.get('chunk_index') != chunk_index or event.get('latent_start') != start
                or event.get('latent_count') != amount
                or event.get('decoded_frame_start') != next_decoded
                or event.get('decoded_frame_end_exclusive') != end):
            raise ValueError('model output chunk order differs from condition spans')
        chunk_rel = Path('model') / event.get('video', '')
        if chunk_rel.is_absolute() or '..' in chunk_rel.parts:
            raise ValueError('unsafe model chunk path')
        chunk_video = root / chunk_rel
        require_video(chunk_video, end - next_decoded, 24, (1280, 704))
        if digest(chunk_video) != event.get('sha256'):
            raise ValueError('model chunk output hash differs from stage ledger')
        next_decoded = end
        next_latent += amount
    if next_latent != latent_count or next_decoded != count:
        raise ValueError('model condition spans do not cover the action horizon')

    model_path = root / ledger.get('model_output', '')
    require_video(model_path, count, 24, (1280, 704))
    if digest(model_path) != ledger.get('model_output_sha256'):
        raise ValueError('model video hash differs from action timeline')
    if ledger.get('proxy_review_video') != 'proxy_review.mp4':
        raise ValueError('proxy review video is missing from completed stage ledger')
    proxy_video = root / ledger['proxy_review_video']
    require_video(proxy_video, count, 24)
    if digest(proxy_video) != ledger.get('proxy_review_video_sha256'):
        raise ValueError('proxy review video hash differs from action timeline')
    if not (root / 'result.json').is_file():
        raise FileNotFoundError(root / 'result.json')
    result = json.loads((root / 'result.json').read_text())
    if result.get('action_timeline') != 'action_timeline.json' or result.get('proxy_review_video_sha256') != digest(proxy_video):
        raise ValueError('result manifest does not describe the completed proxy stage')
    if ledger.get('first_frame_sha256') is not None and (
            result.get('first_frame_path') != ledger.get('first_frame_path')
            or result.get('first_frame_sha256') != ledger.get('first_frame_sha256')):
        raise ValueError('result manifest does not describe the model first-frame input')
    result_chunks = result.get('model_chunks', result.get('chunks'))
    if result_chunks is not None and result_chunks != chunks:
        raise ValueError('result manifest model chunks differ from action timeline')
    result_timeline = result.get('model_timeline') or result.get('timeline')
    if result_timeline:
        timeline_path = root / result_timeline
        if not timeline_path.is_file():
            raise FileNotFoundError(timeline_path)
        timeline = json.loads(timeline_path.read_text())
        if timeline.get('frames') != count or timeline.get('fps') != 24 or timeline.get('spans') != spans:
            raise ValueError('model timeline differs from completed action timeline')
    return {'frames': count, 'fps': 24, 'latent_frames': latent_count,
            'chunks': len(spans), 'model_output_sha256': digest(model_path)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('scene', type=Path)
    parser.add_argument('actions', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.output, args.scene, args.actions), sort_keys=True))
