"""Read-only audit for first-person online EdenLive artifacts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    if count < 9 or (count - 1) % 4 or ledger.get('frame_count') != count or ledger.get('fps') != 24:
        raise ValueError('invalid action count or run FPS')

    events = read_jsonl(root / 'steps.jsonl')
    embedded = ledger.get('action_physics_proxy')
    if events != embedded or len(events) != count:
        raise ValueError('step event ledger is incomplete or differs from steps.jsonl')
    expected_actions = actions
    for index, (event, action) in enumerate(zip(events, expected_actions)):
        if event.get('index') != index or event.get('action') != action or event.get('dt_s') != float(action['dt_s']):
            raise ValueError(f'action step {index} is missing, reordered, or mismatched')
        if index and event.get('action_received_wall_s', -1) < events[index - 1].get('action_received_wall_s', -1):
            raise ValueError('step event timing is out of order')
        proxy_rel = Path(event.get('proxy_png', ''))
        if proxy_rel.is_absolute() or '..' in proxy_rel.parts:
            raise ValueError('unsafe proxy path in step ledger')
        proxy = root / proxy_rel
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
        if start != next_latent or not isinstance(amount, int) or amount < 1 or amount > 3:
            raise ValueError('sample spans are missing or out of chunk order')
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
