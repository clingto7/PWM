"""Verify a completed online EdenLive rollout's time and artifact contract."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def video_stream(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames', '-of', 'json',
        str(path)], check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1:
        raise ValueError(f'expected one video stream: {path}')
    return streams[0]


def require_video(path, frames, fps, *, size=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    info = video_stream(path)
    if int(info['nb_frames']) != frames or info['r_frame_rate'] != f'{fps}/1':
        raise ValueError(f'wrong frame count or FPS in {path}: {info}')
    if size and (int(info['width']), int(info['height'])) != size:
        raise ValueError(f'wrong video size in {path}: {info}')
    return info


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root):
    root = Path(root).resolve()
    result = json.loads((root/'result.json').read_text())
    timeline = json.loads((root/result['timeline']).read_text())
    session = json.loads((root/'live/session.json').read_text())
    count = int(timeline['frames'])
    latent = (count - 1) // 4 + 1
    if count < 9 or (count - 1) % 4 or int(result['effective_num_frames']) != count:
        raise ValueError('invalid decoded frame count')
    if (timeline['fps'] != 24 or timeline['physics_hz'] != 240
            or timeline['physics_steps_per_frame'] != 10
            or timeline['condition_stride_frames'] != 4
            or timeline['latent_frames'] != latent):
        raise ValueError('physics/model timeline contract differs from recorded values')
    if (session.get('renderer') != 'gpu_raster' or session.get('steps_per_control') != 10
            or not session.get('inputs_unchanged')):
        raise ValueError('live session did not use the expected GPU source')
    steps = [json.loads(line) for line in (root/'live/steps.jsonl').read_text().splitlines()]
    if len(steps) != count or [row['index'] for row in steps] != list(range(count)):
        raise ValueError('physics frames are missing or out of order')
    proxy_size = timeline.get('proxy_size_wh', [504, 280])
    if (not isinstance(proxy_size, list) or len(proxy_size) != 2
            or any(not isinstance(value, int) or value <= 0 for value in proxy_size)):
        raise ValueError('invalid proxy viewport in timeline')
    require_video(root/result['proxy_review_video'], count, 24, size=tuple(proxy_size))
    final = root/result['model_output']
    require_video(final, count, 24, size=(1280, 704))
    if digest(final) != result['model_output_sha256']:
        raise ValueError('final model video hash differs from result')
    spans = timeline['spans']
    events = [json.loads(line) for line in (root/'model/chunks.jsonl').read_text().splitlines()]
    if events != result['chunks'] or len(events) != len(spans):
        raise ValueError('model chunk ledger differs from result or timeline')
    next_latent = next_decoded = 0
    for span, event in zip(spans, events):
        start, amount = span['latent_start'], span['latent_count']
        if start != next_latent or amount < 1 or amount > 3:
            raise ValueError('latent chunks are missing or out of order')
        expected = [4 * i for i in range(start, start + amount)]
        if (span['source_frame_indices'] != expected
                or span['physics_frames_through'] != expected[-1]
                or not span['condition_device'].startswith('cuda')):
            raise ValueError('condition frames do not match CUDA physics timeline')
        preview = root/span['condition_preview']
        require_video(preview, amount, 6, size=(1280, 704))
        if digest(preview) != span['condition_preview_sha256']:
            raise ValueError('condition preview hash differs from timeline')
        end = 4 * (start + amount - 1) + 1
        if (event['latent_start'] != start or event['latent_count'] != amount
                or event['decoded_frame_start'] != next_decoded
                or event['decoded_frame_end_exclusive'] != end):
            raise ValueError('model output chunk does not follow latent timeline')
        chunk = root/'model'/event['video']
        require_video(chunk, end - next_decoded, 24, size=(1280, 704))
        if digest(chunk) != event['sha256']:
            raise ValueError('model output chunk hash differs from ledger')
        next_latent, next_decoded = start + amount, end
    if next_latent != latent or next_decoded != count:
        raise ValueError('rollout ended before the requested horizon')
    return {'frames': count, 'fps': 24, 'latent_frames': latent,
            'chunks': len(events), 'model_output_sha256': result['model_output_sha256']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.output), sort_keys=True))
