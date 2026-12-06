"""Prepare an EdenLive 5B proxy-video + text trial without an image condition.

This writes runtime inputs only. Run the generated config with the pinned
vendor inference CLI after reviewing the prepared manifest and config.
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def video_profile(path):
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames',
        '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    stream = json.loads(probe.stdout)['streams'][0]
    fps_num, fps_den = map(int, stream['r_frame_rate'].split('/'))
    return int(stream['width']), int(stream['height']), fps_num / fps_den, int(stream['nb_frames'])


def prepare(proxy, base_config, prompt, output, runtime_root=None):
    import yaml

    proxy, base_config, output = (Path(item).resolve() for item in (proxy, base_config, output))
    if not proxy.is_file() or not base_config.is_file():
        raise FileNotFoundError('proxy video and pinned EdenLive YAML must exist')
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    width, height, fps, frames = video_profile(proxy)
    if fps != 24 or frames < 9 or (frames - 1) % 4:
        raise ValueError('proxy must be 24 FPS with 4n+1 frames (at least 9)')
    if abs(width / height - 1280 / 704) > (1280 / 704) * .2:
        raise ValueError('proxy aspect ratio must be within 20% of 1280/704')
    config = yaml.safe_load(base_config.read_text())
    if (config['model'].get('adapter') != 'wan22_diffusers' or
            config['inference'].get('strategy') != 'chunk_causal' or
            int(config['inference'].get('chunk_size', 0)) != 3):
        raise ValueError('requires the pinned Wan2.2 5B chunk-causal configuration')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('a nonempty text prompt is required')
    output.mkdir(parents=True, exist_ok=True)
    runtime_root = Path(runtime_root) if runtime_root is not None else output
    target = output / 'recording.mp4'
    shutil.copyfile(proxy, target)
    with (output / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id', 'proxy_video', 'text'))
        writer.writerow(('webots_text_only', target.name, prompt))

    config['data']['dataset'] = {'name': 'manifest', 'params': {
        'path': str(runtime_root / 'manifest.csv'), 'root': str(runtime_root),
        'columns': {
            'proxy_video': {'condition': 'video_context', 'loader': 'video',
                'required': True, 'params': {'num_frames': (frames - 1) // 4 + 1,
                    'sampling': 'fps', 'fps': 6, 'clip_position': 'start',
                    'width': 1280, 'height': 704, 'value_range': '-1,1'}},
            'text': {'condition': 'text', 'loader': 'text', 'required': True},
        },
    }}
    inference = config['inference']
    inference['num_frames'] = frames
    inference['pack_first_frame'] = False
    inference['use_image_condition'] = False
    inference['output_dir'] = str(runtime_root / 'model')
    inference['max_batches'] = 1
    # The vendor cache rejects fixed_window RoPE without a packed first frame.
    config['runtime']['kv_cache']['context']['rope_mode'] = 'absolute'
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (output / 'lineage.json').write_text(json.dumps({
        'schema': 1, 'source_proxy': str(proxy), 'source_proxy_sha256': sha256(proxy),
        'prepared_proxy_sha256': sha256(target), 'base_config': str(base_config),
        'base_config_sha256': sha256(base_config), 'frames': frames,
        'latent_condition_frames': (frames - 1) // 4 + 1, 'fps': fps,
        'image_condition': None, 'prompt': prompt, 'runtime_root': str(runtime_root),
    }, indent=2) + '\n')
    return output / 'config.yaml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proxy', type=Path, help='24 FPS widescreen RGB proxy MP4')
    parser.add_argument('base_config', type=Path, help='pinned EdenLive 5B few-step YAML')
    parser.add_argument('output', type=Path, help='empty runtime output directory')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--runtime-root', type=Path,
                        help='destination path when the prepared directory is copied to a remote host')
    args = parser.parse_args()
    print(prepare(args.proxy, args.base_config, args.prompt, args.output, args.runtime_root))


if __name__ == '__main__':
    main()
