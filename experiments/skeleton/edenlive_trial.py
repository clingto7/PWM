"""Prepare a paired EdenLive prompt trial from one checked proxy video.

The same proxy and target first frame are copied into both conditions so the
only changed model input is the static text prompt. This prepares inputs; the
official EdenLive inference CLI performs model execution.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


SCENE_PROMPT = (
    'A red car driving along a straight rural road through grassy fields, '
    'with trees in the distance, viewed from behind in the visual style of '
    'the reference image.'
)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def prepare(proxy, first_frame, output):
    proxy, first_frame, output = proxy.resolve(), first_frame.resolve(), output.resolve()
    if not proxy.is_file() or not first_frame.is_file():
        raise FileNotFoundError('proxy video and target first frame must exist')
    if (output == proxy.parent or output == first_frame.parent
            or output in proxy.parents or output in first_frame.parents
            or proxy.parent in output.parents or first_frame.parent in output.parents):
        raise ValueError('trial output must be separate from its source inputs')
    if output.exists() and any(output.iterdir()):
        raise ValueError('trial output is not empty')
    output.mkdir(parents=True, exist_ok=True)
    target = output / ('target' + first_frame.suffix.lower())
    shutil.copyfile(first_frame, target)
    rows = []
    for label, prompt in (('empty', ''), ('scene_description', SCENE_PROMPT)):
        folder = output/label
        folder.mkdir()
        shutil.copyfile(proxy, folder/'recording.mp4')
        (folder/'prompts.json').write_text(json.dumps({
            'staticPrompt': prompt, 'dynamicPrompts': []}, indent=2) + '\n')
        rows.append({'id': label, 'proxy_video': f'{label}/recording.mp4',
                     'first_frame': target.name})
    with (output/'manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('id', 'proxy_video', 'first_frame'))
        writer.writeheader()
        writer.writerows(rows)
    (output/'trial.json').write_text(json.dumps({
        'schema': 1, 'purpose': 'EdenLive 5B empty-versus-scene-description prompt',
        'source_proxy_sha256': digest(proxy),
        'source_first_frame_sha256': digest(first_frame),
        'prepared_proxy_sha256': {row['id']: digest(output/row['proxy_video']) for row in rows},
        'prepared_first_frame_sha256': digest(target),
        'conditions': [{'id': label, 'prompt': prompt} for label, prompt in
                       (('empty', ''), ('scene_description', SCENE_PROMPT))],
        'prompt_policy': 'static visible-scene description; no dynamic motion text',
    }, indent=2, sort_keys=True) + '\n')
    return output/'manifest.csv'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proxy', type=Path)
    parser.add_argument('first_frame', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(prepare(args.proxy, args.first_frame, args.output))
