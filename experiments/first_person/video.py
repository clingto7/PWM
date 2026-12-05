"""Video-to-scene adapter for issue #35.

Source video chronology is evidence about observation order only. Semantic
player actions are supplied independently using the #33 controller schema.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
INDOOR = REPO / 'experiments' / 'indoor_static' / 'run.py'
CONTROLLER = HERE / 'controller.py'
SCHEMA = 'pwm.first-person-video.v1'
CHECK_SCHEMA = 'pwm.first-person-video-check.v1'
FAILURE_SCHEMA = 'pwm.first-person-video-failure.v1'
MAX_RECONSTRUCTION_FRAMES = 12
TIME_TOLERANCE_S = 1e-6


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_source(observations):
    observations = Path(observations).resolve()
    manifest_path = observations / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'pwm.rgb-observation.v1':
        raise ValueError('unsupported RGB observation schema')
    video = manifest.get('video')
    if not isinstance(video, dict) or video.get('codec') != 'ffv1' or video.get('fps') != 35:
        raise ValueError('expected #31 FFV1 35 fps video package')
    video_path = observations / video.get('file', '')
    if video_path.parent != observations or not video_path.is_file():
        raise ValueError('missing or invalid source video')
    frames = manifest.get('frames')
    camera = manifest.get('camera')
    if not isinstance(frames, list) or len(frames) < 2 or not isinstance(camera, dict):
        raise ValueError('video input needs at least two manifest frames and camera metadata')
    width, height = camera.get('width'), camera.get('height')
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValueError('invalid camera dimensions')
    # Enforce full chronology and tie each record to a unique in-order source tic.
    tics = [frame.get('tic') for frame in frames]
    if any(not isinstance(tic, int) for tic in tics):
        raise ValueError('source frame chronology requires integer tics')
    if any(b <= a for a, b in zip(tics, tics[1:])):
        raise ValueError('source frame chronology must be strictly increasing')
    if any(b - a != 1 for a, b in zip(tics, tics[1:])):
        raise ValueError('video reconstruction requires every consecutive source frame')
    times = [frame.get('time_seconds') for frame in frames]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in times):
        raise ValueError('source time_seconds values must be finite numbers')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('source time_seconds chronology must be strictly increasing')
    fps = float(video['fps'])
    if any(abs(timestamp - tic / fps) > TIME_TOLERANCE_S
           for tic, timestamp in zip(tics, times)):
        raise ValueError('source time_seconds must agree with tic / video fps')
    probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,nb_read_frames', '-of', 'json', str(video_path)],
        check=True, capture_output=True, text=True)
    stream = json.loads(probe.stdout)['streams'][0]
    if (stream.get('codec_name') != 'ffv1' or int(stream.get('width', 0)) != width
            or int(stream.get('height', 0)) != height or int(stream.get('nb_read_frames', 0)) != len(frames)):
        raise ValueError('source FFV1 stream does not match manifest dimensions/frame chronology')
    decoded = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video_path), '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-'], check=True, capture_output=True).stdout
    stride = width * height * 3
    if len(decoded) != stride * len(frames):
        raise ValueError('decoded video RGB byte count does not match manifest')
    images, source_frames = [], []
    for index, record in enumerate(frames):
        raw = decoded[index * stride:(index + 1) * stride]
        ppm_name = record.get('file')
        if not isinstance(ppm_name, str) or Path(ppm_name).name != ppm_name or not ppm_name.endswith('.ppm'):
            raise ValueError('invalid source frame file')
        ppm = observations / ppm_name
        if not ppm.is_file() or sha(ppm) != record.get('sha256'):
            raise ValueError(f'packaged source frame hash mismatch: {ppm_name}')
        # FFmpeg lossless RGB24/FFV1 decode should reproduce the PPM raster.
        with Image.open(ppm) as image:
            if image.size != (width, height) or image.convert('RGB').tobytes() != raw:
                raise ValueError(f'decoded video differs from packaged source frame {ppm_name}')
        images.append(raw)
        source_frames.append({'index': index, 'file': ppm_name, 'tic': record['tic'],
                              'time_seconds': record.get('time_seconds'), 'rgb_sha256': hashlib.sha256(raw).hexdigest()})
    return observations, manifest, video_path, images, source_frames


def write_observation(manifest, images, source_frames, folder):
    folder.mkdir(parents=True)
    frames = []
    width, height = manifest['camera']['width'], manifest['camera']['height']
    for index, (raw, source) in enumerate(zip(images, source_frames)):
        name = f'{index:05d}.ppm'
        data = f'P6\n{width} {height}\n255\n'.encode() + raw
        (folder / name).write_bytes(data)
        frames.append({'file': name, 'sha256': hashlib.sha256(data).hexdigest(),
                      'tic': source['tic'], 'time_seconds': source['time_seconds']})
    adapted = {key: value for key, value in manifest.items() if key != 'video'}
    adapted['frames'] = frames
    adapted['route'] = 'decoded-video'
    adapted['actions'] = []
    (folder / 'manifest.json').write_text(json.dumps(adapted, sort_keys=True, indent=2) + '\n')
    return adapted


def expected_observation_bytes(manifest, images, source_frames):
    """Return deterministic adapted manifest and frame payloads without I/O."""
    frames = []
    files = {}
    width, height = manifest['camera']['width'], manifest['camera']['height']
    for index, (raw, source) in enumerate(zip(images, source_frames)):
        name = f'{index:05d}.ppm'
        data = f'P6\n{width} {height}\n255\n'.encode() + raw
        files[name] = data
        frames.append({'file': name, 'sha256': hashlib.sha256(data).hexdigest(),
                       'tic': source['tic'], 'time_seconds': source['time_seconds']})
    adapted = {key: value for key, value in manifest.items() if key != 'video'}
    adapted['frames'] = frames
    adapted['route'] = 'decoded-video'
    adapted['actions'] = []
    files['manifest.json'] = (json.dumps(adapted, sort_keys=True, indent=2) + '\n').encode()
    return files


def adapted_input_matches(folder, expected_files):
    folder = Path(folder)
    actual = {path.name for path in folder.iterdir() if path.is_file()}
    return (actual == set(expected_files) and
            all((folder / name).read_bytes() == payload for name, payload in expected_files.items()))


def output_inventory_matches(output, actual_files, actual_directories, hashes, replay_steps, selected_count):
    expected_files = {'manifest.json', 'source.json', 'actions.json',
        'decoded_observations/manifest.json', 'reconstruction/chain.json',
        'reconstruction/scene/scene.json', 'reconstruction/scene/visual.obj',
        'semantic_replay/replay.json', 'semantic_replay/manifest.json'}
    expected_files.update(f'decoded_observations/{index:05d}.ppm'
                          for index in range(selected_count))
    expected_files.update(f'semantic_replay/proxy/{index:05d}.png' for index in range(replay_steps))
    expected_directories = {'decoded_observations', 'reconstruction', 'reconstruction/scene',
                            'semantic_replay', 'semantic_replay/proxy'}
    hash_names = expected_files - {'manifest.json'}
    no_symlinks = not any(path.is_symlink() for path in Path(output).rglob('*'))
    return (actual_files == expected_files and actual_directories == expected_directories
            and set(hashes) == hash_names and no_symlinks
            and all((Path(output) / name).is_file() and sha(Path(output) / name) == digest
                    for name, digest in hashes.items()))


def write_failure(output, stage, error, source_path, actions_path):
    """Persist authenticated provenance as each stage begins and fails."""
    excluded = {'failure.json', 'manifest.json', 'actions.json'}
    files = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob('*'))
             if path.is_file() and path.name not in excluded}
    ledger = {'schema': FAILURE_SCHEMA, 'status': 'failed', 'stage': stage,
              'error': {'type': type(error).__name__, 'message': str(error)},
              'source': {'observation_directory': str(source_path),
                         'manifest_sha256': sha(source_path / 'manifest.json'),
                         'video_sha256': sha(source_path / 'rgb.mkv') if (source_path / 'rgb.mkv').is_file() else None},
              'actions': {'file': str(actions_path), 'sha256': sha(actions_path)},
              'partial_actions_sha256': (sha(output / 'actions.json')
                                         if (output / 'actions.json').is_file() else None),
              'partial_outputs_sha256': files}
    (output / 'failure.json').write_text(json.dumps(ledger, sort_keys=True, indent=2) + '\n')
    manifest_files = dict(files)
    manifest_files.pop('actions.json', None)
    manifest_files['failure.json'] = sha(output / 'failure.json')
    (output / 'manifest.json').write_text(json.dumps({'schema': SCHEMA, 'status': 'failed',
        'outputs_sha256': manifest_files}, sort_keys=True, indent=2) + '\n')


def select_frames(images, source_frames, limit=MAX_RECONSTRUCTION_FRAMES):
    """Select nearby overlap pairs distributed over the complete chronology."""
    count = len(images)
    if count <= limit:
        indices = list(range(count))
    else:
        # Six evenly spaced anchors and their immediate successor preserve
        # local visual overlap while covering the whole survey route.
        anchors = [round(i * (count - 2) / 5) for i in range(6)]
        indices = sorted({index for anchor in anchors for index in (anchor, anchor + 1)})
        # Rounding can collide only for small counts; fill deterministically.
        if len(indices) < limit:
            for index in range(count):
                if index not in indices:
                    indices.append(index)
                    if len(indices) == limit:
                        break
            indices.sort()
        indices = indices[:limit]
    return indices, [images[index] for index in indices], [source_frames[index] for index in indices]


def run(observations, actions_path, output):
    observations = Path(observations).resolve()
    actions_path, output = Path(actions_path).resolve(), Path(output).resolve()
    observations, manifest, video_path, all_images, all_source_frames = read_source(observations)
    selected_indices, images, source_frames = select_frames(all_images, all_source_frames)
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    action_doc = json.loads(actions_path.read_text())
    if not isinstance(action_doc.get('actions'), list) or not action_doc['actions']:
        raise ValueError('semantic action script must contain a nonempty #33 actions list')
    output.mkdir(parents=True, exist_ok=True)
    stage = 'adapted_input'
    write_failure(output, stage, RuntimeError('run in progress'), observations, actions_path)
    adapted = output / 'decoded_observations'
    try:
        write_observation(manifest, images, source_frames, adapted)
        stage = 'scene_inference'
        write_failure(output, stage, RuntimeError('run in progress'), observations, actions_path)
        indoor = load_module('pwm35_indoor_static', INDOOR)
        adapted_manifest, decoded_images, input_hashes = indoor.image_inputs(adapted)
        scene = indoor.infer_scene(adapted_manifest, decoded_images, input_hashes)
    except Exception as error:
        write_failure(output, stage, error, observations, actions_path)
        raise
    reconstruction = output / 'reconstruction'
    (reconstruction / 'scene').mkdir(parents=True)
    indoor.save_json(reconstruction / 'scene' / 'scene.json', scene)
    (reconstruction / 'scene' / 'visual.obj').write_text(indoor.write_obj(scene))
    chain = {'schema': 'pwm.indoor-static-video-chain.v1', 'status': 'complete',
        'implementation': indoor.VERSION, 'inputs': {'observation_directory': str(adapted.resolve()),
            'files_sha256': input_hashes, 'scene_version': adapted_manifest.get('scene_version'),
            'camera': adapted_manifest['camera']},
        'scene_sha256': sha(reconstruction / 'scene' / 'scene.json'),
        'visual_mesh_sha256': sha(reconstruction / 'scene' / 'visual.obj'),
        'replay_contract': 'pwm.first-person-replay.v1'}
    indoor.save_json(reconstruction / 'chain.json', chain)
    # The controller receives exactly the reconstructed #32 scene contract.
    action_file = output / 'actions.json'
    action_file.write_text(json.dumps(action_doc, sort_keys=True, indent=2) + '\n')
    stage = 'controller_replay'
    try:
        write_failure(output, stage, RuntimeError('run in progress'), observations, actions_path)
        controller = load_module('pwm35_controller', CONTROLLER)
        controller.run(output / 'reconstruction' / 'scene' / 'scene.json', action_file, output / 'semantic_replay')
    except Exception as error:
        write_failure(output, stage, error, observations, actions_path)
        raise
    artifact = {'schema': SCHEMA, 'source': {'observation_directory': str(observations),
        'manifest_sha256': sha(observations / 'manifest.json'), 'video_file': video_path.name,
        'video_sha256': sha(video_path), 'codec': 'ffv1', 'fps': 35,
        'scene_version': manifest.get('scene_version'), 'route': manifest.get('route'),
        'camera': manifest['camera'],
        'frames': all_source_frames, 'frame_selection': {
            'rule': 'six evenly spaced temporal anchors plus immediate successor; cap 12',
            'selected_source_indices': selected_indices,
            'selected_frames': source_frames}},
        'reconstruction': {'implementation': chain['implementation'],
            'frame_count': len(images), 'semantic_interface': 'pwm.indoor-static-scene.v1'},
        'actions': {'file': 'actions.json', 'sha256': sha(action_file),
                    'source_contract': 'pwm.first-person-replay.v1'},
        'semantic_actions_sha256': sha(action_file),
        'outputs': {'scene': 'reconstruction/scene/scene.json',
                    'reconstruction_chain': 'reconstruction/chain.json',
                    'semantic_replay': 'semantic_replay/replay.json'},
        'chronology': 'video frame chronology is source evidence only; replay actions are independent'}
    (output / 'source.json').write_text(json.dumps(artifact, sort_keys=True, indent=2) + '\n')
    files = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob('*'))
             if path.is_file() and path != output / 'manifest.json'}
    (output / 'manifest.json').write_text(json.dumps({'schema': SCHEMA, 'outputs_sha256': files},
                                                     sort_keys=True, indent=2) + '\n')
    (output / 'failure.json').unlink(missing_ok=True)
    return artifact


def check(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest.get('status') == 'failed' or (output / 'failure.json').exists():
        failure_path = output / 'failure.json'
        try:
            failure = json.loads(failure_path.read_text())
            hashes = manifest.get('outputs_sha256', {})
            actual = {str(path.relative_to(output)): sha(path) for path in output.rglob('*')
                      if path.is_file() and path.name not in {'failure.json', 'manifest.json', 'actions.json'}}
            source = failure.get('source', {})
            actions = failure.get('actions', {})
            source_dir = Path(source.get('observation_directory', '/missing'))
            source_ok = (sha(source_dir / 'manifest.json') == source.get('manifest_sha256')
                         and (source.get('video_sha256') is None or
                              sha(source_dir / 'rgb.mkv') == source.get('video_sha256')))
            actions_ok = (sha(Path(actions.get('file', '/missing'))) == actions.get('sha256')
                          and (failure.get('partial_actions_sha256') is None or
                               sha(output / 'actions.json') == failure.get('partial_actions_sha256')))
            checks = {'failure_schema': failure.get('schema') == FAILURE_SCHEMA,
                      'failure_status': failure.get('status') == 'failed',
                      'failure_manifest_hash': hashes.get('failure.json') == sha(failure_path),
                      'partial_output_hashes': failure.get('partial_outputs_sha256') == actual
                          and all(hashes.get(name) == digest for name, digest in actual.items())
                          and (failure.get('partial_actions_sha256') is None or
                               failure.get('partial_actions_sha256') == sha(output / 'actions.json')),
                      'source_hashes': source_ok, 'action_hash': actions_ok}
            return {'schema': CHECK_SCHEMA, 'passed': False, 'status': 'failed',
                    'stage': failure.get('stage'), 'error': failure.get('error'), 'checks': checks}
        except (OSError, ValueError, TypeError):
            return {'schema': CHECK_SCHEMA, 'passed': False, 'status': 'failed',
                    'checks': {'failure_ledger': False}}
    artifact = json.loads((output / 'source.json').read_text())
    files = {str(path.relative_to(output)) for path in output.rglob('*') if path.is_file()}
    directories = {str(path.relative_to(output)) for path in output.rglob('*') if path.is_dir()}
    hashes = manifest.get('outputs_sha256', {})
    if not isinstance(hashes, dict):
        hashes = {}
    try:
        replay_steps = len(json.loads((output / 'semantic_replay' / 'replay.json').read_text()).get('steps', []))
    except (OSError, ValueError, TypeError):
        replay_steps = -1
    checks = {'schema': manifest.get('schema') == SCHEMA == artifact.get('schema'),
              'output_hashes': output_inventory_matches(output, files, directories, hashes, replay_steps,
                  len(artifact.get('source', {}).get('frame_selection', {}).get('selected_frames', []))),
              'source_chronology': False, 'decoded_rgb_lineage': False,
              'adapted_input_lineage': False, 'scene_reconstruction': False, 'semantic_replay': False}
    source = artifact.get('source', {})
    observations = Path(source.get('observation_directory', '/missing'))
    adapted = output / 'decoded_observations'
    try:
        _, _, video_path, all_images, all_source_frames = read_source(observations)
        selected_indices, images, source_frames = select_frames(all_images, all_source_frames)
        expected_inputs = expected_observation_bytes(json.loads((observations / 'manifest.json').read_text()),
                                                     images, source_frames)
        checks['source_chronology'] = (sha(observations / 'manifest.json') == source.get('manifest_sha256')
            and video_path.name == source.get('video_file') and sha(video_path) == source.get('video_sha256')
            and json.loads((observations / 'manifest.json').read_text()).get('camera') == source.get('camera')
            and all_source_frames == source.get('frames')
            and source.get('frame_selection', {}).get('selected_source_indices') == selected_indices
            and source.get('frame_selection', {}).get('selected_frames') == source_frames
            and artifact.get('reconstruction', {}).get('frame_count') == len(images))
        checks['adapted_input_lineage'] = (checks['source_chronology'] and
            adapted_input_matches(adapted, expected_inputs))
        # Reconstruction run/check reruns deterministic inference from the saved adapted frame set.
        indoor = load_module('pwm35_indoor_check', INDOOR)
        chain = json.loads((output / 'reconstruction' / 'chain.json').read_text())
        source_manifest, decoded_images, input_hashes = indoor.image_inputs(adapted)
        expected_scene = indoor.infer_scene(source_manifest, decoded_images, input_hashes)
        saved_scene_path = output / 'reconstruction' / 'scene' / 'scene.json'
        saved_scene = json.loads(saved_scene_path.read_text())
        checks['scene_reconstruction'] = (chain.get('schema') == 'pwm.indoor-static-video-chain.v1'
            and chain.get('status') == 'complete' and saved_scene == expected_scene
            and chain.get('scene_sha256') == sha(saved_scene_path)
            and chain.get('visual_mesh_sha256') == sha(output / 'reconstruction' / 'scene' / 'visual.obj')
            and (output / 'reconstruction' / 'scene' / 'visual.obj').read_text() == indoor.write_obj(expected_scene))
        checks['decoded_rgb_lineage'] = (checks['adapted_input_lineage'] and
            chain.get('inputs', {}).get('files_sha256') == input_hashes and
            Path(chain.get('inputs', {}).get('observation_directory', '/missing')).resolve()
                == adapted.resolve())
        replay = load_module('pwm35_controller_check', CONTROLLER)
        replay_report = replay.check(output / 'semantic_replay')
        replay_data = json.loads((output / 'semantic_replay' / 'replay.json').read_text())
        checks['semantic_replay'] = (replay_report['passed'] and
            replay_data.get('actions_sha256') == artifact.get('semantic_actions_sha256') and
            replay_data.get('actions_path') == str((output / 'actions.json').resolve()) and
            replay_data.get('scene_sha256') == sha(output / 'reconstruction' / 'scene' / 'scene.json') and
            replay_data.get('scene_path') == str((output / 'reconstruction' / 'scene' / 'scene.json').resolve()))
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError):
        pass
    return {'schema': CHECK_SCHEMA, 'passed': all(checks.values()), 'checks': checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_cmd = sub.add_parser('run'); run_cmd.add_argument('observations', type=Path); run_cmd.add_argument('actions', type=Path); run_cmd.add_argument('output', type=Path)
    check_cmd = sub.add_parser('check'); check_cmd.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        result = run(args.observations, args.actions, args.output)
        print(json.dumps({'status': 'complete', 'frames': result['reconstruction']['frame_count']}))
    else:
        result = check(args.output); print(json.dumps(result, sort_keys=True)); raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
