"""Run and read-only check a #32 scene plus #33 semantic replay from one package."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENTS = HERE.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


indoor = load_module('indoor_static_run', HERE / 'run.py')
controller = load_module('first_person_controller', EXPERIMENTS / 'first_person' / 'controller.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(observations, actions, output):
    observations, actions, output = map(lambda value: Path(value).resolve(),
                                         (observations, actions, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    scene_output = output / 'scene-chain'
    indoor.run(observations, scene_output)
    if not indoor.check(scene_output)['passed']:
        raise ValueError('generated #32 scene chain failed read-only check')
    scene_path = scene_output / 'scene' / 'scene.json'
    replay_output = output / 'controller-chain'
    controller.run(scene_path, actions, replay_output)
    manifest = {
        'schema': 'pwm.single-input-chain.v1',
        'observations_path': str(observations),
        'observation_files_sha256': indoor.image_inputs(observations)[2],
        'actions_path': str(actions),
        'actions_sha256': digest(actions),
        'scene_chain_sha256': digest(scene_output / 'chain.json'),
        'controller_manifest_sha256': digest(replay_output / 'manifest.json'),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    report = check(output)
    if not report['passed']:
        raise ValueError('combined #32/#33 chain failed read-only check')
    return report


def check(output):
    output = Path(output).resolve()
    scene_output = output / 'scene-chain'
    replay_output = output / 'controller-chain'
    checks = {'scene_chain': False, 'controller_chain': False,
              'scene_hash_link': False, 'script_hash_link': False,
              'chain_hash_link': False, 'observation_hashes': False}
    scene_report, replay_report = {}, {}
    evidence = {'floor_supported_move': False, 'wall_collision': 'not_verified'}
    try:
        scene_report = indoor.check(scene_output)
        replay_report = controller.check(replay_output)
        scene_chain_path = scene_output / 'chain.json'
        replay_manifest_path = replay_output / 'manifest.json'
        outer_manifest = json.loads((output / 'manifest.json').read_text())
        if not isinstance(outer_manifest, dict) or outer_manifest.get('schema') != 'pwm.single-input-chain.v1':
            raise ValueError('invalid single-input manifest')
        scene_path = scene_output / 'scene' / 'scene.json'
        replay_artifact = json.loads((replay_output / 'replay.json').read_text())
        scene = json.loads(scene_path.read_text())
        scene_link = (isinstance(replay_artifact, dict) and scene_path.is_file()
                      and replay_artifact.get('scene_sha256') == digest(scene_path))
        action_path = replay_artifact.get('actions_path') if isinstance(replay_artifact, dict) else None
        action_hash = replay_artifact.get('actions_sha256') if isinstance(replay_artifact, dict) else None
        actions_hash = (isinstance(action_path, str) and isinstance(action_hash, str)
                        and Path(action_path).is_file() and digest(Path(action_path)) == action_hash
                        and action_path == outer_manifest.get('actions_path')
                        and action_hash == outer_manifest.get('actions_sha256'))
        one_script = isinstance(action_path, str) and isinstance(action_hash, str)
        scene_chain_hash = digest(scene_chain_path) if scene_chain_path.is_file() else None
        observation_path = outer_manifest.get('observations_path')
        observed_hashes = (indoor.image_inputs(Path(observation_path))[2]
                           if isinstance(observation_path, str) else {})
        chain_inputs = json.loads(scene_chain_path.read_text()).get('inputs', {})
        observation_ok = (observed_hashes == outer_manifest.get('observation_files_sha256')
                          and isinstance(chain_inputs, dict)
                          and Path(observation_path).resolve() == Path(chain_inputs.get('observation_directory', '')).resolve())
        manifest = json.loads(replay_manifest_path.read_text())
        replay_hashes = manifest.get('outputs_sha256', {}) if isinstance(manifest, dict) else {}
        controller_manifest_ok = (replay_manifest_path.is_file() and isinstance(replay_hashes, dict)
                                  and replay_hashes.get('replay.json') == digest(replay_output / 'replay.json'))
        checks.update(scene_chain=scene_report.get('passed') is True,
                      controller_chain=replay_report.get('passed') is True,
                      scene_hash_link=bool(scene_link), script_hash_link=bool(actions_hash and one_script),
                      chain_hash_link=bool(scene_chain_hash and controller_manifest_ok
                                           and outer_manifest.get('scene_chain_sha256') == scene_chain_hash
                                           and outer_manifest.get('controller_manifest_sha256') == digest(replay_manifest_path)),
                      observation_hashes=observation_ok)
        single_view = (isinstance(scene, dict) and
                       scene.get('trusted_extent', {}).get('source') == 'single_rgb_floor_seam')
        evidence = {'floor_supported_move': bool(scene_report.get('evidence', {}).get('floor_supported_move')),
                    'wall_collision': ('not_certified_single_view' if single_view else
                                       scene_report.get('evidence', {}).get('wall_collision', 'not_verified'))}
        actions_digest = action_hash
    except Exception as exc:
        evidence['checker_error'] = f'{type(exc).__name__}: {exc}'
        actions_digest = None
    passed = all(checks.values())
    return {'passed': passed, 'checks': checks,
            'outcome': 'finite_success' if passed else 'unverified', 'evidence': evidence,
            'scene_chain': scene_report, 'controller_chain': replay_report,
            'semantic_actions_sha256': actions_digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    runner = commands.add_parser('run')
    runner.add_argument('observations', type=Path)
    runner.add_argument('actions', type=Path, help='external #33 semantic-action JSON')
    runner.add_argument('output', type=Path)
    checker = commands.add_parser('check')
    checker.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        result = run(args.observations, args.actions, args.output)
    else:
        result = check(args.output)
    print(json.dumps(result, sort_keys=True))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
