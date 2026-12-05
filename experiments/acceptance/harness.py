"""Read-only preflight for the three first-person input routes in issue #40.

It scores held-out Doom geometry independently when private diagnostics are
configured. Full acceptance still requires measured thresholds, real model
outputs, and human video review.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUTS = ('single', 'multi', 'video')
PIPELINES = {
    'single': ('experiments/indoor_static/single_input.py',
               'scene-chain/scene/scene.json', 'controller-chain/replay.json'),
    'multi': ('experiments/indoor_static/run.py',
              'scene/scene.json', None),
    'video': ('experiments/first_person/video.py',
              'reconstruction/scene/scene.json', 'semantic_replay/replay.json'),
}
SCHEMA = 'pwm.acceptance-preflight.v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve(base, value):
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else base / path


def run_checker(script, arguments, *, report_has_passed=True):
    """Invoke the existing checker, which recomputes its source evidence."""
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=600)
        report = json.loads(process.stdout)
        if not isinstance(report, dict):
            raise ValueError('checker report must be a JSON object')
        passed = process.returncode == 0 and (
            report.get('passed') is True if report_has_passed else isinstance(report.get('frames'), int))
        return {'passed': bool(passed), 'exit_code': process.returncode,
                'report': report, 'error': process.stderr[-1000:] or None}
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}


def _source_manifest(name, pipeline):
    """Resolve source RGB evidence from the verified route's own stage chain."""
    chain_rel = {'single': 'scene-chain/chain.json', 'multi': 'chain.json',
                 'video': 'reconstruction/chain.json'}[name]
    chain_path = pipeline / chain_rel
    try:
        chain = read_json(chain_path)
        observation = chain.get('inputs', {}).get('observation_directory')
        if not isinstance(observation, str) or not observation:
            return None
        directory = Path(observation)
        if not directory.is_absolute():
            directory = chain_path.parent / directory
        manifest = directory / 'manifest.json'
        return manifest if manifest.is_file() else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _source_anchor(name, pipeline, scene):
    """Resolve the scene's anchor image from the route's verified source manifest."""
    manifest_path = _source_manifest(name, pipeline)
    if not manifest_path:
        return None
    try:
        manifest = read_json(manifest_path)
        anchor = scene.get('evidence', {}).get('anchor_view')
        frames = manifest.get('frames')
        if not isinstance(anchor, str) or not isinstance(frames, list):
            return None
        matches = [frame for frame in frames
                   if isinstance(frame, dict) and frame.get('file') == anchor]
        if len(matches) != 1:
            return None
        relative = Path(anchor)
        expected_hash = matches[0].get('sha256')
        if relative.is_absolute() or '..' in relative.parts or not isinstance(expected_hash, str):
            return None
        source = (manifest_path.parent / anchor).resolve()
        if not source.is_file() or sha(source) != expected_hash:
            return None
        return source
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _object_run_binding_matches(object_path, binding):
    if not object_path or not isinstance(binding, dict):
        return False
    replay_file, manifest_file = object_path / 'replay.json', object_path / 'manifest.json'
    try:
        return (isinstance(binding.get('path'), str) and
                Path(binding['path']).resolve() == object_path.resolve() and
                replay_file.is_file() and manifest_file.is_file() and
                binding.get('replay_sha256') == sha(replay_file) and
                binding.get('manifest_sha256') == sha(manifest_file))
    except (OSError, ValueError, TypeError):
        return False


def _first_frame_matches(v2v, ledger, source_anchor):
    if not isinstance(ledger, dict) or not source_anchor:
        return False
    first_frame = resolve(v2v, ledger.get('first_frame_path'))
    try:
        return bool(first_frame and first_frame.is_file() and
                    first_frame.resolve() == source_anchor.resolve() and
                    ledger.get('first_frame_sha256') == sha(source_anchor))
    except (OSError, ValueError, TypeError):
        return False


def run_heldout(scene_path, source_manifest, capture_root):
    command = [sys.executable, str(Path(__file__).with_name('heldout.py')),
               str(scene_path), str(source_manifest), str(capture_root)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=600)
        report = json.loads(process.stdout)
        if not isinstance(report, dict):
            raise ValueError('held-out scorer report must be a JSON object')
        valid = process.returncode == 0 and report.get('valid') is True
        return {'valid': bool(valid), 'metrics': report.get('metrics', {}),
                'hashes': report.get('hashes', {}),
                'evidence_counts': report.get('evidence_counts', {}),
                'calibration': report.get('calibration', {}),
                'errors': report.get('errors', [])}
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {'valid': False, 'metrics': {}, 'hashes': {},
                'evidence_counts': {}, 'calibration': {},
                'errors': [f'{type(exc).__name__}: {exc}']}


def _action_class(path):
    if path is None or not path.is_file():
        return None
    try:
        actions = read_json(path)['actions']
        if not isinstance(actions, list) or not actions:
            return None
        for action in actions:
            if (not isinstance(action, dict) or
                    not isinstance(action.get('move', {}), dict) or
                    not isinstance(action.get('look_delta_deg', []), list) or
                    len(action.get('look_delta_deg', [])) != 2 or
                    not isinstance(action.get('jump'), bool) or
                    not isinstance(action.get('dt_s'), (int, float)) or
                    not 0 < float(action['dt_s']) <= .25):
                return None
        return 'pwm.first-person-semantic-actions.v1'
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _replay_behavior(replay, object_replay, floor_y):
    steps = replay.get('steps', []) if isinstance(replay, dict) else []
    object_steps = object_replay.get('steps', []) if isinstance(object_replay, dict) else []
    wall = False
    jumped = False
    landed = False
    for step in steps:
        player = step.get('player', {})
        contacts = player.get('contacts', [])
        wall |= any(c.get('type') in ('wall', 'wall_or_geometry_contact')
                    for c in contacts if isinstance(c, dict))
        if step.get('action', {}).get('jump') and player.get('position_m', [0, floor_y, 0])[1] > floor_y:
            jumped = True
        if jumped and any(c.get('type') == 'floor' and c.get('event') == 'landed'
                          for c in contacts if isinstance(c, dict)):
            landed = True
    pushed = False
    initial_object = object_replay.get('object', {}) if isinstance(object_replay, dict) else {}
    for before, after in zip([{'object': initial_object, 'contact': {}}] + object_steps,
                             object_steps):
        if after.get('contact', {}).get('type') != 'player_object_contact':
            continue
        first = before.get('object', {}).get('pose', {}).get('position_m')
        second = after.get('object', {}).get('pose', {}).get('position_m')
        if isinstance(first, list) and isinstance(second, list) and len(first) == len(second) == 3:
            pushed |= math.dist(first, second) > 1e-5
    return {'wall_contact': bool(wall), 'jump_and_landing': bool(jumped and landed),
            'object_contact_displacement': bool(pushed)}


def _check_input(name, entry, base, max_elapsed, capture_root=None, geometry_thresholds=None,
                 landmark_required=None):
    paths = {key: resolve(base, entry.get(key)) for key in ('pipeline', 'controller', 'object', 'v2v', 'actions')}
    script, scene_rel, replay_rel = PIPELINES[name]
    pipeline = paths['pipeline']
    scene_path = pipeline / scene_rel if pipeline else None
    replay_path = pipeline / replay_rel if pipeline and replay_rel else None
    actions = paths['actions']
    results = {}
    results['pipeline'] = (run_checker(script, ('check', pipeline))
                           if pipeline and pipeline.is_dir() else
                           {'passed': False, 'error': 'pipeline output directory missing'})
    heldout = {'valid': False, 'metrics': {}, 'hashes': {},
               'evidence_counts': {}, 'calibration': {},
               'errors': ['held-out capture not configured']}
    if results['pipeline']['passed'] and capture_root and scene_path and scene_path.is_file():
        manifest = _source_manifest(name, pipeline)
        if manifest:
            heldout = run_heldout(scene_path, manifest, capture_root)
        else:
            heldout['errors'] = ['source manifest missing from pipeline stage chain']
    if name == 'multi':
        controller = paths['controller']
        results['controller'] = (run_checker('experiments/first_person/controller.py', ('check', controller))
                                 if controller and controller.is_dir() else
                                 {'passed': False, 'error': 'multi-image controller output missing'})
        replay_path = controller / 'replay.json' if controller else None
    object_path = paths['object']
    results['object'] = (run_checker('experiments/indoor_objects/object_physics.py', ('check', object_path))
                         if object_path and object_path.is_dir() else
                         {'passed': False, 'error': 'object output directory missing'})
    v2v = paths['v2v']
    results['v2v'] = (run_checker('experiments/first_person/edenlive_online_check.py',
                                  (v2v, scene_path, actions), report_has_passed=False)
                      if v2v and v2v.is_dir() and scene_path and scene_path.is_file()
                      and actions and actions.is_file() else
                      {'passed': False, 'error': 'V2V output or source scene/actions missing'})

    try:
        scene = read_json(scene_path) if scene_path and scene_path.is_file() else {}
        replay = read_json(replay_path) if replay_path and replay_path.is_file() else {}
        obj = read_json(object_path / 'replay.json') if object_path and (object_path / 'replay.json').is_file() else {}
        ledger = read_json(v2v / 'action_timeline.json') if v2v and (v2v / 'action_timeline.json').is_file() else {}
        source = read_json(pipeline / 'source.json') if name == 'video' and pipeline and (pipeline / 'source.json').is_file() else {}
    except (OSError, ValueError, TypeError) as exc:
        scene, replay, obj, ledger, source = {}, {}, {}, {}, {}
        results['artifacts'] = {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}

    action_hash = sha(actions) if actions and actions.is_file() else None
    scene_hash = sha(scene_path) if scene_path and scene_path.is_file() else None
    linked_hashes = [replay.get('actions_sha256'), obj.get('actions_sha256'), ledger.get('actions_sha256')]
    if name == 'video':
        linked_hashes.append(source.get('semantic_actions_sha256'))
    links = bool(action_hash and scene_hash and all(value == action_hash for value in linked_hashes)
                 and replay.get('scene_sha256') == scene_hash
                 and obj.get('scene_sha256') == scene_hash
                 and ledger.get('scene_sha256') == scene_hash)
    object_binding = ledger.get('object_run') if isinstance(ledger, dict) else None
    object_binding_ok = _object_run_binding_matches(object_path, object_binding)
    source_anchor = _source_anchor(name, pipeline, scene) if pipeline else None
    first_frame_ok = _first_frame_matches(v2v, ledger, source_anchor)
    extent = scene.get('trusted_extent', {})
    trusted = bool(extent.get('source') and extent.get('area_m2', 0) > 0 and
                   extent.get('polygon_xz_m'))
    behavior = _replay_behavior(replay, obj, scene.get('static_collision', {}).get('floor_y_m', 0))
    generated = v2v / ledger.get('model_output', '') if v2v and ledger.get('model_output') else None
    model_video = ((str(generated), sha(generated))
                   if (generated and generated.is_file() and
                       ledger.get('model_output_sha256') == sha(generated) and
                       results['v2v']['passed']) else None)
    elapsed = ledger.get('total_wall_s')
    elapsed_ok = (isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and
                  isinstance(max_elapsed, (int, float)) and elapsed <= max_elapsed)
    support_thresholds = (geometry_thresholds.get('minimum_supported_route_fraction')
                          if isinstance(geometry_thresholds, dict) else None)
    route_support_threshold = (support_thresholds.get(name)
                               if isinstance(support_thresholds, dict) else None)
    doorway_column, geometry_ok, observed_landmarks = _heldout_checks(
        heldout, geometry_thresholds, landmark_required, route_support_threshold)
    checks = {'pipeline': results['pipeline']['passed'],
              'controller': results.get('controller', {'passed': True})['passed'],
              'object': results['object']['passed'], 'v2v': results['v2v']['passed'],
              'semantic_action_class': _action_class(actions) is not None,
              'scene_action_links': links, 'object_run_binding': object_binding_ok,
              'first_frame_source_binding': first_frame_ok, 'bounded_trusted_extent': trusted,
              **behavior, 'generated_video_verified': model_video is not None,
              'elapsed_threshold': bool(elapsed_ok),
              'held_out_doorway_and_column': doorway_column,
              'held_out_landmark_policy': isinstance(landmark_required, bool),
              'held_out_geometry_thresholds': geometry_ok}
    missing = [key for key, passed in checks.items() if not passed]
    return {'paths': {key: str(value) if value else None for key, value in paths.items()},
            'checks': checks, 'stage_results': results, 'missing_evidence': missing,
            'semantic_action_class': _action_class(actions),
            'generated_video': {'path': model_video[0], 'sha256': model_video[1]} if model_video else None,
            'trusted_extent': extent if trusted else None,
            'held_out_landmarks': {'applicable': landmark_required,
                                   'observed_pass': observed_landmarks,
                                   'policy_satisfied': doorway_column},
            'held_out_evaluation': heldout}


def _finite_metric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finite_threshold(value):
    return _finite_metric(value) and 0 <= value <= 1


def _route_support_thresholds_valid(values):
    thresholds = values.get('minimum_supported_route_fraction') if isinstance(values, dict) else None
    return (isinstance(thresholds, dict) and set(thresholds) == set(INPUTS) and
            all(_finite_threshold(thresholds.get(name)) for name in INPUTS))


def _heldout_checks(heldout, thresholds, landmark_required, route_support_threshold):
    metrics = heldout.get('metrics', {})
    landmark_pass = bool(heldout.get('valid') and
        _finite_metric(metrics.get('doorway_sample_passability_fraction')) and
        metrics.get('doorway_sample_passability_fraction') == 1 and
        metrics.get('fixed_column_in_trusted_extent') is True and
        metrics.get('fixed_column_blocked_by_wall') is True)
    doorway_column = (landmark_pass if landmark_required is True else
                      bool(heldout.get('valid') and landmark_required is False))
    support_threshold = route_support_threshold
    geometry = bool(heldout.get('valid') and isinstance(thresholds, dict) and
        _finite_threshold(support_threshold) and
        _finite_threshold(thresholds.get('minimum_doorway_sample_passability_fraction')) and
        _finite_metric(metrics.get('supported_route_fraction')) and
        metrics['supported_route_fraction'] >= support_threshold and
        (landmark_required is False or
         (_finite_metric(metrics.get('doorway_sample_passability_fraction')) and
          metrics['doorway_sample_passability_fraction'] >= thresholds['minimum_doorway_sample_passability_fraction'])))
    observed_landmarks = landmark_pass if heldout.get('valid') else None
    return doorway_column, geometry, observed_landmarks


def _landmark_coverage(matrix, values):
    applicability = values.get('landmark_applicability') if isinstance(values, dict) else None
    minimum = values.get('minimum_landmark_routes') if isinstance(values, dict) else None
    if (not isinstance(applicability, dict) or set(applicability) != set(INPUTS) or
            any(not isinstance(applicability.get(name), bool) for name in INPUTS) or
            not isinstance(minimum, int) or isinstance(minimum, bool) or
            not 1 <= minimum <= len(INPUTS)):
        return False, {'declared_routes': [], 'passed_routes': [], 'minimum_routes': minimum,
                       'configured': False}
    required = [name for name in INPUTS if applicability[name]]
    passed = [name for name in required
              if matrix[name]['checks'].get('held_out_doorway_and_column') and
              matrix[name]['checks'].get('held_out_geometry_thresholds')]
    ok = len(required) >= minimum and len(passed) == len(required)
    return ok, {'declared_routes': required, 'passed_routes': passed,
                'minimum_routes': minimum, 'configured': True}


def _thresholds_frozen(thresholds, development):
    return bool(development and development.is_file() and
                isinstance(thresholds, dict) and
                thresholds.get('schema') == 'pwm.acceptance-thresholds.v1' and
                thresholds.get('frozen_from_sha256') == sha(development))


def evaluate(config_path):
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    base = config_path.parent
    thresholds_path = resolve(base, config.get('thresholds'))
    development = resolve(base, config.get('development_sample'))
    thresholds = read_json(thresholds_path) if thresholds_path and thresholds_path.is_file() else {}
    frozen = _thresholds_frozen(thresholds, development)
    maximum_elapsed = thresholds.get('values', {}).get('maximum_elapsed_time_s')
    geometry_thresholds = thresholds.get('values', {})
    applicability = geometry_thresholds.get('landmark_applicability', {})
    capture_root = resolve(base, config.get('held_out_capture'))
    matrix = {name: _check_input(name, config.get('inputs', {}).get(name, {}), base, maximum_elapsed,
                                 capture_root, geometry_thresholds if frozen else None,
                                 applicability.get(name) if frozen and isinstance(applicability, dict) else None)
              for name in INPUTS}
    landmark_coverage_ok, landmark_coverage = _landmark_coverage(
        matrix, geometry_thresholds if frozen else {})
    classes = [row['semantic_action_class'] for row in matrix.values()]
    same_class = bool(classes and all(value == classes[0] and value is not None for value in classes))
    generated = [row['generated_video']['sha256'] for row in matrix.values() if row['generated_video']]
    review_path = resolve(base, config.get('review_record'))
    review = read_json(review_path) if review_path and review_path.is_file() else {}
    reviewed = bool(len(generated) == len(INPUTS) and review.get('human_review') is True and
                    review.get('decision') == 'pass' and review.get('reviewer') and
                    set(review.get('reviewed_video_sha256', [])) == set(generated))
    checks = {'config_schema': config.get('schema') == 'pwm.acceptance-config.v1',
              'thresholds_frozen_to_development_sample': frozen,
              'per_route_supported_route_thresholds': bool(
                  frozen and _route_support_thresholds_valid(geometry_thresholds)),
              'held_out_landmark_coverage': bool(frozen and landmark_coverage_ok),
              'same_semantic_action_class': same_class,
              'all_input_preflights': all(all(row['checks'].values()) for row in matrix.values()),
              'human_video_review': reviewed}
    return {'schema': SCHEMA, 'status': 'incomplete', 'passed': False,
            'checks': checks, 'input_matrix': matrix,
            'held_out_landmark_coverage': landmark_coverage,
            'missing_evidence': [key for key, value in checks.items() if not value],
            'human_review': review or {'status': 'pending'},
            'limitation': 'Doom held-out geometry scores do not establish movable-body ground truth or full room recovery; no full acceptance is claimed.'}


def review_queue(config_path):
    report = evaluate(config_path)
    return {'schema': 'pwm.human-video-review-queue.v1', 'auto_pass_allowed': False,
            'items': [{'input': name, 'video_path': row['generated_video']['path'],
                       'video_sha256': row['generated_video']['sha256']}
                      for name, row in report['input_matrix'].items() if row['generated_video']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('evaluate', 'review-queue'):
        sub.add_parser(name).add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.config) if args.command == 'evaluate' else review_queue(args.config)
    print(json.dumps(result, sort_keys=True, indent=2))
    if args.command == 'evaluate':
        raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
