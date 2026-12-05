"""Read-only acceptance observations for checked DA3 scene/replay/proxy artifacts.

This adapter reports evidence and abstentions. It does not certify issue #40.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from experiments.indoor_static import da3_scene_builder, da3_first_person, da3_proxy_renderer
from experiments.indoor_static import da3_object_replay
from experiments.indoor_static import da3_multiview_object_replay
from experiments.indoor_static import da3_multiview_object_proxy_renderer

SCHEMA = 'pwm.da3-acceptance-observations.v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _observation(status, detail=None):
    row = {'status': status}
    if detail is not None:
        row['detail'] = detail
    return row


def _object_contact_displacement(obj):
    """Use the DA3 object replay's grid-space state and per-step contact events."""
    steps = obj.get('steps') if isinstance(obj, dict) else None
    initial = obj.get('initial') if isinstance(obj, dict) else None
    if not isinstance(initial, dict) or not isinstance(steps, list):
        return False
    states = [initial.get('object', {}).get('position_grid_m')]
    states.extend(step.get('object', {}).get('position_grid_m') if isinstance(step, dict) else None
                  for step in steps)
    for before, after, step in zip(states, states[1:], steps):
        contacts = step.get('contacts', []) if isinstance(step, dict) else []
        has_contact = any(isinstance(c, dict) and c.get('type') == 'player_object_contact'
                          for c in contacts)
        valid = all(isinstance(point, list) and len(point) == 3 and
                    all(type(v) in (int, float) and math.isfinite(float(v)) for v in point)
                    for point in (before, after))
        if valid and has_contact and math.dist(before, after) > 1e-5:
            return True
    return False


def _multiview_object_observations(obj):
    """Measure object motion and contacts from a checked multiview replay."""
    initial = obj.get('initial') if isinstance(obj, dict) else None
    steps = obj.get('steps') if isinstance(obj, dict) else None
    if not isinstance(initial, dict) or not isinstance(steps, list):
        raise ValueError('checked multiview object replay has invalid state records')
    position = initial.get('object', {}).get('position_grid_m')
    if not _valid_point(position):
        raise ValueError('checked multiview object replay has invalid initial object position')
    contact_displacements = []
    idle_displacements = []
    blocked_static_contacts = 0
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError('checked multiview object replay has invalid step')
        next_position = step.get('object', {}).get('position_grid_m')
        if not _valid_point(next_position):
            raise ValueError('checked multiview object replay has invalid object position')
        contacts = step.get('contacts', [])
        if not isinstance(contacts, list):
            raise ValueError('checked multiview object replay has invalid contacts')
        horizontal = math.hypot(next_position[0] - position[0], next_position[2] - position[2])
        if any(isinstance(c, dict) and c.get('type') == 'player_object_contact' for c in contacts):
            contact_displacements.append(horizontal)
        if any(isinstance(c, dict) and c.get('type') == 'static_scene_contact' for c in contacts):
            blocked_static_contacts += 1
        action = step.get('action')
        move = action.get('move') if isinstance(action, dict) else None
        if (isinstance(move, dict) and move.get('right') == 0 and move.get('forward') == 0
                and not action.get('jump')):
            idle_displacements.append(horizontal)
        position = next_position
    return contact_displacements, idle_displacements, blocked_static_contacts


def _valid_point(point):
    return (isinstance(point, list) and len(point) == 3 and
            all(type(v) in (int, float) and math.isfinite(float(v)) for v in point))


def evaluate(scene_run, replay_run, proxy_run, *, object_replay_run=None,
             multiview_object_replay_run=None, multiview_object_frames_run=None,
             heldout_diagnostics=None):
    """Re-run the artifact checkers and summarize only directly evidenced facts."""
    scene_run, replay_run, proxy_run = map(Path, (scene_run, replay_run, proxy_run))
    report = {'schema': SCHEMA, 'valid': False, 'checks': {}, 'observations': {},
              'hashes': {}, 'errors': []}
    try:
        scene_record = da3_scene_builder.check(scene_run)
        replay_record = da3_first_person.check(replay_run)
        proxy_record = da3_proxy_renderer.check(proxy_run)
        if not replay_record.get('passed'):
            raise ValueError('DA3 first-person replay checker rejected the replay')
        if not proxy_record.get('passed'):
            raise ValueError('DA3 proxy renderer checker rejected the proxy')
        scene_path, replay_path = scene_run / 'scene.json', replay_run / 'replay.json'
        scene, replay = _read(scene_path), _read(replay_path)
        render = _read(proxy_run / 'render.json')
        scene_digest, replay_digest = sha(scene_path), sha(replay_path)
        if (replay.get('scene_sha256') != scene_digest or
                Path(replay.get('scene_path', '')).resolve() != scene_path.resolve()):
            raise ValueError('replay scene lineage differs from supplied DA3 scene')
        if (render.get('scene_sha256') != scene_digest or
                render.get('replay_sha256') != replay_digest):
            raise ValueError('proxy scene/replay lineage differs from supplied DA3 inputs')
        report['checks'] = {'scene': 'passed', 'replay': 'passed', 'proxy': 'passed'}
        report['hashes'] = {'scene_sha256': sha(scene_path), 'scene_run_sha256': sha(scene_run / 'run.json'),
                            'replay_sha256': sha(replay_path), 'proxy_render_sha256': sha(proxy_run / 'render.json')}

        steps = replay.get('steps')
        positions = [s.get('player', {}).get('grid_position_m') for s in steps or []]
        valid_positions = bool(positions) and all(isinstance(p, list) and len(p) == 3 and
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in p) for p in positions)
        if not valid_positions:
            raise ValueError('checked replay has no valid player grid positions')
        geom = da3_first_person.DA3GridGeometry(scene)
        supported = [geom.supported(float(p[0]), float(p[2])) for p in positions]
        report['observations']['scripted_replay_traversal'] = _observation(
            'observed', {'samples': len(positions), 'supported_fraction': sum(supported) / len(supported),
                         'all_samples_supported': all(supported)})
        wall_contacts = sum(any(isinstance(c, dict) and c.get('type') == 'observed_obstacle'
                                for c in s.get('player', {}).get('contacts', [])) for s in steps)
        report['observations']['static_obstruction_contact'] = _observation(
            'observed' if wall_contacts else 'unobserved', {'contact_steps': wall_contacts})
        jumped = any(bool(s.get('action', {}).get('jump')) for s in steps)
        heights = [float(p[1]) for p in positions]
        landed = any(before > 1e-5 and after <= 1e-5 and
                     bool(steps[i].get('player', {}).get('grounded'))
                     for i, (before, after) in enumerate(zip(heights, heights[1:]), start=1))
        report['observations']['jump_landing'] = _observation(
            'observed' if jumped and landed else 'unobserved', {'jump_action': jumped, 'landing_contact': landed})

        # DA3 only observes a voxel grid; no doorway/column labels are inferred.
        report['observations']['doorway_traversal'] = _observation(
            'unobserved', 'DA3 scene has no independently labeled doorway geometry')
        report['observations']['static_column_obstruction'] = _observation(
            'unobserved', 'DA3 scene has no independently labeled static-column landmark')

        if object_replay_run is not None and multiview_object_replay_run is not None:
            raise ValueError('choose only one object replay mode')
        if multiview_object_frames_run is not None and multiview_object_replay_run is None:
            raise ValueError('multiview object frames require --multiview-object-replay-run')
        if multiview_object_replay_run is not None:
            multiview_object_replay_run = Path(multiview_object_replay_run)
            objcheck = da3_multiview_object_replay.check(multiview_object_replay_run)
            if not objcheck.get('passed'):
                raise ValueError('DA3 multiview object replay checker rejected the replay')
            obj_path = multiview_object_replay_run / 'replay.json'
            obj = _read(obj_path)
            if (obj.get('scene_sha256') != scene_digest or
                    Path(obj.get('scene_path', '')).resolve() != scene_path.resolve() or
                    obj.get('actions_sha256') != replay.get('actions_sha256')):
                raise ValueError('DA3 multiview object replay scene/actions lineage differs from supplied replay')
            contact_displacements, idle_displacements, blocked = _multiview_object_observations(obj)
            object_steps = obj['steps']
            object_player_contacts = sum(any(
                isinstance(contact, dict) and contact.get('type') == 'observed_obstacle'
                for contact in step['player']['contacts']) for step in object_steps)
            report['observations']['static_obstruction_contact'] = _observation(
                'observed' if object_player_contacts else 'unobserved',
                {'contact_steps': object_player_contacts,
                 'source': 'multiview_object_replay_runtime_collision'})
            report['checks']['multiview_object_replay'] = 'passed'
            report['hashes']['multiview_object_replay_sha256'] = sha(obj_path)
            report['hashes']['multiview_object_inputs'] = {
                key: obj[key] for key in ('scene_sha256', 'proxy_sha256', 'association_sha256',
                                          'proposal_manifest_sha256', 'rgb_manifest_sha256', 'actions_sha256')}
            measured = [round(value, 7) for value in contact_displacements]
            report['observations']['object_contact_displacement'] = _observation(
                'observed' if any(value > 1e-5 for value in contact_displacements) else 'unobserved',
                {'contact_steps': len(contact_displacements), 'horizontal_displacement_m': measured})
            idle_stable = bool(idle_displacements) and all(value <= 1e-5 for value in idle_displacements)
            report['observations']['object_idle_stability'] = _observation(
                'observed' if idle_stable else 'unobserved',
                {'idle_steps': len(idle_displacements),
                 'horizontal_displacement_m': [round(value, 7) for value in idle_displacements],
                 'stable_within_tolerance': idle_stable if idle_displacements else None})
            report['observations']['blocked_static_object_contacts'] = _observation(
                'observed' if blocked else 'unobserved', {'contact_steps': blocked})
            if multiview_object_frames_run is not None:
                frames_run = Path(multiview_object_frames_run)
                frames_check = da3_multiview_object_proxy_renderer.check(frames_run)
                if not frames_check.get('passed'):
                    raise ValueError('DA3 multiview object frames checker rejected the render')
                frames = _read(frames_run / 'render.json')
                if (frames.get('scene_sha256') != scene_digest or
                        frames.get('replay_sha256') != sha(obj_path) or
                        frames.get('proxy_sha256') != obj.get('proxy_sha256') or
                        Path(frames.get('proxy_path', '')).resolve() != Path(obj.get('proxy_path', '')).resolve()):
                    raise ValueError('DA3 multiview object frames lineage differs from supplied object replay')
                frame_rows = frames.get('frames')
                if not isinstance(frame_rows, list) or len(frame_rows) != len(obj.get('steps', [])):
                    raise ValueError('DA3 multiview object frame count differs from supplied object replay')
                report['checks']['multiview_object_frames'] = 'passed'
                report['hashes']['multiview_object_frames_render_sha256'] = sha(frames_run / 'render.json')
                report['hashes']['multiview_object_frames_inputs'] = {
                    key: frames[key] for key in ('scene_sha256', 'replay_sha256', 'proxy_sha256')}
                report['observations']['multiview_object_frame_count'] = _observation(
                    'observed', {'frame_count': len(frame_rows)})
        elif object_replay_run is not None:
            object_replay_run = Path(object_replay_run)
            objcheck = da3_object_replay.check(object_replay_run)
            if not objcheck.get('passed'):
                raise ValueError('DA3 object replay checker rejected the replay')
            obj = _read(object_replay_run / 'replay.json')
            if (obj.get('scene_sha256') != scene_digest or
                    obj.get('actions_sha256') != replay.get('actions_sha256')):
                raise ValueError('DA3 object replay scene/actions lineage differs from supplied replay')
            contact_displacement = _object_contact_displacement(obj)
            report['checks']['object_replay'] = 'passed'
            report['hashes']['object_replay_sha256'] = sha(object_replay_run / 'replay.json')
            report['observations']['object_contact_displacement'] = _observation(
                'observed' if contact_displacement else 'unobserved',
                {'displacement_after_checked_object_replay': contact_displacement})
        else:
            report['observations']['object_contact_displacement'] = _observation('unobserved', 'no DA3 object replay supplied')

        # No checked producer currently authenticates DA3 held-out route transforms
        # or engine diagnostics, so caller-supplied route claims cannot establish evidence.
        if heldout_diagnostics is None:
            report['observations']['heldout_route'] = _observation('unobserved', 'no independent held-out diagnostics supplied')
        else:
            heldout_path = Path(heldout_diagnostics)
            if heldout_path.is_file():
                report['hashes']['heldout_diagnostics_sha256'] = sha(heldout_diagnostics)
            report['observations']['heldout_route'] = _observation(
                'unobserved', 'DA3 held-out transform/engine diagnostic checker is unavailable')
        report['valid'] = True
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        report['valid'] = False
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene_run', type=Path)
    p.add_argument('replay_run', type=Path)
    p.add_argument('proxy_run', type=Path)
    p.add_argument('--object-replay-run', type=Path)
    p.add_argument('--multiview-object-replay-run', type=Path)
    p.add_argument('--multiview-object-frames-run', type=Path)
    p.add_argument('--heldout-diagnostics', type=Path)
    args = p.parse_args()
    result = evaluate(args.scene_run, args.replay_run, args.proxy_run,
                      object_replay_run=args.object_replay_run,
                      multiview_object_replay_run=args.multiview_object_replay_run,
                      multiview_object_frames_run=args.multiview_object_frames_run,
                      heldout_diagnostics=args.heldout_diagnostics)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(0 if result['valid'] else 1)


if __name__ == '__main__':
    main()
