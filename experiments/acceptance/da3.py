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


def evaluate(scene_run, replay_run, proxy_run, *, object_replay_run=None,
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

        if object_replay_run is not None:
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

        # Held-out engine formats in #31 are Doom-specific. Accept only an explicit
        # DA3 route record; otherwise preserve an abstention instead of applying Doom coordinates.
        if heldout_diagnostics is None:
            report['observations']['heldout_route'] = _observation('unobserved', 'no independent held-out diagnostics supplied')
        else:
            diagnostics = _read(heldout_diagnostics)
            route = diagnostics.get('da3_route') if isinstance(diagnostics, dict) else None
            if (not isinstance(diagnostics, dict) or
                    diagnostics.get('schema') != 'pwm.da3-heldout-engine-diagnostics.v1' or
                    diagnostics.get('independent') is not True or
                    diagnostics.get('scene_sha256') != scene_digest or
                    not isinstance(route, list) or not route):
                report['observations']['heldout_route'] = _observation('unobserved', 'diagnostics do not provide the DA3 route schema')
            else:
                pts = [row.get('grid_position_m') for row in route if isinstance(row, dict)]
                valid = len(pts) == len(route) and all(isinstance(p, list) and len(p) == 3 and
                    all(isinstance(v, (int, float)) and math.isfinite(v) for v in p) for p in pts)
                if not valid:
                    raise ValueError('held-out DA3 route has malformed grid positions')
                inside = [geom.supported(float(p[0]), float(p[2])) for p in pts]
                report['observations']['heldout_route'] = _observation('observed', {
                    'samples': len(pts), 'supported_fraction': sum(inside) / len(inside),
                    'all_samples_supported': all(inside)})
                report['hashes']['heldout_diagnostics_sha256'] = sha(heldout_diagnostics)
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
    p.add_argument('--heldout-diagnostics', type=Path)
    args = p.parse_args()
    result = evaluate(args.scene_run, args.replay_run, args.proxy_run,
                      object_replay_run=args.object_replay_run,
                      heldout_diagnostics=args.heldout_diagnostics)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(0 if result['valid'] else 1)


if __name__ == '__main__':
    main()
