"""Deterministic first-person replay with one checked multiview DA3 object proxy.

Player floor remains the immutable DA3 observed grid. Only proxy-listed
residual voxels are removed from the runtime static collision overlay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

try:
    from . import da3_first_person as fp, da3_scene_builder
    from ..indoor_objects import da3_mask_proxy, da3_multiview_object_proxy, object_physics
except ImportError:
    import da3_first_person as fp
    import da3_scene_builder
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'indoor_objects'))
    import da3_mask_proxy, da3_multiview_object_proxy, object_physics

SCHEMA = 'pwm.da3-multiview-object-replay.v1'
CHECK_SCHEMA = 'pwm.da3-multiview-object-replay-check.v1'
DENSITY = object_physics.MASS_DENSITY
FRICTION = object_physics.FRICTION
RESTITUTION = 0.0
EPS = 1e-8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inputs(scene_path, actions_path, da3_run, proxy_path):
    scene_path, actions_path, da3_run, proxy_path = map(
        lambda value: Path(value).resolve(), (scene_path, actions_path, da3_run, proxy_path))
    scene_record = da3_scene_builder.check(scene_path.parent)
    if scene_record.get('status') != 'complete':
        raise ValueError('DA3 scene builder run did not pass its checker')
    proxy = json.loads(proxy_path.read_text())
    inputs = proxy.get('inputs', {})
    association, proposal = Path(inputs['association_run']), Path(inputs['proposal_run'])
    rgb, proxy_da3, scene_dir = Path(inputs['rgb_source']), Path(inputs['da3_run']), Path(inputs['scene_dir'])
    if proxy_da3.resolve() != da3_run or (scene_dir / 'scene.json').resolve() != scene_path:
        raise ValueError('multiview proxy scene or DA3 lineage differs from supplied inputs')
    proxy_check = da3_multiview_object_proxy.check(proxy_path, association, proposal, rgb, da3_run, scene_dir)
    if proxy_check.get('status') != 'complete' or not all(proxy_check.get('checks', {}).values()):
        raise ValueError('DA3 object proxy did not pass its checker')
    scene = json.loads(scene_path.read_text())
    if proxy.get('schema') != da3_multiview_object_proxy.SCHEMA:
        raise ValueError('unsupported multiview DA3 object proxy schema')
    if (inputs.get('scene_sha256') != sha(scene_path) or
            inputs.get('da3_run_sha256') != sha(da3_run / 'run.json') or
            inputs.get('scene_run_sha256') != sha(scene_dir / 'run.json')):
        raise ValueError('multiview object proxy input lineage differs from supplied runs')
    shape = proxy.get('proxy', {})
    dims, center = shape.get('dimensions_m'), shape.get('center_world_m')
    if shape.get('shape') != 'axis_aligned_box_proxy' or shape.get('movable') is not True:
        raise ValueError('checked DA3 object proxy is not movable; refusing to force mobility')
    if (not isinstance(dims, list) or len(dims) != 3 or not isinstance(center, list) or len(center) != 3
            or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in dims)
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in center)):
        raise ValueError('invalid metric DA3 object bounds')
    scene_run_path, scene_run_hash, _ = fp._verified_scene_run(scene_path)
    geometry = fp.DA3GridGeometry(scene)
    return scene, geometry, shape, proxy, {
        'scene_path': str(scene_path), 'scene_sha256': sha(scene_path),
        'scene_builder_run_path': str(scene_run_path), 'scene_builder_run_sha256': scene_run_hash,
        'da3_run_path': str(da3_run), 'da3_run_sha256': sha(da3_run / 'run.json'),
        'proxy_path': str(proxy_path), 'proxy_sha256': sha(proxy_path),
        'association_run_path': str(association.resolve()), 'association_sha256': inputs['association_sha256'],
        'proposal_run_path': str(proposal.resolve()), 'proposal_manifest_sha256': inputs['proposal_manifest_sha256'],
        'rgb_source_path': str(rgb.resolve()), 'rgb_manifest_sha256': inputs['rgb_manifest_sha256'],
        'scene_dir_path': str(scene_dir.resolve()), 'scene_run_sha256': inputs['scene_run_sha256'],
    }


def _project_object(geometry, shape):
    # Proxy center is in shared world coordinates; map onto the DA3 floor frame.
    pos = shape['center_world_m']
    delta = [pos[k] - geometry.origin[k] for k in range(3)]
    u = sum(delta[k] * geometry.axis_u[k] for k in range(3))
    v = sum(delta[k] * geometry.axis_v[k] for k in range(3))
    foot = sum(delta[k] * geometry.normal[k] for k in range(3)) - shape['dimensions_m'][1] / 2
    sx, sy, sz = shape['dimensions_m']
    return {'id': 'da3-object-000', 'position_grid_m': [u, max(0.0, foot), v],
            'dimensions_m': [sx, sy, sz], 'velocity_grid_m_s': [0.0, 0.0, 0.0],
            'velocity_y_m_s': 0.0, 'mass_kg': sx * sy * sz * DENSITY,
            'friction': FRICTION, 'restitution': RESTITUTION,
            'proxy_source': 'checked_da3_mask_proxy'}


def _overlap(px, pz, radius, obj):
    u, _, v = obj['position_grid_m']; sx, _, sz = obj['dimensions_m']
    dx, dz = max(abs(px-u)-sx/2, 0.0), max(abs(pz-v)-sz/2, 0.0)
    return math.hypot(dx, dz) <= radius + EPS


def _swept_overlap(x0, z0, x1, z1, radius, obj, player_foot0,
                   player_foot1, object_foot0, object_foot1, player_height):
    """Swept horizontal overlap clipped to times with vertical overlap."""
    u, _, v = obj['position_grid_m']; sx, _, sz = obj['dimensions_m']
    lo_x, hi_x = u - sx/2 - radius, u + sx/2 + radius
    lo_z, hi_z = v - sz/2 - radius, v + sz/2 + radius
    dx, dz = x1-x0, z1-z0
    enter, leave = 0.0, 1.0
    for origin, direction, low, high in ((x0, dx, lo_x, hi_x), (z0, dz, lo_z, hi_z)):
        if abs(direction) <= EPS:
            if origin < low or origin > high:
                return False
            continue
        a, b = (low-origin)/direction, (high-origin)/direction
        if a > b:
            a, b = b, a
        enter, leave = max(enter, a), min(leave, b)
        if enter > leave:
            return False
    # Intersect the horizontal contact-time interval with both linear vertical
    # overlap constraints: player bottom <= object top and object bottom <=
    # player top. This avoids treating a whole jump arc as simultaneous.
    interval = [enter, leave]
    def constrain(value0, value1):
        slope = value1 - value0
        if abs(slope) <= EPS:
            return value0 <= EPS
        crossing = -value0 / slope
        if slope > 0:
            interval[1] = min(interval[1], crossing)
        else:
            interval[0] = max(interval[0], crossing)
        return interval[0] <= interval[1] + EPS
    player_minus_object_top0 = player_foot0 - (object_foot0 + obj['dimensions_m'][1])
    player_minus_object_top1 = player_foot1 - (object_foot1 + obj['dimensions_m'][1])
    object_minus_player_top0 = object_foot0 - (player_foot0 + player_height)
    object_minus_player_top1 = object_foot1 - (player_foot1 + player_height)
    return (constrain(player_minus_object_top0, player_minus_object_top1) and
            constrain(object_minus_player_top0, object_minus_player_top1))


def _vertical_overlap(player_foot, player_height, object_foot, object_height):
    return (player_foot < object_foot + object_height - EPS and
            player_foot + player_height > object_foot + EPS)


def _static_object_clear(geometry, u, foot, v, obj, overlay, inferred_support=()):
    sx, sy, sz = obj['dimensions_m']
    # Every footprint cell needs observed support; corner-only checks miss
    # holes under the center of a wide proxy.
    xs = da3_mask_proxy._positive_volume_cells(u-sx/2, u+sx/2, geometry.cell)
    zs = da3_mask_proxy._positive_volume_cells(v-sz/2, v+sz/2, geometry.cell)
    support = geometry.floor | set(inferred_support)
    if not all((i, j) in support for i in xs for j in zs):
        return False
    hs = da3_mask_proxy._positive_volume_cells(foot, foot+sy, geometry.cell)
    return not any((i, j, h) in overlay for i in xs for j in zs for h in hs)


class ObjectPlayerSession:
    """Incremental deterministic replay; each advance consumes one action."""

    def __init__(self, scene, object_shape, proxy_artifact, actions_doc):
        actions = actions_doc.get('actions') if isinstance(actions_doc, dict) else None
        if not isinstance(actions, list) or not actions:
            raise ValueError('action script must contain a nonempty actions list')
        if object_shape.get('movable') is not True:
            raise ValueError('object proxy is immovable; refusing to override DA3 mobility decision')
        proxy = proxy_artifact.get('proxy', {})
        residual = {tuple(map(int, row)) for row in proxy.get('residual_object_voxels_xzh', [])}
        inferred = {tuple(map(int, row)) for row in proxy.get('inferred_object_support_cells_xz', [])}
        original_geometry = fp.DA3GridGeometry(scene)
        if not residual <= original_geometry.obstacles:
            raise ValueError('proxy residual voxels are not present in the immutable scene')
        runtime_scene = json.loads(json.dumps(scene))
        runtime_scene['static_geometry']['voxels_xzh'] = [
            row for row in scene['static_geometry']['voxels_xzh'] if tuple(row) not in residual]
        self.geometry = fp.DA3GridGeometry(runtime_scene)
        self.overlay = self.geometry.obstacles
        self.inferred = inferred
        self.object = _project_object(self.geometry, object_shape)
        if not _static_object_clear(self.geometry, *self.object['position_grid_m'], self.object,
                                    self.overlay, inferred):
            raise ValueError('initial object proxy lacks observed floor support or clear static volume')
        self.actions = actions
        self.state = fp.initial_state(self.geometry, actions_doc)
        self.initial = {'player': self.state, 'object': json.loads(json.dumps(self.object))}
        self.index = 0

    @property
    def done(self):
        return self.index >= len(self.actions)

    def advance(self, action=None):
        """Consume exactly the next semantic action, optionally checking its value."""
        if self.done:
            raise StopIteration('all semantic actions have been consumed')
        index = self.index
        expected = self.actions[index]
        if action is not None and action != expected:
            raise ValueError('action does not match the next semantic action')
        action = expected
        player_step = fp.advance(self.geometry, self.state, action, index)
        next_player = player_step['player']
        dt = float(action['dt_s'])
        old_u, old_foot, old_v = self.object['position_grid_m']
        old_vel = self.object['velocity_grid_m_s']
        # Integrate gravity and horizontal friction deterministically.
        vy = self.object['velocity_y_m_s'] - fp.GRAVITY_M_S2 * dt
        next_foot = old_foot + vy * dt
        if next_foot <= 0:
            next_foot, vy = 0.0, 0.0
        nx = old_u + old_vel[0] * dt
        nz = old_v + old_vel[2] * dt
        decay = max(0.0, 1.0 - FRICTION * fp.GRAVITY_M_S2 * dt /
                    max(math.hypot(old_vel[0], old_vel[2]), EPS))
        vx, vz = old_vel[0] * decay, old_vel[2] * decay
        contacts = []
        # Player blocks against static first. Resolve object contact from actual
        # displacement, then apply an inelastic push impulse along motion.
        pu, pf, pv = next_player['grid_position_m']
        prior_u, prior_v = self.state['grid_position_m'][0], self.state['grid_position_m'][2]
        du, dv = pu-prior_u, pv-prior_v
        prior_foot = self.state['grid_position_m'][1]
        had_player_contact = False
        if _swept_overlap(prior_u, prior_v, pu, pv, self.geometry.radius, self.object,
                          prior_foot, pf, old_foot, next_foot, self.geometry.height):
            had_player_contact = True
            # Use the first-contact tangent only; a step ending past the proxy
            # cannot create an impulse in the far-side direction.
            speed = math.hypot(du, dv) / dt
            if speed > EPS:
                norm = math.hypot(du, dv)
                nx += du/norm * min(speed * dt * .65, .25)
                nz += dv/norm * min(speed * dt * .65, .25)
                impulse = self.object['mass_kg'] * speed
                vx += du/norm * impulse / self.object['mass_kg']
                vz += dv/norm * impulse / self.object['mass_kg']
                contacts.append({'type': 'player_object_contact', 'normal_grid': [du/norm, dv/norm],
                                 'relative_speed_m_s': round(speed, 7),
                                 'impulse_kg_m_s': round(impulse, 7)})
            # Prevent interpenetration; retain the pre-step location if the
            # candidate object position cannot resolve the capsule overlap.
            if (_overlap(pu, pv, self.geometry.radius, {**self.object, 'position_grid_m': [nx, next_foot, nz]}) and
                    _vertical_overlap(pf, self.geometry.height, next_foot, self.object['dimensions_m'][1])):
                nx, nz, vx, vz = old_u, old_v, 0.0, 0.0
                contacts.append({'type': 'object_player_blocked'})
        # Reject static-geometry penetration; the immovable environment wins.
        # The checked inferred cells form a fixed object-only support region.
        # This lets the proxy settle and move slightly over its occluded
        # starting footprint without expanding support into unknown floor.
        if not _static_object_clear(self.geometry, nx, next_foot, nz, self.object, self.overlay, self.inferred):
            nx, nz, next_foot, vx, vz, vy = old_u, old_v, old_foot, 0.0, 0.0, 0.0
            contacts.append({'type': 'static_scene_contact', 'response': 'blocked_inelastic'})
        if had_player_contact and math.hypot(nx-old_u, nz-old_v) > EPS:
            contacts.append({'type': 'object_push', 'from_grid_m': [old_u, old_v],
                             'to_grid_m': [nx, nz]})
        if next_foot == 0:
            contacts.append({'type': 'floor_contact', 'response': 'settled'})
        self.object['position_grid_m'] = [round(nx, 7), round(next_foot, 7), round(nz, 7)]
        self.object['velocity_grid_m_s'] = [round(vx, 7), round(0.0 if next_foot == 0 else vy, 7), round(vz, 7)]
        self.object['velocity_y_m_s'] = round(0.0 if next_foot == 0 else vy, 7)
        if (_overlap(pu, pv, self.geometry.radius, self.object) and
                _vertical_overlap(pf, self.geometry.height, self.object['position_grid_m'][1],
                                  self.object['dimensions_m'][1])):
            pu, pv = prior_u, prior_v
            next_player['grid_position_m'][0] = round(pu, 7)
            next_player['grid_position_m'][2] = round(pv, 7)
            next_player['position_m'] = self.geometry.world_position(pu, next_player['grid_position_m'][1], pv)
            next_player['contacts'].append({'type': 'movable_object', 'object_id': self.object['id'], 'response': 'blocked'})
        else:
            contacts.append({'type': 'player_clear', 'object_id': self.object['id']})
        self.state = next_player
        self.index += 1
        return {'index': index, 'action': action, 'player': next_player,
                'object': json.loads(json.dumps(self.object)), 'contacts': contacts}


def replay(scene, object_shape, proxy_artifact, actions_doc):
    session = ObjectPlayerSession(scene, object_shape, proxy_artifact, actions_doc)
    steps = []
    while not session.done:
        steps.append(session.advance())
    return {'schema': SCHEMA, 'implementation': 'da3-observed-grid-object-aabb-v1',
            'physics': {'density_kg_m3': DENSITY, 'friction': FRICTION,
                        'restitution': RESTITUTION, 'gravity_m_s2': fp.GRAVITY_M_S2,
                        'source': 'issue36_uniform_proxy_rules'},
            'initial': session.initial, 'steps': steps,
            'limitations': ['upright axis-aligned box proxy only; no rotation solver',
            'player remains limited to observed DA3 floor and checked runtime static occupancy',
            'runtime collision overlay removes only checked residual object voxels',
            'inferred object-only support is limited to the proxy-listed fixed cells',
            'movability is used only when checked multiview proxy says movable']}


def run(scene_path, actions_path, da3_run, proxy_path, output):
    paths = [Path(p).resolve() for p in (scene_path, actions_path, da3_run, proxy_path, output)]
    scene_path, actions_path, da3_run, proxy_path, output = paths
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    scene, geometry, shape, proxy, lineage = _inputs(scene_path, actions_path, da3_run, proxy_path)
    artifact = replay(scene, shape, proxy, json.loads(actions_path.read_text()))
    artifact.update(lineage, actions_path=str(actions_path), actions_sha256=sha(actions_path))
    output.mkdir(parents=True, exist_ok=True)
    (output/'replay.json').write_text(json.dumps(artifact, sort_keys=True, indent=2)+'\n')
    (output/'manifest.json').write_text(json.dumps({'schema': SCHEMA,
        'outputs_sha256': {'replay.json': sha(output/'replay.json')}}, sort_keys=True, indent=2)+'\n')
    audit = check(output)
    if not audit.get('passed'):
        raise ValueError(f'generated DA3 object replay failed self-check: {audit.get("checks")}')
    return artifact


def check(output):
    output = Path(output).resolve()
    try:
        files = list(output.iterdir())
        if {p.name for p in files} != {'replay.json', 'manifest.json'} or any(p.is_symlink() or not p.is_file() for p in files):
            raise ValueError('unexpected output inventory')
        record = json.loads((output/'replay.json').read_text())
        manifest = json.loads((output/'manifest.json').read_text())
        checks = {'schema': record.get('schema') == SCHEMA == manifest.get('schema'),
                  'output_hash': manifest.get('outputs_sha256') == {'replay.json': sha(output/'replay.json')},
                  'scene_hash': sha(record['scene_path']) == record['scene_sha256'],
                  'actions_hash': sha(record['actions_path']) == record['actions_sha256'],
                  'proxy_hash': sha(record['proxy_path']) == record['proxy_sha256'],
                  'da3_run_hash': sha(Path(record['da3_run_path'])/'run.json') == record['da3_run_sha256']}
        try:
            scene, _, shape, proxy, lineage = _inputs(record['scene_path'], record['actions_path'], record['da3_run_path'], record['proxy_path'])
            checks['lineage'] = all(record[k] == v for k, v in lineage.items())
            expected = replay(scene, shape, proxy, json.loads(Path(record['actions_path']).read_text()))
            expected.update({k: record[k] for k in ('scene_path','scene_sha256','scene_builder_run_path','scene_builder_run_sha256','da3_run_path','da3_run_sha256','proxy_path','proxy_sha256','actions_path','actions_sha256','association_run_path','association_sha256','proposal_run_path','proposal_manifest_sha256','rgb_source_path','rgb_manifest_sha256','scene_dir_path','scene_run_sha256')})
            checks['deterministic_replay'] = record == expected
        except (OSError, ValueError, KeyError, TypeError, ImportError):
            checks['lineage'] = checks['deterministic_replay'] = False
        return {'schema': CHECK_SCHEMA, 'passed': all(checks.values()), 'checks': checks}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return {'schema': CHECK_SCHEMA, 'passed': False, 'checks': {'artifact_valid': False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_cmd = sub.add_parser('run')
    for name in ('scene', 'actions', 'da3_run', 'proxy', 'output'):
        run_cmd.add_argument(name, type=Path)
    check_cmd = sub.add_parser('check'); check_cmd.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.scene, args.actions, args.da3_run, args.proxy, args.output) if args.command == 'run' else check(args.output)
    print(json.dumps(result, sort_keys=True))
    if args.command == 'check' and not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
