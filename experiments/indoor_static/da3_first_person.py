"""Conservative first-person replay over observed DA3 floor cells and voxels.

This adapter deliberately treats every missing floor cell as unknown. It never
fills gaps or converts a bounding box into walkable space. The caller must run
``da3_scene_builder.check(scene_path.parent)`` before replaying a production
scene. The production run/check entrypoints enforce that check and retain its
run-manifest hash; :func:`replay` remains a low-level geometry helper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'pwm.da3-first-person-replay.v1'
CHECK_SCHEMA = 'pwm.da3-first-person-check.v1'
UP = (0.0, 1.0, 0.0)
RADIUS_M = 0.18
HEIGHT_M = 1.70
EYE_HEIGHT_M = 1.60
WALK_SPEED_M_S = 3.0
JUMP_SPEED_M_S = 4.5
GRAVITY_M_S2 = 9.81
EPS = 1e-8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verified_scene_run(scene_path):
    scene_path = Path(scene_path).resolve()
    if scene_path.name != 'scene.json':
        raise ValueError('verified DA3 replay requires a builder scene.json')
    try:
        from . import da3_scene_builder
    except ImportError:
        import da3_scene_builder
    run_record = da3_scene_builder.check(scene_path.parent)
    run_path = scene_path.parent / 'run.json'
    outputs = run_record.get('outputs') if isinstance(run_record, dict) else None
    if (not isinstance(run_record, dict) or
            run_record.get('schema') != 'pwm.da3-indoor-static-scene-run.v1' or
            run_record.get('status') != 'complete' or
            not isinstance(outputs, dict) or outputs.get('scene.json') != sha(scene_path)):
        raise ValueError('DA3 scene builder checker returned invalid lineage')
    return run_path.resolve(), sha(run_path), run_record


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(a):
    size = math.sqrt(_dot(a, a))
    if not math.isfinite(size) or size <= EPS:
        raise ValueError('invalid DA3 floor plane normal')
    return tuple(value / size for value in a)


def _basis(normal):
    # Match the scene builder's local grid axes exactly.
    right = (1.0, 0.0, 0.0)
    projection = _dot(right, normal)
    right = tuple(right[i] - projection * normal[i] for i in range(3))
    if math.sqrt(_dot(right, right)) < 1e-6:
        right = (0.0, 0.0, 1.0)
        projection = _dot(right, normal)
        right = tuple(right[i] - projection * normal[i] for i in range(3))
    right = _unit(right)
    forward = _unit(_cross(right, normal))
    return right, forward


class DA3GridGeometry:
    """Collision and support queries for the builder's explicit grid schema."""

    def __init__(self, scene, radius_m=RADIUS_M, height_m=HEIGHT_M):
        if not isinstance(scene, dict) or scene.get('schema') != 'pwm.da3-indoor-static-scene.v1':
            raise ValueError('unsupported DA3 scene schema')
        if scene.get('coordinate_convention') != {
                'x': 'right', 'y': 'up', 'z': 'forward', 'units': 'meters'}:
            raise ValueError('unsupported DA3 coordinate convention')
        floor = scene.get('floor', {})
        static = scene.get('static_geometry', {})
        plane = floor.get('plane')
        self.cell = floor.get('cell_size_m')
        if (not isinstance(plane, list) or len(plane) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in plane)
                or not isinstance(self.cell, (int, float)) or not math.isfinite(self.cell)
                or self.cell <= 0):
            raise ValueError('invalid DA3 floor plane or cell size')
        self.normal = _unit(tuple(float(v) for v in plane[:3]))
        # A steep floor is outside this upright-player adapter's contract.
        if self.normal[1] < math.cos(math.radians(25)):
            raise ValueError('DA3 floor normal is too far from upright gravity')
        self.d = float(plane[3]) / math.sqrt(sum(float(v) ** 2 for v in plane[:3]))
        self.origin = tuple(-self.d * value for value in self.normal)
        self.axis_u, self.axis_v = _basis(self.normal)
        self.radius = float(radius_m)
        self.height = float(height_m)
        if not (math.isfinite(self.radius) and self.radius > 0 and
                math.isfinite(self.height) and self.height > 2 * self.radius):
            raise ValueError('invalid player dimensions')
        cells = floor.get('cells_xz')
        voxels = static.get('voxels_xzh')
        if not isinstance(cells, list) or not cells or not isinstance(voxels, list):
            raise ValueError('DA3 scene needs observed floor cells and voxel list')
        self.floor = self._integer_cells(cells, 2, 'floor')
        self.obstacles = self._integer_cells(voxels, 3, 'obstacle')
        self.obstacle_index = {}
        for i, j, h in sorted(self.obstacles):
            self.obstacle_index.setdefault((i, j), []).append(h)

    @staticmethod
    def _integer_cells(rows, width, label):
        result = set()
        for row in rows:
            if (not isinstance(row, list) or len(row) != width or
                    any(not isinstance(value, int) or isinstance(value, bool) for value in row)):
                raise ValueError(f'invalid {label} cell')
            value = tuple(row)
            if value in result:
                raise ValueError(f'duplicate {label} cell')
            result.add(value)
        return result

    def _nearby_cells(self, u, v):
        reach = math.ceil(self.radius / self.cell) + 1
        i0, i1 = math.floor(u / self.cell) - reach, math.floor(u / self.cell) + reach
        j0, j1 = math.floor(v / self.cell) - reach, math.floor(v / self.cell) + reach
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                yield i, j

    def _distance_to_cell(self, u, v, i, j):
        x0, z0 = i * self.cell, j * self.cell
        dx = max(x0 - u, 0.0, u - (x0 + self.cell))
        dz = max(z0 - v, 0.0, v - (z0 + self.cell))
        return math.hypot(dx, dz)

    def supported(self, u, v):
        # The complete horizontal capsule footprint must rest on measured cells.
        for i, j in self._nearby_cells(u, v):
            if self._distance_to_cell(u, v, i, j) < self.radius - EPS and (i, j) not in self.floor:
                return False
        return True

    def footprint_supported(self, u, v, sx, sz):
        """Require observed floor cells under every positive-area AABB slice."""
        x0, x1 = u - sx / 2, u + sx / 2
        z0, z1 = v - sz / 2, v + sz / 2
        i0, i1 = math.floor(x0 / self.cell), math.ceil(x1 / self.cell) - 1
        j0, j1 = math.floor(z0 / self.cell), math.ceil(z1 / self.cell) - 1
        for i in range(i0, i1 + 1):
            if min(x1, (i + 1) * self.cell) - max(x0, i * self.cell) <= EPS:
                continue
            for j in range(j0, j1 + 1):
                if min(z1, (j + 1) * self.cell) - max(z0, j * self.cell) <= EPS:
                    continue
                if (i, j) not in self.floor:
                    return False
        return True

    def obstacle_contact(self, u, foot, v):
        low, high = foot, foot + self.height
        for i, j in self._nearby_cells(u, v):
            for h in self.obstacle_index.get((i, j), ()):
                bottom, top = h * self.cell, (h + 1) * self.cell
                if high <= bottom + EPS or low >= top - EPS:
                    continue
                if self._distance_to_cell(u, v, i, j) < self.radius - EPS:
                    return (i, j, h)
        return None

    def can_occupy(self, u, foot, v):
        return self.supported(u, v) and self.obstacle_contact(u, foot, v) is None

    def world_position(self, u, foot, v):
        # Height follows the measured floor normal; view-up remains global +Y.
        return [round(self.origin[k] + self.axis_u[k] * u + self.axis_v[k] * v
                      + self.normal[k] * foot, 7) for k in range(3)]


def _first_supported(geometry):
    # Keep an automatically selected spawn near the source camera at the
    # shared-frame origin. Lexicographic order can place it at a far room edge.
    nearest_first = sorted(
        geometry.floor,
        key=lambda cell: (((cell[0] + 0.5) * geometry.cell) ** 2
                          + ((cell[1] + 0.5) * geometry.cell) ** 2, cell),
    )
    for i, j in nearest_first:
        u, v = (i + 0.5) * geometry.cell, (j + 0.5) * geometry.cell
        if geometry.can_occupy(u, 0.0, v):
            return u, v
    raise ValueError('no supported initial player footprint in measured floor cells')


def _rotate_local(right, forward, yaw_deg):
    angle = math.radians(yaw_deg)
    c, s = math.cos(angle), math.sin(angle)
    return right * c + forward * s, forward * c - right * s


def replay(scene, actions_doc, *, radius_m=RADIUS_M, height_m=HEIGHT_M,
           eye_height_m=EYE_HEIGHT_M):
    geometry = DA3GridGeometry(scene, radius_m, height_m)
    actions = actions_doc.get('actions') if isinstance(actions_doc, dict) else None
    if not isinstance(actions, list) or not actions:
        raise ValueError('action script must contain a nonempty actions list')
    state = initial_state(geometry, actions_doc, eye_height_m=eye_height_m)
    initial = dict(state)
    steps = []
    for index, action in enumerate(actions):
        step = advance(geometry, state, action, index, eye_height_m=eye_height_m)
        state = step['player']
        steps.append(step)
    return {'schema': SCHEMA, 'implementation': 'da3-observed-grid-capsule-v1',
            'scene': scene, 'player': {'radius_m': geometry.radius,
                'height_m': geometry.height, 'eye_height_m': float(eye_height_m),
                'gravity_m_s2': GRAVITY_M_S2, 'walk_speed_m_s': WALK_SPEED_M_S,
                'jump_speed_m_s': JUMP_SPEED_M_S},
            'initial': initial, 'steps': steps,
            'limitations': ['missing floor cells remain unknown and block the player footprint',
                'only repeated observed DA3 voxels are collision obstacles',
                'no unobserved walls, doors, ceilings, or room boundaries are inferred',
                'authenticate scene lineage with da3_scene_builder.check before treating this replay as DA3-verified']}


def initial_state(geometry, actions_doc, *, eye_height_m=EYE_HEIGHT_M):
    """Create the exact initial state used by :func:`replay` for online stepping."""
    if not math.isfinite(eye_height_m) or not 0 < eye_height_m < geometry.height:
        raise ValueError('invalid eye height')
    if actions_doc.get('initial_position_grid_m') is None:
        u, v = _first_supported(geometry)
    else:
        start = actions_doc['initial_position_grid_m']
        if (not isinstance(start, list) or len(start) != 2 or
                any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in start)):
            raise ValueError('initial_position_grid_m must be a finite [u, v] pair')
        u, v = map(float, start)
        if not geometry.can_occupy(u, 0.0, v):
            raise ValueError('initial player footprint is unsupported or obstructed')
    return {'grid_position_m': [u, 0.0, v], 'position_m': geometry.world_position(u, 0.0, v),
            'velocity_y_m_s': 0.0, 'yaw_deg': 0.0, 'pitch_deg': 0.0,
            'grounded': True, 'upright': True, 'camera_up': list(UP),
            'eye_height_m': float(eye_height_m)}


def advance(geometry, state, action, index, *, eye_height_m=EYE_HEIGHT_M):
    """Apply one validated action using deterministic observed-grid physics."""
    if not isinstance(action, dict):
        raise ValueError(f'action {index} must be an object')
    dt = action.get('dt_s')
    move = action.get('move', {})
    look = action.get('look_delta_deg', [0, 0])
    if (not isinstance(dt, (int, float)) or isinstance(dt, bool) or
            not math.isfinite(dt) or not 0 < dt <= 0.25):
        raise ValueError(f'action {index} dt_s must be in (0, 0.25]')
    if not isinstance(move, dict) or not isinstance(look, list) or len(look) != 2:
        raise ValueError(f'action {index} has invalid movement or look fields')
    right, forward = float(move.get('right', 0)), float(move.get('forward', 0))
    yaw_delta, pitch_delta = map(float, look)
    if not all(math.isfinite(x) for x in (right, forward, yaw_delta, pitch_delta)):
        raise ValueError(f'action {index} has nonfinite movement or look values')
    length = math.hypot(right, forward)
    if length > 1:
        right, forward = right / length, forward / length
    yaw = (state['yaw_deg'] + yaw_delta) % 360
    pitch = max(-89.0, min(89.0, state['pitch_deg'] + pitch_delta))
    du, dv = _rotate_local(right, forward, yaw)
    distance = WALK_SPEED_M_S * dt
    count = max(1, math.ceil(distance / max(geometry.radius * 0.35, 0.02)))
    u, foot, v = state['grid_position_m']
    contacts = []
    for _ in range(count):
        nu, nv = u + du * distance / count, v + dv * distance / count
        if geometry.can_occupy(nu, foot, nv):
            u, v = nu, nv
            continue
        obstacle = geometry.obstacle_contact(nu, foot, nv)
        if obstacle is not None:
            contacts.append({'type': 'observed_obstacle', 'voxel': list(obstacle)})
        elif not geometry.supported(nu, nv):
            contacts.append({'type': 'unknown_or_unsupported_floor'})
        # Axis-separated conservative slide; never cross unsupported cells.
        if geometry.can_occupy(nu, foot, v):
            u = nu
        if geometry.can_occupy(u, foot, nv):
            v = nv

    velocity = float(state['velocity_y_m_s'])
    was_grounded = abs(foot) <= EPS and velocity <= EPS and geometry.supported(u, v)
    if action.get('jump') is True and was_grounded:
        velocity = JUMP_SPEED_M_S
    velocity -= GRAVITY_M_S2 * dt
    next_foot = foot + velocity * dt
    if next_foot <= 0 and velocity <= 0:
        next_foot, velocity = 0.0, 0.0
    elif next_foot > 0:
        # Reject upward motion into observed voxel tops/sides; unknown space
        # has no collision claim, while floor support remains required.
        hit = geometry.obstacle_contact(u, next_foot, v)
        if hit is not None:
            next_foot, velocity = foot, 0.0
            contacts.append({'type': 'observed_obstacle', 'voxel': list(hit)})
    foot = next_foot
    grounded = abs(foot) <= EPS and geometry.supported(u, v)
    if grounded:
        contacts.append({'type': 'floor', 'event': 'supported'})
    state = {'grid_position_m': [round(u, 7), round(foot, 7), round(v, 7)],
             'position_m': geometry.world_position(u, foot, v),
             'velocity_y_m_s': round(velocity, 7), 'yaw_deg': round(yaw, 7),
             'pitch_deg': round(pitch, 7), 'grounded': grounded,
             'upright': True, 'camera_up': list(UP), 'eye_height_m': float(eye_height_m),
             'contacts': contacts}
    return {'index': index, 'action': action, 'player': dict(state),
            'support': geometry.supported(u, v),
            'obstacle': geometry.obstacle_contact(u, foot, v)}

def run(scene_path, actions_path, output):
    scene_path, actions_path, output = map(lambda p: Path(p).resolve(),
                                           (scene_path, actions_path, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    scene_run_path, scene_run_hash, scene_run = _verified_scene_run(scene_path)
    scene = json.loads(scene_path.read_text())
    actions = json.loads(actions_path.read_text())
    artifact = replay(scene, actions)
    output.mkdir(parents=True, exist_ok=True)
    artifact.update(scene_path=str(scene_path), scene_sha256=sha(scene_path),
                    actions_path=str(actions_path), actions_sha256=sha(actions_path),
                    scene_builder_run_path=str(scene_run_path),
                    scene_builder_run_sha256=scene_run_hash,
                    scene_builder_schema=scene_run['schema'])
    (output / 'replay.json').write_text(json.dumps(artifact, sort_keys=True, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps({'schema': SCHEMA,
        'outputs_sha256': {'replay.json': sha(output / 'replay.json')}},
        sort_keys=True, indent=2) + '\n')
    return artifact


def check(output):
    output = Path(output).resolve()
    actual_files = {p.name for p in output.iterdir() if p.is_file()}
    if (actual_files != {'replay.json', 'manifest.json'} or
            any(p.is_symlink() or not p.is_file() for p in output.iterdir())):
        return {'schema': CHECK_SCHEMA, 'passed': False,
                'checks': {'output_inventory': False}}
    record = json.loads((output / 'replay.json').read_text())
    manifest = json.loads((output / 'manifest.json').read_text())
    scene_path, actions_path = Path(record.get('scene_path', '')), Path(record.get('actions_path', ''))
    checks = {'schema': record.get('schema') == SCHEMA == manifest.get('schema'),
              'output_hash': (manifest.get('outputs_sha256') ==
                              {'replay.json': sha(output / 'replay.json')}),
              'scene_hash': scene_path.is_file() and sha(scene_path) == record.get('scene_sha256'),
              'actions_hash': actions_path.is_file() and sha(actions_path) == record.get('actions_sha256'),
              'scene_builder_lineage': False,
              'deterministic_replay': False}
    try:
        run_path, run_hash, scene_run = _verified_scene_run(scene_path)
        checks['scene_builder_lineage'] = (
            str(run_path) == record.get('scene_builder_run_path') and
            run_hash == record.get('scene_builder_run_sha256') and
            scene_run.get('schema') == record.get('scene_builder_schema'))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
        checks['scene_builder_lineage'] = False
    if checks['scene_hash'] and checks['actions_hash']:
        expected = replay(json.loads(scene_path.read_text()), json.loads(actions_path.read_text()))
        expected.update(scene_path=str(scene_path), scene_sha256=sha(scene_path),
                        actions_path=str(actions_path), actions_sha256=sha(actions_path),
                        scene_builder_run_path=record.get('scene_builder_run_path'),
                        scene_builder_run_sha256=record.get('scene_builder_run_sha256'),
                        scene_builder_schema=record.get('scene_builder_schema'))
        checks['deterministic_replay'] = record == expected
    return {'schema': CHECK_SCHEMA, 'passed': all(checks.values()), 'checks': checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_cmd = sub.add_parser('run')
    run_cmd.add_argument('scene', type=Path)
    run_cmd.add_argument('actions', type=Path)
    run_cmd.add_argument('output', type=Path)
    check_cmd = sub.add_parser('check')
    check_cmd.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.scene, args.actions, args.output) if args.command == 'run' else check(args.output)
    print(json.dumps(result, sort_keys=True))
    if args.command == 'check' and not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
