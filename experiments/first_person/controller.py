"""Engine-neutral first-person kinematic capsule controller and RGB replay.

Coordinate convention is +x right, +y up, +z forward. Geometry is supplied by
the caller; this module never invents or extends reconstructed scene geometry.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


SCHEMA = 'pwm.first-person-replay.v1'
CHECK_SCHEMA = 'pwm.first-person-check.v1'
PLAYER = {'shape': 'upright_capsule', 'radius_m': 0.18, 'height_m': 1.7,
          'eye_height_m': 1.6, 'gravity_m_s2': 9.81, 'walk_speed_m_s': 3.0,
          'jump_speed_m_s': 4.5}
DEFAULT_PARAMS = {**PLAYER, 'floor_polygon_xz_m': None}
CONTACT_EPS = 1e-6


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(poly, x, z):
    inside = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and x < (x2 - x1) * (z - z1) / (z2 - z1) + x1:
            inside = not inside
    return inside


def _segment_distance(x, z, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((x-a[0])*dx + (z-a[1])*dz) / max(dx*dx+dz*dz, 1e-12)))
    return math.hypot(x-a[0]-t*dx, z-a[1]-t*dz)


class SceneGeometry:
    """Minimal caller-provided geometry adapter, compatible with #32 scene JSON."""
    def __init__(self, floor_polygon, wall_segments, trusted_polygon=None,
                 floor_y=0.0, capsule_radius=PLAYER['radius_m']):
        self.floor = floor_polygon
        self.walls = wall_segments
        self.trusted = trusted_polygon if trusted_polygon is not None else floor_polygon
        self.floor_y = float(floor_y)
        self.radius = float(capsule_radius)

    @classmethod
    def from_scene(cls, scene):
        collision = scene['static_collision']
        # #32 does not store a separate floor polygon: its RGB-supported trusted
        # extent is the only supported floor patch and collision footprint.
        floor = collision.get('floor_polygon_xz_m', scene['trusted_extent']['polygon_xz_m'])
        radius = scene.get('player_prior', {}).get('radius_m', PLAYER['radius_m'])
        return cls(floor, collision['wall_segments_m'],
                   scene['trusted_extent']['polygon_xz_m'], collision['floor_y_m'],
                   radius)

    def contact(self, x, foot_y, z):
        floor = _inside(self.floor, x, z) and foot_y <= self.floor_y + CONTACT_EPS
        walls = [i for i, (a, b) in enumerate(self.walls)
                 if _segment_distance(x, z, a, b) <= self.radius + CONTACT_EPS]
        boundary = (not _inside(self.trusted, x, z) or any(
            _segment_distance(x, z, a, b) < self.radius - CONTACT_EPS
            for a, b in zip(self.trusted, self.trusted[1:] + self.trusted[:1])))
        return {'floor': floor, 'wall_segment_indices': walls,
                'trusted_boundary': boundary}

    def can_occupy(self, x, z):
        if not _inside(self.trusted, x, z) or not _inside(self.floor, x, z):
            return False
        if any(_segment_distance(x, z, a, b) < self.radius - CONTACT_EPS
               for a, b in zip(self.trusted, self.trusted[1:] + self.trusted[:1])):
            return False
        return not any(_segment_distance(x, z, a, b) <= self.radius
                       for a, b in self.walls)


def _rotate_local(forward, right, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return right*c + forward*s, forward*c - right*s


def step(geometry, state, action, dt, params=None):
    """Advance semantic actions; look deltas are degrees per step."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    move = action.get('move', {})
    right, forward = float(move.get('right', 0)), float(move.get('forward', 0))
    length = math.hypot(right, forward)
    if length > 1:
        right, forward = right/length, forward/length
    params = {**PLAYER, **(params or {})}
    yaw = (state['yaw_deg'] + float(action.get('look_delta_deg', [0, 0])[0])) % 360
    pitch = max(-89.0, min(89.0, state['pitch_deg'] + float(action.get('look_delta_deg', [0, 0])[1])))
    wx, wz = _rotate_local(forward, right, math.radians(yaw))
    distance = params['walk_speed_m_s'] * dt
    x, foot_y, z = state['position_m']
    # Substep motion to prevent tunnelling through thin walls and boundary edges.
    travel = math.hypot(wx, wz) * distance
    count = max(1, math.ceil(travel / max(geometry.radius * 0.35, 0.02)))
    contacts = []
    for _ in range(count):
        nx, nz = x + wx * distance/count, z + wz * distance/count
        if geometry.can_occupy(nx, nz):
            x, z = nx, nz
        else:
            c = geometry.contact(nx, foot_y, nz)
            old_x, old_z = x, z
            if c['wall_segment_indices']:
                contacts.append({'type': 'wall', 'segments': c['wall_segment_indices']})
            elif c['trusted_boundary']:
                contacts.append({'type': 'trusted_boundary'})
            # Resolve axes separately to allow sliding along walls.
            if geometry.can_occupy(nx, z):
                x = nx
            if geometry.can_occupy(x, nz):
                z = nz
            # A corner can block each axis probe independently although the
            # original diagonal did not touch a wall. Record the actual cause.
            if x == old_x and z == old_z and not c['wall_segment_indices'] and not c['trusted_boundary']:
                contacts.append({'type': 'wall_or_geometry_contact'})
    vy = float(state['velocity_y_m_s'])
    # Recompute support from the supplied geometry. A stale caller flag must
    # never grant another jump while the player is airborne.
    was_grounded = (geometry.contact(x, foot_y, z)['floor']
                    and abs(foot_y - geometry.floor_y) <= CONTACT_EPS
                    and vy <= 0)
    if action.get('jump') and was_grounded:
        vy = params['jump_speed_m_s']
    vy -= params['gravity_m_s2'] * dt
    foot_y += vy * dt
    if foot_y <= geometry.floor_y and _inside(geometry.floor, x, z) and vy <= 0:
        foot_y, vy = geometry.floor_y, 0.0
        if not was_grounded:
            contacts.append({'type': 'floor', 'event': 'landed'})
    contact = geometry.contact(x, foot_y, z)
    grounded = contact['floor']
    # Persist support contact each step, including the initial settled state.
    if grounded and not any(item['type'] == 'floor' for item in contacts):
        contacts.append({'type': 'floor', 'event': 'supported'})
    return {'position_m': [round(x, 7), round(foot_y, 7), round(z, 7)],
            'velocity_y_m_s': round(vy, 7), 'yaw_deg': round(yaw, 7),
            'pitch_deg': round(pitch, 7), 'grounded': grounded,
            'upright': True, 'eye_height_m': state.get('eye_height_m', params['eye_height_m']),
            'contacts': contacts}


def _render(scene, state, size=(160, 120)):
    width, height = size
    camera = scene['camera']
    img = Image.new('RGB', size, (38, 42, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, height//2, width, height), fill=tuple(scene['visual_geometry']['floor_rgb']))
    fx = width / (2 * math.tan(math.radians(camera['fov_degrees']) / 2))
    x0, _, z0 = state['position_m']
    yaw, pitch = math.radians(state['yaw_deg']), math.radians(state['pitch_deg'])
    # Render scene-derived wall segment proxies under current camera orientation.
    walls = scene['static_collision']['wall_segments_m']
    wall_color = tuple(scene['visual_geometry']['wall_rgb'])
    camera_y = state['position_m'][1] + state['eye_height_m']
    def project(x, y, z):
        dx, dz = x-x0, z-z0
        forward = dx*math.sin(yaw) + dz*math.cos(yaw)
        side = dx*math.cos(yaw) - dz*math.sin(yaw)
        depth = forward*math.cos(pitch) + (y-camera_y)*math.sin(pitch)
        vertical = (y-camera_y)*math.cos(pitch) - forward*math.sin(pitch)
        if depth <= 0.04:
            return None
        return (width/2 + fx*side/depth, height/2 - fx*vertical/depth)
    floor = scene['static_collision']['floor_y_m']
    top = floor + scene['visual_geometry']['wall_height_m']
    for a, b in walls:
        points = [project(a[0], floor, a[1]), project(b[0], floor, b[1]),
                  project(b[0], top, b[1]), project(a[0], top, a[1])]
        if all(points):
            draw.polygon(points, fill=wall_color)
    return img


def _simulate(scene, actions_doc):
    actions = actions_doc.get('actions') if isinstance(actions_doc, dict) else None
    if not isinstance(actions, list) or not actions:
        raise ValueError('action script must contain a nonempty actions list')
    geometry = SceneGeometry.from_scene(scene)
    params = {**PLAYER,
              'radius_m': geometry.radius,
              'gravity_m_s2': scene.get('player_prior', {}).get('gravity_m_s2', PLAYER['gravity_m_s2']),
              'eye_height_m': scene['scale_prior']['player_eye_height_m']}
    start = actions_doc.get('initial_position_m')
    if start is None:
        start = next(([0.0, geometry.floor_y, z] for z in np.arange(0.35, 1.001, 0.05)
                      if geometry.can_occupy(0, z)), None)
    if (start is None or len(start) != 3
            or not all(math.isfinite(float(value)) for value in start)
            or abs(float(start[1]) - geometry.floor_y) > CONTACT_EPS
            or not geometry.can_occupy(float(start[0]), float(start[2]))):
        raise ValueError('no supported initial player position in inferred trusted geometry')
    state = {'position_m': list(map(float, start)), 'velocity_y_m_s': 0.0,
             'yaw_deg': float(scene['camera'].get('yaw_deg', 0)),
             'pitch_deg': float(scene['camera'].get('pitch_deg', 0)),
             'grounded': True, 'upright': True, 'eye_height_m': float(scene['scale_prior']['player_eye_height_m'])}
    initial = dict(state)
    frames = []
    for index, record in enumerate(actions):
        if not isinstance(record, dict) or not isinstance(record.get('dt_s'), (int, float)):
            raise ValueError(f'action {index} must include dt_s')
        state = step(geometry, state, record, float(record['dt_s']), params)
        contacts = geometry.contact(state['position_m'][0], state['position_m'][1], state['position_m'][2])
        img = _render(scene, state, (scene['camera']['image_width'], scene['camera']['image_height']))
        frames.append({'index': index, 'action': record, 'player': state,
                       'contact': contacts, 'rgb_sha256': hashlib.sha256(img.tobytes()).hexdigest(),
                       '_rgb': img})
    return initial, frames, params


def _artifact(scene_path, actions_path, scene, actions_doc):
    initial, frames, params = _simulate(scene, actions_doc)
    return {'schema': SCHEMA, 'implementation': 'capsule-semantic-v1',
            'scene_path': str(scene_path), 'scene_sha256': _sha(scene_path),
            'actions_path': str(actions_path), 'actions_sha256': _sha(actions_path),
            'player': params, 'initial': initial,
            'steps': [{k: v for k, v in frame.items() if not k.startswith('_')} for frame in frames],
            'correspondence': 'step index binds action, player state, contact state, and RGB image/hash'}, frames


def run(scene_path, actions_path, output):
    scene_path, actions_path, output = map(lambda p: Path(p).resolve(), (scene_path, actions_path, output))
    scene = json.loads(scene_path.read_text())
    actions_doc = json.loads(actions_path.read_text())
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    artifact, frames = _artifact(scene_path, actions_path, scene, actions_doc)
    output.mkdir(parents=True, exist_ok=True)
    (output/'proxy').mkdir()
    for frame in frames:
        frame['_rgb'].save(output/'proxy'/f"{frame['index']:05d}.png")
    (output/'replay.json').write_text(json.dumps(artifact, sort_keys=True, indent=2)+'\n')
    output_hashes = {str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'manifest.json').write_text(json.dumps({'schema': SCHEMA, 'outputs_sha256': output_hashes}, sort_keys=True, indent=2)+'\n')
    return artifact


def check(output):
    """Read-only external verification: hash, rerun, compare every correspondence."""
    output = Path(output).resolve()
    manifest = json.loads((output/'manifest.json').read_text())
    artifact = json.loads((output/'replay.json').read_text())
    checks = {'schema': artifact.get('schema') == SCHEMA == manifest.get('schema'),
              'output_hashes': False, 'scene_hash': False, 'actions_hash': False,
              'deterministic_replay': False, 'rgb_correspondence': False,
              'contact_correspondence': False}
    hashes = manifest.get('outputs_sha256', {})
    files = {str(p.relative_to(output)) for p in output.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    steps = artifact.get('steps', [])
    expected_files = ({'replay.json'} | {f'proxy/{index:05d}.png' for index in range(len(steps))}
                      if isinstance(steps, list) else set())
    checks['output_hashes'] = (isinstance(hashes, dict) and files == expected_files
                                and set(hashes) == expected_files
                                and all((output/name).is_file() and not (output/name).is_symlink()
                                        and _sha(output/name) == digest
                                        for name, digest in hashes.items()))
    scene_path, actions_path = Path(artifact.get('scene_path','')), Path(artifact.get('actions_path',''))
    if scene_path.is_file(): checks['scene_hash'] = _sha(scene_path) == artifact.get('scene_sha256')
    if actions_path.is_file(): checks['actions_hash'] = _sha(actions_path) == artifact.get('actions_sha256')
    if checks['scene_hash'] and checks['actions_hash']:
        scene = json.loads(scene_path.read_text())
        actions_doc = json.loads(actions_path.read_text())
        expected, frames = _artifact(scene_path.resolve(), actions_path.resolve(), scene, actions_doc)
        checks['deterministic_replay'] = artifact == expected
        expected_steps = expected['steps']
        actual_steps = artifact.get('steps', [])
        checks['contact_correspondence'] = len(actual_steps) == len(expected_steps) and all(a.get('contact') == b.get('contact') and a.get('player') == b.get('player') for a,b in zip(actual_steps, expected_steps))
        rgb_ok = len(actual_steps) == len(expected_steps)
        for index, frame in enumerate(actual_steps):
            path = output/'proxy'/f'{index:05d}.png'
            if not path.is_file(): rgb_ok = False; break
            with Image.open(path) as image:
                rgb_ok = rgb_ok and hashlib.sha256(np.asarray(image).tobytes()).hexdigest() == frame.get('rgb_sha256') and np.array_equal(np.asarray(image), np.asarray(_render(scene, frame['player'], image.size)))
        checks['rgb_correspondence'] = rgb_ok
    return {'schema': CHECK_SCHEMA, 'passed': all(checks.values()), 'checks': checks,
            'limitation': 'replay is bounded by the supplied inferred trusted extent; it cannot establish a doorway absent from that geometry'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_cmd = sub.add_parser('run'); run_cmd.add_argument('scene', type=Path); run_cmd.add_argument('actions', type=Path); run_cmd.add_argument('output', type=Path)
    check_cmd = sub.add_parser('check'); check_cmd.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        result = run(args.scene, args.actions, args.output); print(json.dumps({'status':'complete','steps':len(result['steps'])}))
    else:
        result = check(args.output); print(json.dumps(result, sort_keys=True)); raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__': main()
