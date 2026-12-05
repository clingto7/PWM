"""Deterministic RGB ray renderer for authenticated DA3 grid replays.

Only observed floor cells and static occupancy voxels are drawn. A ray that
misses those artifacts stays unknown; this renderer never closes a room.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from . import da3_first_person, da3_scene_builder
except ImportError:  # unittest discovery with -s experiments/indoor_static
    import da3_first_person
    import da3_scene_builder

SCHEMA = 'pwm.da3-grid-rgb-proxy.v1'
CHECK_SCHEMA = 'pwm.da3-grid-rgb-proxy-check.v1'
DEFAULT_SIZE = (160, 120)
DEFAULT_HFOV_DEGREES = 90.0
FAR_M = 30.0
UNKNOWN_RGB = (38, 42, 48)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GridRenderer:
    """Cast camera rays through the scene builder's observed x/z grid."""
    def __init__(self, scene, size=DEFAULT_SIZE, hfov_degrees=DEFAULT_HFOV_DEGREES):
        self.geometry = da3_first_person.DA3GridGeometry(scene)
        self.width, self.height = map(int, size)
        self.hfov = float(hfov_degrees)
        if self.width < 1 or self.height < 1 or not 1 < self.hfov < 179:
            raise ValueError('invalid proxy dimensions or horizontal FOV')
        self.cell = self.geometry.cell
        self.floor = self.geometry.floor
        self.obstacle_index = self.geometry.obstacle_index
        self.unknown = UNKNOWN_RGB
        self.fx = self.width / (2 * math.tan(math.radians(self.hfov) / 2))

    def _cast(self, u, v, eye_h, du, dv, dh):
        """Return the first measured surface hit along a normalized local ray."""
        cell = self.cell
        i, j = math.floor(u / cell), math.floor(v / cell)
        sx = 1 if du > 1e-12 else (-1 if du < -1e-12 else 0)
        sz = 1 if dv > 1e-12 else (-1 if dv < -1e-12 else 0)
        inf = float('inf')
        delta_u = abs(cell / du) if sx else inf
        delta_v = abs(cell / dv) if sz else inf
        next_u = ((i + (1 if sx > 0 else 0)) * cell - u) / du if sx else inf
        next_v = ((j + (1 if sz > 0 else 0)) * cell - v) / dv if sz else inf
        t = 0.0
        while t <= FAR_M:
            old_u, old_v = next_u, next_v
            end = min(old_u, old_v, FAR_M)
            hits = []
            # Vertical voxel faces are real only where the DA3 builder recorded
            # repeated samples. Test each occupied height in this traversed cell.
            for h in self.obstacle_index.get((i, j), ()):
                low, high = h * cell, (h + 1) * cell
                if abs(dh) <= 1e-12:
                    hit_t = t if low <= eye_h <= high else inf
                else:
                    a, b = (low - eye_h) / dh, (high - eye_h) / dh
                    hit_t = max(t, min(a, b))
                    if hit_t > min(end, max(a, b)) + 1e-10:
                        hit_t = inf
                if t - 1e-10 <= hit_t <= end + 1e-10 and hit_t > 1e-5:
                    shade = 0.78 + 0.06 * ((abs(i * 17 + j * 31 + h * 13) % 4) / 3)
                    hits.append((hit_t, tuple(int(c * shade) for c in (168, 174, 181))))
            # The floor is present only for cells explicitly observed by DA3.
            if (i, j) in self.floor and dh < -1e-12:
                floor_t = -eye_h / dh
                if t - 1e-10 <= floor_t <= end + 1e-10 and floor_t > 1e-5:
                    shade = 0.78 + 0.18 * ((abs(i * 23 + j * 41) % 7) / 6)
                    hits.append((floor_t, tuple(int(c * shade) for c in (132, 136, 140))))
            if hits:
                return min(hits, key=lambda hit: hit[0])[1]
            if end >= FAR_M:
                break
            if old_u <= end + 1e-12 and sx:
                i += sx
                next_u += delta_u
            if old_v <= end + 1e-12 and sz:
                j += sz
                next_v += delta_v
            t = end
        return self.unknown

    def render(self, player):
        width, height = self.width, self.height
        yaw = math.radians(float(player['yaw_deg']))
        pitch = math.radians(float(player['pitch_deg']))
        u, foot, v = map(float, player['grid_position_m'])
        eye_h = foot + float(player['eye_height_m'])
        # Local grid frame matches da3_first_person: right, normal-up, forward.
        right, forward = self.geometry.axis_u, self.geometry.axis_v
        up = self.geometry.normal
        c, s = math.cos(yaw), math.sin(yaw)
        # Match da3_first_person._rotate_local: positive yaw turns forward
        # toward +u, and camera-right turns toward -v.
        yaw_right = tuple(right[k] * c - forward[k] * s for k in range(3))
        yaw_forward = tuple(forward[k] * c + right[k] * s for k in range(3))
        cp, sp = math.cos(pitch), math.sin(pitch)
        pitched_forward = tuple(yaw_forward[k] * cp + up[k] * sp for k in range(3))
        pitched_up = tuple(up[k] * cp - yaw_forward[k] * sp for k in range(3))
        # Transform camera origin/direction to the scene's floor-grid coordinates.
        origin = (u, v, eye_h)
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        for py in range(height):
            ny = (height / 2 - (py + 0.5)) / self.fx
            for px in range(width):
                nx = ((px + 0.5) - width / 2) / self.fx
                ray = tuple(pitched_forward[k] + nx * yaw_right[k] + ny * pitched_up[k]
                            for k in range(3))
                length = math.sqrt(sum(x * x for x in ray))
                ray = tuple(x / length for x in ray)
                local = (sum(ray[k] * self.geometry.axis_u[k] for k in range(3)),
                         sum(ray[k] * self.geometry.axis_v[k] for k in range(3)),
                         sum(ray[k] * self.geometry.normal[k] for k in range(3)))
                pixels[py, px] = self._cast(*origin, *local)
        return Image.fromarray(pixels)


def _verified_inputs(scene_run, replay_run):
    scene_run, replay_run = Path(scene_run).resolve(), Path(replay_run).resolve()
    da3_scene_builder.check(scene_run)
    replay_check = da3_first_person.check(replay_run)
    if not replay_check.get('passed'):
        raise ValueError('DA3 first-person replay check failed')
    scene_path = scene_run / 'scene.json'
    replay_path = replay_run / 'replay.json'
    replay = json.loads(replay_path.read_text())
    if Path(replay.get('scene_path', '')).resolve() != scene_path:
        raise ValueError('first-person replay references a different DA3 scene')
    if replay.get('scene_sha256') != sha(scene_path):
        raise ValueError('replay scene hash does not match verified DA3 scene')
    return scene_run, replay_run, scene_path, replay_path, json.loads(scene_path.read_text()), replay


def _frames(replay, renderer):
    rows = []
    elapsed = 0.0
    for step in replay['steps']:
        elapsed += float(step['action']['dt_s'])
        player = step['player']
        image = renderer.render(player)
        rows.append((step['index'], round(elapsed, 9), player, image))
    return rows


def run(scene_run, replay_run, output, *, size=DEFAULT_SIZE,
        hfov_degrees=DEFAULT_HFOV_DEGREES):
    scene_run, replay_run, scene_path, replay_path, scene, replay = _verified_inputs(scene_run, replay_run)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    renderer = GridRenderer(scene, size, hfov_degrees)
    rows = _frames(replay, renderer)
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, timestamp, player, image in rows:
        name = f'{index:05d}.png'
        path = output / name
        image.save(path, format='PNG', optimize=False)
        frames.append({'index': index, 'time_seconds': timestamp,
                       'yaw_deg': player['yaw_deg'], 'pitch_deg': player['pitch_deg'],
                       'eye_height_m': player['eye_height_m'], 'file': name,
                       'sha256': sha(path)})
    record = {'schema': SCHEMA, 'status': 'complete',
              'scene_run_dir': str(scene_run), 'replay_run_dir': str(replay_run),
              'scene_sha256': sha(scene_path), 'scene_run_sha256': sha(scene_run / 'run.json'),
              'replay_sha256': sha(replay_path), 'replay_actions_sha256': replay['actions_sha256'],
              'camera': {'width': renderer.width, 'height': renderer.height,
                         'horizontal_fov_degrees': renderer.hfov, 'far_m': FAR_M,
                         'unknown_rgb': list(UNKNOWN_RGB)},
              'frames': frames,
              'limitations': ['only observed DA3 floor cells and static voxels are rendered',
                              'unobserved regions remain the unknown background color',
                              'neutral proxy colors do not reconstruct RGB appearance or textures',
                              'this proxy does not establish video-model acceptance']}
    (output / 'render.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    inventory = {str(path.relative_to(output)): sha(path)
                 for path in sorted(output.rglob('*')) if path.is_file()}
    (output / 'manifest.json').write_text(json.dumps({'schema': SCHEMA,
        'outputs_sha256': inventory}, sort_keys=True, indent=2) + '\n')
    return record


def check(output):
    output = Path(output).resolve()
    try:
        files = {str(path.relative_to(output)) for path in output.rglob('*') if path.is_file()}
        directories = {str(path.relative_to(output)) for path in output.rglob('*') if path.is_dir()}
        symlinks = any(path.is_symlink() for path in output.rglob('*'))
        record = json.loads((output / 'render.json').read_text())
        manifest = json.loads((output / 'manifest.json').read_text())
        expected_files = {'render.json', 'manifest.json'} | {
            f"{frame['index']:05d}.png" for frame in record.get('frames', [])}
        checks = {'schema': record.get('schema') == SCHEMA == manifest.get('schema'),
                  'output_inventory': files == expected_files and not directories and not symlinks,
                  'output_hashes': False, 'verified_scene_stage': False,
                  'verified_replay_stage': False, 'deterministic_frames': False}
        hashes = manifest.get('outputs_sha256', {})
        checks['output_hashes'] = (set(hashes) == expected_files - {'manifest.json'} and
            all((output / name).is_file() and sha(output / name) == digest
                for name, digest in hashes.items()))
        scene_run, replay_run = Path(record['scene_run_dir']), Path(record['replay_run_dir'])
        try:
            scene_run2, replay_run2, scene_path, replay_path, scene, replay = _verified_inputs(scene_run, replay_run)
            checks['verified_scene_stage'] = (record.get('scene_sha256') == sha(scene_path) and
                record.get('scene_run_sha256') == sha(scene_run / 'run.json'))
            checks['verified_replay_stage'] = (record.get('replay_sha256') == sha(replay_path) and
                record.get('replay_actions_sha256') == replay.get('actions_sha256'))
            camera = record['camera']
            renderer = GridRenderer(scene, (camera['width'], camera['height']),
                                     camera['horizontal_fov_degrees'])
            rows = _frames(replay, renderer)
            expected = [{'index': index, 'time_seconds': timestamp,
                         'yaw_deg': player['yaw_deg'], 'pitch_deg': player['pitch_deg'],
                         'eye_height_m': player['eye_height_m'], 'file': f'{index:05d}.png',
                         'sha256': hashlib.sha256(image.tobytes()).hexdigest()}
                        for index, timestamp, player, image in rows]
            actual = record.get('frames', [])
            ok = len(actual) == len(expected)
            for row, image in zip(expected, (item[3] for item in rows)):
                with Image.open(output / row['file']) as saved:
                    saved_rgb = saved.convert('RGB')
                    row['sha256'] = sha(output / row['file'])
                    ok = ok and np.array_equal(np.asarray(saved_rgb), np.asarray(image))
            checks['deterministic_frames'] = ok and actual == expected
        except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError):
            pass
        return {'schema': CHECK_SCHEMA, 'passed': all(checks.values()), 'checks': checks}
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return {'schema': CHECK_SCHEMA, 'passed': False, 'checks': {'output_inventory': False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    render_cmd = sub.add_parser('run')
    render_cmd.add_argument('scene_run', type=Path)
    render_cmd.add_argument('replay_run', type=Path)
    render_cmd.add_argument('output', type=Path)
    render_cmd.add_argument('--width', type=int, default=DEFAULT_SIZE[0])
    render_cmd.add_argument('--height', type=int, default=DEFAULT_SIZE[1])
    render_cmd.add_argument('--hfov-degrees', type=float, default=DEFAULT_HFOV_DEGREES)
    check_cmd = sub.add_parser('check')
    check_cmd.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        result = run(args.scene_run, args.replay_run, args.output,
                     size=(args.width, args.height), hfov_degrees=args.hfov_degrees)
        print(json.dumps({'status': result['status'], 'frames': len(result['frames'])}))
    else:
        result = check(args.output)
        print(json.dumps(result, sort_keys=True))
        if not result['passed']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
