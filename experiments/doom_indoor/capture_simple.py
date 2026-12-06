"""One-room ViZDoom capture for human review before reconstruction."""

import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import vizdoom as vzd

from capture import digest, write_json


SEED = 31031
SIZE = 512
START = (80, 80)
PROP = (256, 256)
FPS = 35
BUTTONS = [vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD,
           vzd.Button.MOVE_LEFT, vzd.Button.MOVE_RIGHT,
           vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT]


def wad_bytes():
    # One sector, four physical walls, one barrel. Wall textures differ so
    # adjacent views have landmarks without adding corridors or extra rooms.
    vertices = [(0, 0), (SIZE, 0), (SIZE, SIZE), (0, SIZE)]
    textures = ["STARTAN3", "STONE2", "BIGBRIK1", "METAL1"]
    lines = ['namespace = "ZDoom";']
    lines += [f'vertex {{ x = {x}; y = {y}; }}' for x, y in vertices]
    for i, texture in enumerate(textures):
        # Reverse the CCW boundary: the front side is on the room interior.
        lines.append(f'linedef {{ v1 = {(i + 1) % 4}; v2 = {i}; sidefront = {i}; blocking = true; }}')
        lines.append(f'sidedef {{ sector = 0; texturemiddle = "{texture}"; }}')
    lines.append('sector { heightfloor = 0; heightceiling = 128; texturefloor = "FLOOR0_1"; textureceiling = "CEIL1_1"; lightlevel = 192; }')
    lines.append(f'thing {{ x = {START[0]}; y = {START[1]}; angle = 45; type = 1; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}')
    lines.append(f'thing {{ x = {PROP[0]}; y = {PROP[1]}; angle = 0; type = 2035; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}')
    textmap = '\n'.join(lines).encode()
    lumps = [(b'MAP01', b''), (b'TEXTMAP', textmap), (b'ENDMAP', b'')]
    data = bytearray(b'PWAD' + struct.pack('<II', len(lumps), 0))
    directory = bytearray()
    for name, content in lumps:
        directory += struct.pack('<II8s', len(data), len(content), name.ljust(8, b'\0'))
        data += content
    struct.pack_into('<I', data, 8, len(data))
    return bytes(data + directory)


def make_game(wad, visible=False):
    game = vzd.DoomGame()
    game.set_doom_game_path(str(Path(vzd.__file__).parent / 'freedoom2.wad'))
    game.set_doom_scenario_path(str(wad))
    game.set_doom_map('map01')
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_window_visible(visible)
    game.set_sound_enabled(False)
    game.set_render_weapon(False)
    game.set_episode_timeout(35 * 3600 if visible else 5000)
    if visible:
        game.set_mode(vzd.Mode.SPECTATOR)
    for button in BUTTONS:
        game.add_available_button(button)
    return game


def script_capture(game, actions):
    game.set_seed(SEED)
    game.new_episode()
    frames, trace = [], []
    for index in range(len(actions) + 1):
        if index:
            button = actions[index - 1]
            game.make_action([int(button == b) for b in BUTTONS], 1)
        state = game.get_state()
        if state is None:
            raise RuntimeError(f'episode ended at step {index}')
        tic = int(game.get_episode_time())
        frames.append((tic, state.screen_buffer.tobytes()))
        trace.append({'tic': tic,
                      'camera_x': game.get_game_variable(vzd.GameVariable.CAMERA_POSITION_X),
                      'camera_y': game.get_game_variable(vzd.GameVariable.CAMERA_POSITION_Y),
                      'camera_z': game.get_game_variable(vzd.GameVariable.CAMERA_POSITION_Z),
                      'camera_angle': game.get_game_variable(vzd.GameVariable.CAMERA_ANGLE)})
    return frames, trace


def save_package(root, name, frames, trace, actions, indices, scene_hash):
    folder = root / 'observations' / name
    folder.mkdir(parents=True)
    records = []
    for i in indices:
        tic, pixels = frames[i]
        filename = f'{i:04d}.ppm'
        ppm = b'P6\n320 240\n255\n' + pixels
        (folder / filename).write_bytes(ppm)
        records.append({'file': filename, 'sha256': digest(ppm), 'tic': tic,
                        'time_seconds': tic / FPS})
    is_video = name == 'video'
    write_json(folder / 'manifest.json', {
        'schema': 'pwm.rgb-observation.v1', 'scene_version': scene_hash,
        'route': 'slow_survey' if is_video else 'near_barrel_approach' if name == 'single_near' else 'corner_turn',
        'seed': SEED,
        'camera': {'width': 320, 'height': 240, 'format': 'RGB24',
                   'fov_degrees': 90, 'pose': 'unknown'},
        'mode': 'sparse-multiview' if name == 'multi' else 'single-image' if name in ('single', 'single_near') else 'video',
        'actions': [{'button': b.name if b is not None else 'NO_OP', 'tics': 1}
                    for b in actions[:max(indices)]],
        'frames': records,
        'video': {'file': 'rgb.mkv', 'codec': 'ffv1', 'fps': FPS,
                  'frame_count': len(indices)} if is_video else None,
    })
    if is_video:
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-framerate', str(FPS), '-start_number', '0', '-i',
                        str(folder / '%04d.ppm'), '-c:v', 'ffv1', '-level', '3',
                        str(folder / 'rgb.mkv')], check=True)


def capture(root):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f'nonempty output directory: {root}')
    wad = root / 'diagnostics' / 'simple_room.wad'
    wad.parent.mkdir(parents=True, exist_ok=True)
    map_data = wad_bytes()
    wad.write_bytes(map_data)
    game = make_game(wad)
    old_cwd = Path.cwd()
    os.chdir(wad.parent)
    try:
        game.init()
        # The single image is taken from the starting corner. The multiview
        # camera first walks into the room, then turns in place for six views
        # roughly 60 degrees apart. Each view has a 90-degree horizontal FOV.
        single_frames, single_trace = script_capture(game, [])
        save_package(root.resolve(), 'single', single_frames, single_trace, [],
                     [0], digest(map_data))
        # A separate, reproducible close view. The action count is fixed in
        # advance and does not depend on engine object or geometry queries.
        near_actions = [vzd.Button.MOVE_FORWARD] * 38
        near_frames, near_trace = script_capture(game, near_actions)
        save_package(root.resolve(), 'single_near', near_frames, near_trace,
                     near_actions, [len(near_actions)], digest(map_data))
        preposition = [vzd.Button.MOVE_FORWARD] * 20 + [None] * 70
        panorama_actions = preposition + [vzd.Button.TURN_RIGHT] * 87
        panorama_frames, panorama_trace = script_capture(game, panorama_actions)
        panorama_indices = [len(preposition) + i for i in (0, 19, 36, 53, 70, 87)]
        save_package(root.resolve(), 'multi', panorama_frames, panorama_trace,
                     panorama_actions, panorama_indices, digest(map_data))

        # Camera motion is spread over time: no running or jumping. One
        # modest turn steers away from the prop before the camera gets close.
        forward = vzd.Button.MOVE_FORWARD
        right = vzd.Button.TURN_RIGHT
        def slowed_forward(count):
            return [item for _ in range(count) for item in (forward, None, None, None)]
        slow_actions = (slowed_forward(12) + [right] * 10 + [None] * 6 +
                        slowed_forward(8))
        video_frames, video_trace = script_capture(game, slow_actions)
        save_package(root.resolve(), 'video', video_frames, video_trace,
                     slow_actions, list(range(len(video_frames))), digest(map_data))
        write_json(root.resolve() / 'diagnostics' / 'engine.json', {
            'scene_sha256': digest(map_data), 'seed': SEED,
            'room': {'size': SIZE, 'start': START, 'prop': PROP},
            'single_corner': single_trace, 'panorama': panorama_trace,
            'single_near': near_trace,
            'slow_survey': video_trace,
            'engine': 'ViZDoom', 'version': vzd.__version__,
        })
    finally:
        game.close()
        os.chdir(old_cwd)


def check(root):
    root = Path(root)
    source = json.loads((root / 'diagnostics' / 'engine.json').read_text())
    has_near = (root / 'observations/single_near').is_dir()
    names = ('single', 'multi', 'video') + (('single_near',) if has_near else ())
    for name in names:
        folder = root / 'observations' / name
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['scene_version'] == source['scene_sha256']
        assert len(manifest['frames']) == {'single': 1, 'single_near': 1, 'multi': 6, 'video': 97}[name]
        for frame in manifest['frames']:
            assert digest((folder / frame['file']).read_bytes()) == frame['sha256']
        assert not ({'depth', 'map', 'engine_state', 'position', 'objects'} & manifest.keys())
    distance = None
    if has_near:
        near_manifest = json.loads((root / 'observations/single_near/manifest.json').read_text())
        assert near_manifest['mode'] == 'single-image'
        assert near_manifest['camera']['pose'] == 'unknown'
        assert near_manifest['route'] == 'near_barrel_approach'
        assert near_manifest['frames'][0]['tic'] == 39
        near = source['single_near'][-1]
        distance = math.hypot(near['camera_x'] - PROP[0], near['camera_y'] - PROP[1])
        assert distance < 72
    multi = json.loads((root / 'observations/multi/manifest.json').read_text())
    poses = source['panorama']
    selected = [poses[frame['tic'] - poses[0]['tic']] for frame in multi['frames']]
    assert max(abs(p['camera_x'] - selected[0]['camera_x']) +
               abs(p['camera_y'] - selected[0]['camera_y']) for p in selected) < 0.01
    assert 128 < selected[0]['camera_x'] < 200
    assert 128 < selected[0]['camera_y'] < 200
    angles = [p['camera_angle'] for p in selected]
    gaps = [(angles[i] - angles[(i + 1) % len(angles)]) % 360
            for i in range(len(angles))]
    assert all(50 < gap < 70 for gap in gaps)
    route = source['slow_survey']
    assert all(0 < p['camera_x'] < SIZE and 0 < p['camera_y'] < SIZE for p in route)
    # Doom's ordinary walking camera bobs slightly even without jumping.
    assert max(p['camera_z'] for p in route) - min(p['camera_z'] for p in route) < 2
    assert max(abs(b['camera_z'] - a['camera_z']) for a, b in zip(route, route[1:])) < 1
    assert max(math.hypot(b['camera_x'] - a['camera_x'], b['camera_y'] - a['camera_y'])
               for a, b in zip(route, route[1:])) < 3
    assert max(abs((b['camera_angle'] - a['camera_angle'] + 180) % 360 - 180)
               for a, b in zip(route, route[1:])) < 4
    assert math.hypot(route[-1]['camera_x'] - route[0]['camera_x'],
                      route[-1]['camera_y'] - route[0]['camera_y']) > 50
    probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                            '-show_entries', 'stream=nb_read_frames',
                            '-of', 'default=nokey=1:noprint_wrappers=1',
                            str(root / 'observations/video/rgb.mkv')],
                           capture_output=True, text=True, check=True)
    assert int(probe.stdout.strip()) == len(route)
    print('simple-room capture check OK' if distance is None else
          f'simple-room capture check OK; single_near barrel distance diagnostic: {distance:.3f}')


def play(root):
    root = Path(root).resolve()
    wad = root / 'diagnostics' / 'simple_room.wad'
    if digest(wad.read_bytes()) != json.loads((root / 'diagnostics/engine.json').read_text())['scene_sha256']:
        raise ValueError('scenario hash mismatch')
    game = make_game(wad, visible=True)
    old_cwd = Path.cwd()
    os.chdir(wad.parent)
    try:
        game.init()
        game.new_episode()
        print('ViZDoom window opened. Click it, use arrow keys to move/turn; Ctrl-C here to quit.', flush=True)
        steps = 0
        while not game.is_episode_finished():
            game.advance_action()
            steps += 1
            if steps % 35 == 0:
                x = game.get_game_variable(vzd.GameVariable.POSITION_X)
                y = game.get_game_variable(vzd.GameVariable.POSITION_Y)
                angle = game.get_game_variable(vzd.GameVariable.ANGLE)
                print(f'player x={x:.1f} y={y:.1f} angle={angle:.1f}', flush=True)
            time.sleep(1 / 35)
    except KeyboardInterrupt:
        pass
    finally:
        game.close()
        os.chdir(old_cwd)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('capture', 'check', 'play'):
        raise SystemExit('usage: capture_simple.py {capture|check|play} OUTPUT_DIR')
    {'capture': capture, 'check': check, 'play': play}[sys.argv[1]](sys.argv[2])
