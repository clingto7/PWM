"""Deterministic, local ViZDoom indoor RGB capture. No engine truth enters observations."""

import hashlib
import json
import os
import subprocess
import struct
import sys
from pathlib import Path

import vizdoom as vzd

HERE = Path(__file__).resolve().parent
CELLS = {(x, y) for x in range(3) for y in range(3)} | {(3, 1), (4, 1), (5, 1)} | {(x, y) for x in (5, 6, 7) for y in (1, 2, 3)}
BUTTONS = [vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD, vzd.Button.MOVE_LEFT,
           vzd.Button.MOVE_RIGHT, vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT, vzd.Button.JUMP]
ROUTES = {
    "survey": [(4, 35), (0, 25), (5, 35), (0, 90), (6, 8), (4, 28), (0, 35), (5, 45)],
    "held_out": [(4, 34), (0, 24), (5, 34), (0, 85), (4, 20), (0, 25), (6, 8)],
}
# Development observation route: approach the independent prop, then vary
# position and view while keeping the original held-out route untouched.
ROUTES["object_survey"] = ROUTES["survey"][:6] + [
    (0, 20), (1, 18), (2, 8), (3, 16), (2, 8), (4, 5), (5, 10), (4, 5),
]
# Optional development route: travel through the doorway near its center,
# revisit the same corridor twice, and keep the held-out route untouched.
LOOP_DEV_ROUTE = [(4, 33), (0, 20), (None, 12), (5, 29),
                  (0, 90), (None, 12), (4, 54), (0, 90),
                  (None, 12), (4, 54), (0, 110)]
# A separate development revisit shifts the return leg away from the column
# before turning around. The original loop_dev and survey remain reproducible.
LOOP_DEV_V6_ROUTE = LOOP_DEV_ROUTE[:6] + [(2, 2)] + LOOP_DEV_ROUTE[6:]
# Keep the three doorway crossings, then stop before the second-room end wall
# where the lower-image floor loses trackable features in the V6 capture.
LOOP_DEV_V7_ROUTE = LOOP_DEV_V6_ROUTE[:-1] + [(0, 80)]
OBJECT_SURVEY_START = 210
OBJECT_MULTIVIEW_COUNT = 12
# Keep neighboring views at three survey waypoints for RGB-only overlap
# estimation, plus wider views that show the route across both rooms.
MULTI_SURVEY_WAYPOINTS = [0, 10, 100, 125, 126, 225, 226]
# First-round single-image pilot uses the predetermined survey view at tic 225,
# which includes the independent barrel in the second room.
SINGLE_SURVEY_WAYPOINT = 224  # observation index 224 is recorded at episode tic 225
# Start the continuous #31 room-level video segment at a fixed survey index.
VIDEO_SURVEY_START = 180
SEED = 31030
DOORWAY = {'x': 3 * 128, 'y_min': 128, 'y_max': 256}
FIXED_COLUMN = {'x': 210, 'y': 180}


def wad_bytes():
    """Build a UDMF map with two rooms, a narrow doorway, an occluding bend and props."""
    vertices, sectors, sidedefs, linedefs = [], [], [], []
    vertex_ids = {}
    cell_ids = {cell: i for i, cell in enumerate(sorted(CELLS))}

    def vertex(x, y):
        key = (x, y)
        if key not in vertex_ids:
            vertex_ids[key] = len(vertices)
            vertices.append(f"vertex {{ x = {x}; y = {y}; }}")
        return vertex_ids[key]

    for cell in sorted(CELLS):
        sectors.append('sector { heightfloor = 0; heightceiling = 128; texturefloor = "FLOOR0_1"; textureceiling = "CEIL1_1"; lightlevel = 192; }')
    for x, y in sorted(CELLS):
        # Doom's front side is right of the directed line, so reverse the
        # counterclockwise cell boundary below.
        for a, b, neighbor in [((x*128,y*128),((x+1)*128,y*128),(x,y-1)),
                               (((x+1)*128,y*128),((x+1)*128,(y+1)*128),(x+1,y)),
                               (((x+1)*128,(y+1)*128),(x*128,(y+1)*128),(x,y+1)),
                               ((x*128,(y+1)*128),(x*128,y*128),(x-1,y))]:
            if neighbor in CELLS and cell_ids[neighbor] < cell_ids[(x,y)]:
                continue
            if neighbor in CELLS:
                # A midtexture on a two-sided line is drawn as a solid-looking
                # wall even though the player can walk through the opening.
                front = len(sidedefs)
                sidedefs.append(f'sidedef {{ sector = {cell_ids[(x,y)]}; }}')
                back = len(sidedefs)
                sidedefs.append(f'sidedef {{ sector = {cell_ids[neighbor]}; }}')
                linedefs.append(f'linedef {{ v1 = {vertex(*b)}; v2 = {vertex(*a)}; sidefront = {front}; sideback = {back}; twosided = true; }}')
            else:
                front = len(sidedefs)
                sidedefs.append(f'sidedef {{ sector = {cell_ids[(x,y)]}; texturemiddle = "STARTAN3"; }}')
                linedefs.append(f'linedef {{ v1 = {vertex(*b)}; v2 = {vertex(*a)}; sidefront = {front}; blocking = true; }}')
    things = [
        'thing { x = 64; y = 64; angle = 0; type = 1; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }',
        'thing { x = 832; y = 320; angle = 0; type = 2035; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }',
        f'thing {{ x = {FIXED_COLUMN["x"]}; y = {FIXED_COLUMN["y"]}; angle = 0; type = 2028; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}',
    ]
    textmap = '\n'.join(['namespace = "ZDoom";'] + vertices + linedefs + sidedefs + sectors + things).encode()
    lumps = [(b'MAP01', b''), (b'TEXTMAP', textmap), (b'ENDMAP', b'')]
    data = bytearray(b'PWAD' + struct.pack('<II', len(lumps), 0))
    directory = bytearray()
    for name, content in lumps:
        directory += struct.pack('<II8s', len(data), len(content), name.ljust(8, b'\0'))
        data += content
    struct.pack_into('<I', data, 8, len(data))
    return bytes(data + directory)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def capture(root, include_loop_dev=False, include_loop_dev_v6=False,
            include_loop_dev_v7=False):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f'nonempty output directory: {root}')
    map_data = wad_bytes()
    scenario = root / 'diagnostics' / 'indoor.wad'
    scenario.parent.mkdir(parents=True, exist_ok=True)
    scenario.write_bytes(map_data)
    pkg = Path(vzd.__file__).parent
    game = vzd.DoomGame()
    game.set_doom_game_path(str(pkg / 'freedoom2.wad'))
    game.set_doom_scenario_path(str(scenario))
    game.set_doom_map('map01')
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_depth_buffer_enabled(True)
    game.set_objects_info_enabled(True)
    game.set_episode_timeout(5000)
    game.add_game_args('+sv_allowjump 1')
    game.set_render_weapon(False)
    for button in BUTTONS:
        game.add_available_button(button)
    previous_cwd = Path.cwd()
    os.chdir(scenario.parent)  # ViZDoom writes _vizdoom.ini in its working directory.
    diagnostics = {'scene_sha256': digest(map_data), 'seed': SEED, 'routes': {},
                   'engine': 'ViZDoom', 'version': vzd.__version__,
                   'evaluation_geometry': {'doorway': DOORWAY, 'fixed_column': FIXED_COLUMN}}
    try:
        game.init()
        routes = {**ROUTES,
                  **({'loop_dev': LOOP_DEV_ROUTE} if include_loop_dev else {}),
                  **({'loop_dev_v6': LOOP_DEV_V6_ROUTE} if include_loop_dev_v6 else {}),
                  **({'loop_dev_v7': LOOP_DEV_V7_ROUTE} if include_loop_dev_v7 else {})}
        for route_name, script in routes.items():
            game.set_seed(SEED)
            game.new_episode()
            observations = []
            action_log = []
            # Capture initial view and every step; source frame selection is deterministic.
            expanded = [button for button, tics in script for _ in range(tics)]
            for step in range(len(expanded) + 1):
                if step:
                    button = expanded[step - 1]
                    game.make_action([int(i == button) for i in range(len(BUTTONS))], 1)
                    action_log.append({'button': 'NEUTRAL' if button is None else BUTTONS[button].name,
                                       'tics': 1})
                state = game.get_state()
                if state is None:
                    raise RuntimeError(f'episode ended on {route_name} step {step}')
                rgb = state.screen_buffer.copy()  # RGB24 is HWC in ViZDoom 1.3.x.
                observations.append((int(game.get_episode_time()), rgb.tobytes()))
                diagnostics['routes'].setdefault(route_name, []).append({
                    'tic': int(game.get_episode_time()),
                    'x': game.get_game_variable(vzd.GameVariable.POSITION_X),
                    'y': game.get_game_variable(vzd.GameVariable.POSITION_Y),
                    'z': game.get_game_variable(vzd.GameVariable.POSITION_Z),
                    'angle': game.get_game_variable(vzd.GameVariable.ANGLE),
                    'camera_x': game.get_game_variable(vzd.GameVariable.CAMERA_POSITION_X),
                    'camera_y': game.get_game_variable(vzd.GameVariable.CAMERA_POSITION_Y),
                    'camera_z': game.get_game_variable(vzd.GameVariable.CAMERA_POSITION_Z),
                    'camera_angle': game.get_game_variable(vzd.GameVariable.CAMERA_ANGLE),
                    'camera_pitch': game.get_game_variable(vzd.GameVariable.CAMERA_PITCH),
                    'view_height': game.get_game_variable(vzd.GameVariable.VIEW_HEIGHT),
                    'depth_sha256': digest(state.depth_buffer.tobytes()),
                    'objects': [{'name': o.name, 'x': o.position_x, 'y': o.position_y} for o in state.objects],
                })
            if route_name == 'survey':
                selections = {'single': [SINGLE_SURVEY_WAYPOINT],
                              'multi': [*MULTI_SURVEY_WAYPOINTS, len(observations)-1],
                              'video': list(range(VIDEO_SURVEY_START, len(observations))),
                              'room_video': list(range(len(observations)))}
            elif route_name == 'object_survey':
                last = len(observations) - 1
                selections = {
                    'object_multi': [OBJECT_SURVEY_START + round(i * (last-OBJECT_SURVEY_START) /
                                    (OBJECT_MULTIVIEW_COUNT-1)) for i in range(OBJECT_MULTIVIEW_COUNT)],
                    'object_video': list(range(OBJECT_SURVEY_START, len(observations))),
                }
            elif route_name in ('loop_dev', 'loop_dev_v6', 'loop_dev_v7'):
                selections = {route_name: list(range(len(observations)))}
            else:
                selections = {'held_out': list(range(len(observations)))}
            for name, indices in selections.items():
                folder = root / 'observations' / name
                folder.mkdir(parents=True, exist_ok=True)
                frames = []
                for i in indices:
                    tic, pixels = observations[i]
                    ppm = b'P6\n320 240\n255\n' + pixels
                    filename = f'{i:04d}.ppm'
                    (folder / filename).write_bytes(ppm)
                    frames.append({'file': filename, 'sha256': digest(ppm), 'tic': tic, 'time_seconds': tic / 35})
                write_json(folder / 'manifest.json', {
                    'schema': 'pwm.rgb-observation.v1', 'scene_version': digest(map_data),
                    'route': route_name, 'seed': SEED, 'camera': {'width': 320, 'height': 240, 'format': 'RGB24', 'fov_degrees': 90, 'pose': 'unknown'},
                    **({'mode': 'sparse-multiview'} if name == 'object_multi' else {}),
                    'actions': action_log[:max(indices)] if indices else [], 'frames': frames,
                    'video': ({'file': 'rgb.mkv', 'codec': 'ffv1', 'fps': 35,
                               **({'frame_count': len(frames)} if name in ('room_video', 'loop_dev', 'loop_dev_v6', 'loop_dev_v7') else {})}
                              if name in ('video', 'object_video', 'room_video', 'loop_dev', 'loop_dev_v6', 'loop_dev_v7') else None),
                })
                if name in ('video', 'object_video', 'room_video', 'loop_dev', 'loop_dev_v6', 'loop_dev_v7'):
                    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                                    '-framerate', '35', '-start_number', str(indices[0]),
                                    '-i', str(folder / '%04d.ppm'),
                                    '-c:v', 'ffv1', '-level', '3', str(folder / 'rgb.mkv')], check=True)
    finally:
        try:
            game.close()
        finally:
            os.chdir(previous_cwd)
    write_json(root / 'diagnostics' / 'engine.json', diagnostics)


def check(root):
    root = Path(root)
    package_names = ['single', 'multi', 'video', 'held_out', 'object_multi', 'object_video']
    if (root / 'observations' / 'room_video').exists():
        package_names.append('room_video')
    if (root / 'observations' / 'loop_dev').exists():
        package_names.append('loop_dev')
    if (root / 'observations' / 'loop_dev_v6').exists():
        package_names.append('loop_dev_v6')
    if (root / 'observations' / 'loop_dev_v7').exists():
        package_names.append('loop_dev_v7')
    for name in package_names:
        folder = root / 'observations' / name
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['schema'] == 'pwm.rgb-observation.v1'
        assert not ({'depth', 'map', 'engine_state', 'position', 'objects'} & manifest.keys())
        for frame in manifest['frames']:
            assert digest((folder / frame['file']).read_bytes()) == frame['sha256']
        assert all(p.suffix in ('.ppm', '.json', '.mkv') for p in folder.iterdir())
        if name in ('video', 'object_video', 'room_video', 'loop_dev', 'loop_dev_v6', 'loop_dev_v7'):
            video = folder / manifest['video']['file']
            assert video.stat().st_size > 0
            probe = subprocess.run(
                ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                 '-show_entries', 'stream=nb_read_frames',
                 '-of', 'default=nokey=1:noprint_wrappers=1', str(video)],
                check=True, capture_output=True, text=True)
            decoded_frames = int(probe.stdout.strip())
            assert decoded_frames == len(manifest['frames'])
            if name in ('room_video', 'loop_dev', 'loop_dev_v6', 'loop_dev_v7'):
                assert manifest['video']['frame_count'] == decoded_frames
    assert (root / 'diagnostics' / 'engine.json').exists()
    print('capture check OK')


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('capture', 'capture-loop-dev', 'capture-loop-dev-v6', 'capture-loop-dev-v7', 'check'):
        raise SystemExit('usage: capture.py {capture|capture-loop-dev|capture-loop-dev-v6|capture-loop-dev-v7|check} OUTPUT_DIR')
    if sys.argv[1] == 'check':
        check(sys.argv[2])
    else:
        capture(sys.argv[2], include_loop_dev=sys.argv[1] == 'capture-loop-dev',
                include_loop_dev_v6=sys.argv[1] == 'capture-loop-dev-v6',
                include_loop_dev_v7=sys.argv[1] == 'capture-loop-dev-v7')
