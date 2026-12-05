"""RGB-only, bounded indoor static-scene baseline for Spec #30 / issue #32.

CLI: run OBSERVATIONS OUTPUT | check OUTPUT. No source-engine truth is read.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


SCHEMA = 'pwm.indoor-static-scene.v1'
VERSION = 'rgb-floor-seam-1'
EYE_HEIGHT_M = 1.6
PLAYER_RADIUS_M = 0.18
MAX_RANGE_M = 15.0
WALL_HEIGHT_M = 2.8
MIN_FLOOR_FRACTION = 0.17
MIN_REGISTERED_VIEWS = 2


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def image_inputs(folder):
    folder = folder.resolve()
    manifest_path = folder / 'manifest.json'
    if not manifest_path.is_file():
        raise ValueError('missing RGB observation manifest')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'pwm.rgb-observation.v1':
        raise ValueError('unsupported RGB observation schema')
    camera = manifest.get('camera', {})
    if camera.get('format') != 'RGB24' or camera.get('pose') != 'unknown':
        raise ValueError('expected RGB24 input with unknown pose')
    width, height = camera.get('width'), camera.get('height')
    fov = camera.get('fov_degrees')
    if not isinstance(width, int) or not isinstance(height, int) or width < 32 or height < 32:
        raise ValueError('invalid camera dimensions')
    if not isinstance(fov, (int, float)) or not 20 <= fov <= 140:
        raise ValueError('invalid horizontal camera FOV')
    frames = manifest.get('frames')
    if not isinstance(frames, list) or len(frames) < MIN_REGISTERED_VIEWS:
        raise ValueError('multi-view input needs at least two RGB frames')
    pixels = []
    hashes = {'manifest.json': sha256(manifest_path)}
    for frame in frames:
        name = frame.get('file') if isinstance(frame, dict) else None
        if not isinstance(name, str) or Path(name).name != name or not name.endswith('.ppm'):
            raise ValueError('invalid RGB frame path')
        path = (folder / name).resolve()
        if path.parent != folder or not path.is_file() or name in hashes:
            raise ValueError(f'missing, duplicate, or outside RGB frame: {name}')
        actual = sha256(path)
        if frame.get('sha256') != actual:
            raise ValueError(f'RGB frame hash mismatch: {name}')
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f'RGB frame dimensions differ: {name}')
            pixels.append(np.asarray(image.convert('RGB'), dtype=np.uint8).copy())
        hashes[name] = actual
    return manifest, pixels, hashes


def floor_edge(rgb):
    """Find the strongest low horizontal color transition per image column.

    This is a deliberately modest prior: one level floor, level camera,
    vertical boundary. It cannot certify hidden geometry or stairs.
    """
    height, width, _ = rgb.shape
    color = rgb.astype(np.float32)
    # Average horizontally so brick texture does not dominate each column.
    padded = np.pad(color, ((0, 0), (5, 5), (0, 0)), mode='edge')
    smoothed = np.stack([padded[:, offset:offset + width] for offset in range(11)]).mean(axis=0)
    low, high = int(height * 0.53), int(height * 0.84)
    score = np.zeros((high - low, width), dtype=np.float32)
    for index, row in enumerate(range(low, high)):
        above = smoothed[row - 5:row - 1].mean(axis=0)
        below = smoothed[row + 2:row + 6].mean(axis=0)
        score[index] = np.linalg.norm(above - below, axis=1)
    choices = score.argmax(axis=0)
    edge = choices + low
    strength = score[choices, np.arange(width)]
    # Median across neighboring rays suppresses props and isolated texture.
    padded_edge = np.pad(edge, (6, 6), mode='edge')
    edge = np.median(np.stack([padded_edge[i:i + width] for i in range(13)]), axis=0).astype(int)
    floor_fraction = float(np.mean((height - edge) / height))
    contrast = float(np.median(strength))
    return edge, {'floor_fraction': floor_fraction, 'median_seam_contrast': contrast,
                  'credible': floor_fraction >= MIN_FLOOR_FRACTION and contrast >= 8.0}


def overlap_slices(height, width, dx, dy):
    x0, x1 = max(0, dx), min(width, width + dx)
    y0, y1 = max(0, dy), min(height, height + dy)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - dy, y1 - dy), slice(x0 - dx, x1 - dx))


def texture_correlation(first, second):
    a = first.astype(np.float32).mean(axis=2)
    b = second.astype(np.float32).mean(axis=2)
    # Gradients remove the trivial similarity of two differently positioned
    # views of a uniformly colored wall/floor split.
    a = np.concatenate((np.diff(a, axis=0).ravel(), np.diff(a, axis=1).ravel()))
    b = np.concatenate((np.diff(b, axis=0).ravel(), np.diff(b, axis=1).ravel()))
    numerator = float(np.sum(a * b))
    denominator = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
    return numerator / max(denominator, 1e-8)


def translation_register(anchor, other):
    """Phase-correlation translation, accepted only with photometric agreement."""
    height, width, _ = anchor.shape
    first = anchor.astype(np.float32).mean(axis=2)
    second = other.astype(np.float32).mean(axis=2)
    first = first - first.mean()
    second = second - second.mean()
    cross = np.fft.fft2(first) * np.conj(np.fft.fft2(second))
    cross /= np.maximum(np.abs(cross), 1e-8)
    peak_y, peak_x = np.unravel_index(np.abs(np.fft.ifft2(cross)).argmax(), cross.shape)
    dy = int(peak_y if peak_y <= height // 2 else peak_y - height)
    dx = int(peak_x if peak_x <= width // 2 else peak_x - width)
    candidates = [(dx, dy), (-dx, -dy)]
    best = None
    for x_shift, y_shift in candidates:
        pair = overlap_slices(height, width, x_shift, y_shift)
        if pair is None:
            continue
        target, source = pair
        area = float((target[0].stop - target[0].start) * (target[1].stop - target[1].start) / (height * width))
        if area < 0.60:
            continue
        error = float(np.mean(np.abs(anchor[target].astype(np.float32) - other[source].astype(np.float32))))
        correlation = texture_correlation(anchor[target], other[source])
        if best is None or error < best['rgb_mae']:
            best = {'method': 'phase_translation', 'dx_px': x_shift, 'dy_px': y_shift,
                    'overlap_fraction': area, 'rgb_mae': error, 'texture_correlation': correlation}
    if best is None or best['rgb_mae'] > 24.0 or best['texture_correlation'] < 0.30:
        return None
    return best


def feature_register(anchor, other):
    """Optional RGB feature homography for rotated views; reject poor fits.

    A homography supplies overlap evidence, not metric camera translation.
    """
    try:
        import cv2
    except ImportError:
        return None
    gray_a = cv2.cvtColor(anchor, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(other, cv2.COLOR_RGB2GRAY)
    detector = cv2.ORB_create(nfeatures=1200)
    points_a, desc_a = detector.detectAndCompute(gray_a, None)
    points_b, desc_b = detector.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None or len(desc_a) < 20 or len(desc_b) < 20:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_b, desc_a, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2
            and pair[0].distance < 0.68 * pair[1].distance]
    if len(good) < 20:
        return None
    src = np.float32([points_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([points_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if matrix is None or inliers is None or int(inliers.sum()) < 16:
        return None
    matched = dst[inliers.ravel() > 0].reshape(-1, 2)
    if np.ptp(matched[:, 0]) < anchor.shape[1] * .18 or np.ptp(matched[:, 1]) < anchor.shape[0] * .18:
        return None
    height, width = gray_a.shape
    warped = cv2.warpPerspective(other, matrix, (width, height))
    support = cv2.warpPerspective(np.ones((height, width), dtype=np.uint8), matrix,
                                  (width, height)) > 0
    overlap = float(np.mean(support))
    if overlap < 0.35:
        return None
    error = float(np.mean(np.abs(anchor[support].astype(float) - warped[support].astype(float))))
    texture = texture_correlation(anchor[support].reshape(1, -1, 3), warped[support].reshape(1, -1, 3))
    if error > 35.0 or texture < .25:
        return None
    return {'method': 'orb_homography', 'matrix': matrix.tolist(),
            'inliers': int(inliers.sum()), 'matches': len(good),
            'overlap_fraction': overlap, 'rgb_mae': error, 'texture_correlation': texture}


def aligned_floor_mask(edge, registration, height, width):
    source = np.arange(height)[:, None] >= edge[None, :]
    if registration['method'] == 'phase_translation':
        aligned = np.zeros((height, width), dtype=bool)
        pair = overlap_slices(height, width, registration['dx_px'], registration['dy_px'])
        target, original = pair
        aligned[target] = source[original]
        support = np.zeros_like(aligned)
        support[target] = True
        return aligned, support
    import cv2
    matrix = np.asarray(registration['matrix'])
    aligned = cv2.warpPerspective(source.astype(np.uint8), matrix, (width, height)) > 0
    support = cv2.warpPerspective(np.ones((height, width), dtype=np.uint8), matrix,
                                  (width, height)) > 0
    return aligned, support


def infer_scene(manifest, images, hashes):
    height, width, _ = images[0].shape
    per_view = [floor_edge(image) for image in images]
    choices = [index for index, (_, metrics) in enumerate(per_view) if metrics['credible']]
    if not choices:
        raise ValueError('no RGB view has a credible visible floor/wall seam')
    registrations = {}
    for candidate in choices:
        candidate_matches = {}
        for index in choices:
            if index == candidate:
                continue
            registered = (translation_register(images[candidate], images[index])
                          or feature_register(images[candidate], images[index]))
            if registered is not None:
                candidate_matches[index] = registered
        registrations[candidate] = candidate_matches
    anchor_index = max(choices, key=lambda index: (len(registrations[index]),
                                                     per_view[index][1]['floor_fraction'],
                                                     per_view[index][1]['median_seam_contrast']))
    anchor_edge, anchor_metrics = per_view[anchor_index]
    anchor = images[anchor_index]
    anchor_mask = np.arange(height)[:, None] >= anchor_edge[None, :]
    agreement = np.zeros((height, width), dtype=np.uint8)
    view_records = []
    contributors = [manifest['frames'][anchor_index]['file']]
    for index, image in enumerate(images):
        name = manifest['frames'][index]['file']
        metrics = per_view[index][1]
        if index == anchor_index:
            view_records.append({'frame': name, 'role': 'anchor', **metrics})
            continue
        if not metrics['credible']:
            view_records.append({'frame': name, 'role': 'rejected', 'reason': 'floor_seam_not_credible', **metrics})
            continue
        registration = registrations[anchor_index].get(index)
        if registration is None:
            view_records.append({'frame': name, 'role': 'rejected', 'reason': 'no_verified_rgb_overlap', **metrics})
            continue
        aligned, valid = aligned_floor_mask(per_view[index][0], registration, height, width)
        agreement += (anchor_mask & aligned & valid).astype(np.uint8)
        contributors.append(name)
        view_records.append({'frame': name, 'role': 'contributor', 'registration': registration, **metrics})
    if len(contributors) < MIN_REGISTERED_VIEWS:
        raise ValueError('fewer than two credible RGB views registered; metric fusion unavailable')
    # Only image rays where another view agrees are accepted. Adjacent columns
    # are used to make a bounded local floor patch, not an unseen full room.
    supported = np.any(agreement > 0, axis=0)
    valid_columns = np.flatnonzero(supported)
    if len(valid_columns) < width * 0.35:
        raise ValueError('registered views do not support enough common floor area')
    left, right = int(valid_columns[0]), int(valid_columns[-1])
    fx = width / (2 * math.tan(math.radians(manifest['camera']['fov_degrees']) / 2))
    fy = fx
    cx, cy = width / 2, height / 2
    rays = []
    step = max(1, width // 32)
    columns = list(range(left, right + 1, step))
    if columns[-1] != right:
        columns.append(right)
    for column in columns:
        accepted = np.flatnonzero(agreement[:, max(left, column - step):min(right + 1, column + step + 1)].any(axis=1))
        if len(accepted) == 0:
            continue
        edge = max(int(anchor_edge[column]), int(accepted[0]))
        denominator = max(1.0, edge - cy)
        range_m = min(MAX_RANGE_M, EYE_HEIGHT_M * fy / denominator)
        x = (column - cx) * range_m / fx
        rays.append({'column': column, 'edge_row': edge, 'x_m': round(x, 5),
                     'z_m': round(range_m, 5), 'range_clipped': range_m >= MAX_RANGE_M - 1e-5})
    if len(rays) < 5:
        raise ValueError('insufficient supported floor rays')
    polygon = [[0.0, 0.0]] + [[ray['x_m'], ray['z_m']] for ray in rays]
    area = abs(sum(polygon[i][0] * polygon[(i + 1) % len(polygon)][1] -
                   polygon[(i + 1) % len(polygon)][0] * polygon[i][1]
                   for i in range(len(polygon))) / 2)
    if area < 0.1:
        raise ValueError('trusted RGB floor patch is too small')
    name = manifest['frames'][anchor_index]['file']
    wall = np.median(anchor[:max(1, int(height * .5)), left:right + 1], axis=(0, 1)).astype(int).tolist()
    floor = np.median(anchor[int(height * .85):, left:right + 1], axis=(0, 1)).astype(int).tolist()
    measured_walls = [[[rays[i]['x_m'], rays[i]['z_m']],
                       [rays[i + 1]['x_m'], rays[i + 1]['z_m']]]
                      for i in range(len(rays) - 1)
                      if not rays[i]['range_clipped'] and not rays[i + 1]['range_clipped']]
    if not measured_walls:
        raise ValueError('no measured wall within the configured RGB range')
    return {'schema': SCHEMA, 'implementation': VERSION,
            'coordinate_frame': 'anchor_camera_ground_m; +z forward, +x right, +y up',
            'camera': {'pose_source': 'eye_height_prior_and_rgb', 'position_m': [0, EYE_HEIGHT_M, 0],
                       'yaw_deg': 0, 'pitch_deg': 0, 'fov_degrees': manifest['camera']['fov_degrees'],
                       'image_width': width, 'image_height': height},
            'scale_prior': {'player_eye_height_m': EYE_HEIGHT_M, 'source': 'scene_independent_prior',
                            'metric_depth_available': False},
            'visual_geometry': {'type': 'floor_fan_and_wall_strip', 'mesh': 'visual.obj',
                                'floor_rgb': floor, 'wall_rgb': wall, 'wall_height_m': WALL_HEIGHT_M},
            'static_collision': {'type': 'floor_plane_and_radial_wall_segments', 'floor_y_m': 0,
                                 'wall_segments_m': measured_walls,
                                 'dynamic_mass': None},
            'trusted_extent': {'polygon_xz_m': polygon, 'area_m2': round(area, 5),
                               'source': 'two_or_more_registered_RGB_floor_masks',
                               'unobserved_outside': True},
            'evidence': {'anchor_view': name, 'contributing_views': contributors,
                         'view_decisions': view_records, 'boundary_rays': rays,
                         'limitations': ['camera translation and absolute depth are unobserved',
                                         'registered overlap supports only an anchor-local floor patch',
                                         'clipped rays are interaction boundaries, not measured walls']}}


def write_obj(scene, path):
    rays = scene['evidence']['boundary_rays']
    floor = [value / 255 for value in scene['visual_geometry']['floor_rgb']]
    wall = [value / 255 for value in scene['visual_geometry']['wall_rgb']]
    lines = ['# RGB-derived local floor and wall; colors are vertex RGB']
    lines.append(f'v 0 0 0 {floor[0]:.5f} {floor[1]:.5f} {floor[2]:.5f}')
    for ray in rays:
        lines.append(f'v {ray["x_m"]} 0 {ray["z_m"]} {floor[0]:.5f} {floor[1]:.5f} {floor[2]:.5f}')
    for index in range(len(rays) - 1):
        lines.append(f'f 1 {index + 2} {index + 3}')
    first_wall = len(rays) + 2
    for ray in rays:
        lines.append(f'v {ray["x_m"]} 0 {ray["z_m"]} {wall[0]:.5f} {wall[1]:.5f} {wall[2]:.5f}')
        lines.append(f'v {ray["x_m"]} {WALL_HEIGHT_M} {ray["z_m"]} {wall[0]:.5f} {wall[1]:.5f} {wall[2]:.5f}')
    for index in range(len(rays) - 1):
        if rays[index]['range_clipped'] or rays[index + 1]['range_clipped']:
            continue
        a = first_wall + 2 * index
        lines.append(f'f {a} {a + 2} {a + 3}')
        lines.append(f'f {a} {a + 3} {a + 1}')
    path.write_text('\n'.join(lines) + '\n')


def point_inside(polygon, x, z):
    inside = False
    for first, second in zip(polygon, polygon[1:] + polygon[:1]):
        x1, z1 = first
        x2, z2 = second
        if (z1 > z) != (z2 > z) and x < (x2 - x1) * (z - z1) / (z2 - z1) + x1:
            inside = not inside
    return inside


def segment_distance(x, z, first, second):
    vx, vz = second[0] - first[0], second[1] - first[1]
    t = max(0.0, min(1.0, ((x - first[0]) * vx + (z - first[1]) * vz) / max(vx * vx + vz * vz, 1e-9)))
    return math.hypot(x - first[0] - t * vx, z - first[1] - t * vz)


def allowed(scene, x, z):
    polygon = scene['trusted_extent']['polygon_xz_m']
    if not point_inside(polygon, x, z):
        return False
    for first, second in zip(polygon, polygon[1:] + polygon[:1]):
        if segment_distance(x, z, first, second) < PLAYER_RADIUS_M:
            return False
    return True


def replay(scene):
    # Reloaded scene is the sole source of geometry here. Static environment
    # has no mass; the upright player is a kinematic vertical capsule proxy.
    initial_z = next((round(z / 100, 2) for z in range(35, 101, 5)
                      if allowed(scene, 0.0, z / 100)), None)
    if initial_z is None:
        raise ValueError('no supported initial player footprint')
    initial = {'position_m': [0.0, 0.0, initial_z], 'yaw_deg': 0,
               'eye_height_m': EYE_HEIGHT_M, 'grounded': True, 'upright': True}
    after_z = initial_z + 0.10
    if not allowed(scene, 0.0, after_z):
        raise ValueError('trusted scene cannot support one forward movement step')
    after = {**initial, 'position_m': [0.0, 0.0, round(after_z, 5)]}
    probe_z = after_z
    blocked = False
    block_reason = None
    for _ in range(400):
        candidate = probe_z + 0.10
        if not allowed(scene, 0.0, candidate):
            measured = scene['static_collision']['wall_segments_m']
            if any(segment_distance(0, candidate, first, second) < PLAYER_RADIUS_M + 0.11
                   for first, second in measured):
                blocked = True
                block_reason = 'measured_wall'
            else:
                block_reason = 'trusted_extent'
            break
        probe_z = candidate
    if not blocked:
        raise ValueError(f'no measured wall blocked the forward probe ({block_reason})')
    return {'schema': 'pwm.indoor-static-replay.v1', 'player_shape': 'upright_capsule_proxy',
            'player_radius_m': PLAYER_RADIUS_M, 'actions': [{'move_local_m': [0, 0.10], 'dt_s': 0.1}],
            'initial': initial, 'after': after, 'wall_probe_final_z_m': round(probe_z, 5),
            'wall_blocked': blocked, 'block_reason': block_reason,
            'floor_supported': initial['grounded'] and after['grounded']}


def project(scene, x, y, z, camera_z):
    camera = scene['camera']
    width, height = camera['image_width'], camera['image_height']
    focal = width / (2 * math.tan(math.radians(camera['fov_degrees']) / 2))
    depth = z - camera_z
    if depth <= 0.04:
        return None
    return (width / 2 + focal * x / depth, height / 2 - focal * (y - EYE_HEIGHT_M) / depth)


def render(scene, player, path):
    width, height = scene['camera']['image_width'], scene['camera']['image_height']
    picture = Image.new('RGB', (width, height), (38, 42, 48))
    draw = ImageDraw.Draw(picture)
    floor_color = tuple(scene['visual_geometry']['floor_rgb'])
    wall_color = tuple(scene['visual_geometry']['wall_rgb'])
    draw.rectangle((0, height // 2, width, height), fill=floor_color)
    segments = scene['static_collision']['wall_segments_m']
    camera_z = player['position_m'][2]
    for index, (first, second) in enumerate(reversed(segments)):
        corners = [project(scene, first[0], 0, first[1], camera_z),
                   project(scene, second[0], 0, second[1], camera_z),
                   project(scene, second[0], WALL_HEIGHT_M, second[1], camera_z),
                   project(scene, first[0], WALL_HEIGHT_M, first[1], camera_z)]
        if all(corner is not None for corner in corners):
            shade = 0.78 + 0.22 * ((index % 4) / 3)
            color = tuple(int(value * shade) for value in wall_color)
            draw.polygon(corners, fill=color)
    picture.save(path)


def run(observations, output):
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory is not empty')
    output.mkdir(parents=True, exist_ok=True)
    chain = {'schema': 'pwm.indoor-static-chain.v1', 'status': 'running', 'stage': 'input',
             'implementation': VERSION, 'parameters': {'eye_height_m': EYE_HEIGHT_M,
                 'player_radius_m': PLAYER_RADIUS_M, 'max_range_m': MAX_RANGE_M,
                 'min_registered_views': MIN_REGISTERED_VIEWS},
             'stages': {'input': {'implementation': 'rgb-observation-reader', 'version': '1'},
                        'scene': {'implementation': VERSION, 'version': '1'},
                        'replay': {'implementation': 'upright-kinematic-boundary', 'version': '1'},
                        'proxy': {'implementation': 'rgb-mesh-projection', 'version': '1'}},
             'inputs': {}, 'outputs': {}, 'timings_s': {}}
    started = time.perf_counter()
    try:
        tick = time.perf_counter()
        manifest, images, hashes = image_inputs(observations)
        chain['inputs'] = {'observation_directory': str(observations.resolve()),
                           'files_sha256': hashes, 'scene_version': manifest.get('scene_version')}
        chain['timings_s']['input'] = time.perf_counter() - tick
        chain['stage'] = 'scene'
        tick = time.perf_counter()
        scene = infer_scene(manifest, images, hashes)
        save_json(output / 'scene' / 'scene.json', scene)
        write_obj(scene, output / 'scene' / 'visual.obj')
        chain['timings_s']['scene'] = time.perf_counter() - tick
        chain['stage'] = 'replay'
        tick = time.perf_counter()
        reloaded = json.loads((output / 'scene' / 'scene.json').read_text())
        result = replay(reloaded)
        save_json(output / 'replay.json', result)
        chain['timings_s']['replay'] = time.perf_counter() - tick
        chain['stage'] = 'proxy'
        tick = time.perf_counter()
        (output / 'proxy').mkdir()
        render(reloaded, result['initial'], output / 'proxy' / 'initial.png')
        render(reloaded, result['after'], output / 'proxy' / 'after.png')
        chain['timings_s']['proxy'] = time.perf_counter() - tick
        chain['outputs'] = {str(path.relative_to(output)): sha256(path)
                            for path in output.rglob('*') if path.is_file() and path.name != 'chain.json'}
        chain['status'] = 'complete'
        chain['stage'] = 'complete'
    except Exception as exc:
        chain['status'] = 'failed'
        chain['failure'] = {'stage': chain['stage'], 'error_type': type(exc).__name__, 'reason': str(exc)}
        raise
    finally:
        chain['timings_s']['total'] = time.perf_counter() - started
        save_json(output / 'chain.json', chain)
    return chain


def check(output):
    output = output.resolve()
    chain = json.loads((output / 'chain.json').read_text())
    checks = {}
    checks['complete'] = chain.get('status') == 'complete'
    expected = chain.get('outputs', {})
    checks['output_hashes'] = bool(expected) and all(
        (output / name).is_file() and (output / name).resolve().is_relative_to(output)
        and sha256(output / name) == digest for name, digest in expected.items())
    if checks['complete'] and checks['output_hashes']:
        scene = json.loads((output / 'scene' / 'scene.json').read_text())
        replay_data = json.loads((output / 'replay.json').read_text())
        checks['scene_contract'] = (scene.get('schema') == SCHEMA and
                                    len(scene['evidence']['contributing_views']) >= 2 and
                                    scene['trusted_extent']['area_m2'] > 0 and
                                    bool(scene['static_collision']['wall_segments_m']))
        checks['player_move'] = (replay_data['after']['position_m'] != replay_data['initial']['position_m']
                                 and allowed(scene, *replay_data['after']['position_m'][::2]))
        checks['wall_and_floor'] = replay_data['wall_blocked'] and replay_data['floor_supported']
        with Image.open(output / 'proxy' / 'after.png') as image:
            checks['proxy_rgb'] = image.mode == 'RGB' and image.size == (
                scene['camera']['image_width'], scene['camera']['image_height'])
    report = {'passed': bool(checks) and all(checks.values()), 'checks': checks,
              'failure': chain.get('failure')}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    builder = commands.add_parser('run')
    builder.add_argument('observations', type=Path)
    builder.add_argument('output', type=Path)
    checker = commands.add_parser('check')
    checker.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'run':
            result = run(args.observations, args.output)
            print(json.dumps({'status': result['status'], 'output': str(args.output.resolve())}))
        else:
            result = check(args.output)
            print(json.dumps(result, sort_keys=True))
            if not result['passed']:
                parser.exit(1)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
