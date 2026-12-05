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
MIN_SEAM_CONTRAST = 8.0
MIN_TEXTURE_CORRELATION = 0.30
MIN_VIEW_NOVEL_FRACTION = 0.02
MIN_VIEW_NOVEL_MAE = 2.0
MIN_COLUMN_SUPPORT_FRACTION = 0.35
SEAM_SUPPORT_ROWS = 5
GRAVITY_M_S2 = 9.81
MOVE_DT_S = 0.1

PARAMETERS = {
    'eye_height_m': EYE_HEIGHT_M, 'player_radius_m': PLAYER_RADIUS_M,
    'max_range_m': MAX_RANGE_M, 'wall_height_m': WALL_HEIGHT_M,
    'single_view_max_range_m': 2 * EYE_HEIGHT_M,
    'min_floor_fraction': MIN_FLOOR_FRACTION, 'min_registered_views': MIN_REGISTERED_VIEWS,
    'min_seam_contrast': MIN_SEAM_CONTRAST,
    'min_texture_correlation': MIN_TEXTURE_CORRELATION,
    'min_view_novel_fraction': MIN_VIEW_NOVEL_FRACTION,
    'min_view_novel_mae': MIN_VIEW_NOVEL_MAE,
    'min_column_support_fraction': MIN_COLUMN_SUPPORT_FRACTION,
    'seam_support_rows': SEAM_SUPPORT_ROWS, 'gravity_m_s2': GRAVITY_M_S2,
    'move_dt_s': MOVE_DT_S, 'translation_min_overlap_fraction': 0.60,
    'translation_max_rgb_mae': 24.0, 'feature_min_overlap_fraction': 0.35,
    'feature_max_rgb_mae': 35.0, 'feature_min_texture_correlation': 0.25,
    'feature_min_inliers': 16, 'feature_min_spread_fraction': 0.18,
    'feature_orb_features': 1200, 'feature_ratio': 0.68,
    'feature_min_matches': 20, 'feature_ransac_px': 3.0,
    'feature_min_descriptor_count': 20, 'novel_pixel_delta': 12.0,
    'input_min_dimension_px': 32, 'input_fov_deg_range': [20, 140],
    'seam_search_top_fraction': 0.53, 'seam_search_bottom_fraction': 0.84,
    'seam_horizontal_window_px': 11, 'seam_median_window_px': 13,
    'seam_above_offsets_px': [-5, -1], 'seam_below_offsets_px': [2, 6],
    'floor_color_bottom_fraction': 0.85, 'wall_color_top_fraction': 0.5,
    'min_trusted_area_m2': 0.1, 'max_boundary_rays': 32,
    'min_boundary_ray_count': 5,
    'initial_position_z_search_m': [0.35, 1.0, 0.05],
    'script_forward_step_m': 0.1, 'wall_probe_max_steps': 400,
    'floor_y_m': 0.0, 'camera_yaw_pitch_deg': [0.0, 0.0],
    'min_seam_denominator_px': 1.0, 'range_clip_epsilon_m': 1e-5,
    'floor_contact_epsilon_m': 1e-6, 'proxy_near_clip_m': 0.04,
    'proxy_sky_rgb': [38, 42, 48], 'proxy_wall_shade_range': [0.78, 1.0],
}

STAGE_VERSIONS = {
    'input': {'implementation': 'rgb-observation-reader', 'version': '1'},
    'scene': {'implementation': VERSION, 'version': '1'},
    'replay': {'implementation': 'upright-kinematic-boundary', 'version': '1'},
    'proxy': {'implementation': 'rgb-mesh-projection', 'version': '1'},
}

EXPECTED_OUTPUT_FILES = {
    'scene/scene.json', 'scene/visual.obj', 'replay.json',
    'proxy/initial.png', 'proxy/after.png',
}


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
    if not isinstance(manifest, dict):
        raise ValueError('RGB observation manifest must be an object')
    if manifest.get('schema') != 'pwm.rgb-observation.v1':
        raise ValueError('unsupported RGB observation schema')
    camera = manifest.get('camera')
    if not isinstance(camera, dict):
        raise ValueError('RGB observation camera must be an object')
    if camera.get('format') != 'RGB24' or camera.get('pose') != 'unknown':
        raise ValueError('expected RGB24 input with unknown pose')
    width, height = camera.get('width'), camera.get('height')
    fov = camera.get('fov_degrees')
    min_dimension = PARAMETERS['input_min_dimension_px']
    if not isinstance(width, int) or not isinstance(height, int) or width < min_dimension or height < min_dimension:
        raise ValueError('invalid camera dimensions')
    min_fov, max_fov = PARAMETERS['input_fov_deg_range']
    if not isinstance(fov, (int, float)) or not min_fov <= fov <= max_fov:
        raise ValueError('invalid horizontal camera FOV')
    frames = manifest.get('frames')
    if not isinstance(frames, list) or len(frames) < 1:
        raise ValueError('input needs at least one RGB frame')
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
    horizontal_window = PARAMETERS['seam_horizontal_window_px']
    horizontal_radius = horizontal_window // 2
    padded = np.pad(color, ((0, 0), (horizontal_radius, horizontal_radius), (0, 0)), mode='edge')
    smoothed = np.stack([padded[:, offset:offset + width]
                         for offset in range(horizontal_window)]).mean(axis=0)
    low = int(height * PARAMETERS['seam_search_top_fraction'])
    high = int(height * PARAMETERS['seam_search_bottom_fraction'])
    above_start, above_end = PARAMETERS['seam_above_offsets_px']
    below_start, below_end = PARAMETERS['seam_below_offsets_px']
    score = np.zeros((high - low, width), dtype=np.float32)
    for index, row in enumerate(range(low, high)):
        above = smoothed[row + above_start:row + above_end].mean(axis=0)
        below = smoothed[row + below_start:row + below_end].mean(axis=0)
        score[index] = np.linalg.norm(above - below, axis=1)
    choices = score.argmax(axis=0)
    edge = choices + low
    strength = score[choices, np.arange(width)]
    # Median across neighboring rays suppresses props and isolated texture.
    median_window = PARAMETERS['seam_median_window_px']
    median_radius = median_window // 2
    padded_edge = np.pad(edge, (median_radius, median_radius), mode='edge')
    edge = np.median(np.stack([padded_edge[i:i + width]
                               for i in range(median_window)]), axis=0).astype(int)
    floor_fraction = float(np.mean((height - edge) / height))
    contrast = float(np.median(strength))
    valid_columns = (strength >= MIN_SEAM_CONTRAST) & ((height - edge) / height >= MIN_FLOOR_FRACTION)
    return edge, {'floor_fraction': floor_fraction, 'median_seam_contrast': contrast,
                  'credible': floor_fraction >= MIN_FLOOR_FRACTION and contrast >= MIN_SEAM_CONTRAST}, valid_columns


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
        if area < PARAMETERS['translation_min_overlap_fraction']:
            continue
        delta = np.abs(anchor[target].astype(np.float32) - other[source].astype(np.float32))
        error = float(np.mean(delta))
        novel = float(np.mean(np.mean(delta, axis=2) > PARAMETERS['novel_pixel_delta']))
        correlation = texture_correlation(anchor[target], other[source])
        if best is None or error < best['rgb_mae']:
            best = {'method': 'phase_translation', 'dx_px': x_shift, 'dy_px': y_shift,
                    'overlap_fraction': area, 'rgb_mae': error, 'novel_fraction': novel,
                    'texture_correlation': correlation}
    if (best is None or best['rgb_mae'] > PARAMETERS['translation_max_rgb_mae']
            or best['rgb_mae'] < MIN_VIEW_NOVEL_MAE
            or best['novel_fraction'] < MIN_VIEW_NOVEL_FRACTION
            or best['texture_correlation'] < MIN_TEXTURE_CORRELATION):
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
    detector = cv2.ORB_create(nfeatures=PARAMETERS['feature_orb_features'])
    points_a, desc_a = detector.detectAndCompute(gray_a, None)
    points_b, desc_b = detector.detectAndCompute(gray_b, None)
    if (desc_a is None or desc_b is None
            or len(desc_a) < PARAMETERS['feature_min_descriptor_count']
            or len(desc_b) < PARAMETERS['feature_min_descriptor_count']):
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_b, desc_a, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2
            and pair[0].distance < PARAMETERS['feature_ratio'] * pair[1].distance]
    if len(good) < PARAMETERS['feature_min_matches']:
        return None
    src = np.float32([points_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([points_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    cv2.setRNGSeed(0)
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, PARAMETERS['feature_ransac_px'])
    if matrix is None or inliers is None or int(inliers.sum()) < PARAMETERS['feature_min_inliers']:
        return None
    matched = dst[inliers.ravel() > 0].reshape(-1, 2)
    if (np.ptp(matched[:, 0]) < anchor.shape[1] * PARAMETERS['feature_min_spread_fraction']
            or np.ptp(matched[:, 1]) < anchor.shape[0] * PARAMETERS['feature_min_spread_fraction']):
        return None
    height, width = gray_a.shape
    warped = cv2.warpPerspective(other, matrix, (width, height))
    support = cv2.warpPerspective(np.ones((height, width), dtype=np.uint8), matrix,
                                  (width, height)) > 0
    overlap = float(np.mean(support))
    if overlap < PARAMETERS['feature_min_overlap_fraction']:
        return None
    delta = np.abs(anchor[support].astype(float) - warped[support].astype(float))
    error = float(np.mean(delta))
    novel = float(np.mean(np.mean(delta, axis=1) > PARAMETERS['novel_pixel_delta']))
    texture = texture_correlation(anchor[support].reshape(1, -1, 3), warped[support].reshape(1, -1, 3))
    if (error > PARAMETERS['feature_max_rgb_mae'] or error < MIN_VIEW_NOVEL_MAE
            or novel < MIN_VIEW_NOVEL_FRACTION
            or texture < PARAMETERS['feature_min_texture_correlation']):
        return None
    return {'method': 'orb_homography', 'matrix': matrix.tolist(),
            'inliers': int(inliers.sum()), 'matches': len(good),
            'overlap_fraction': overlap, 'rgb_mae': error, 'novel_fraction': novel,
            'texture_correlation': texture}


def aligned_floor_mask(edge, valid_columns, registration, height, width):
    source = (np.arange(height)[:, None] >= edge[None, :]) & valid_columns[None, :]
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
    choices = [index for index, (_, metrics, _) in enumerate(per_view) if metrics['credible']]
    if not choices:
        raise ValueError('no RGB view has a credible visible floor/wall seam')
    if len(images) == 1:
        anchor_index = choices[0]
        anchor_edge, anchor_metrics, anchor_valid = per_view[anchor_index]
        anchor = images[anchor_index]
        mode = 'single_rgb_floor_seam'
        agreement = ((np.arange(height)[:, None] >= anchor_edge[None, :]) & anchor_valid[None, :]).astype(np.uint8)
        contributors = [manifest['frames'][anchor_index]['file']]
        view_records = [{'frame': contributors[0], 'role': 'anchor', **anchor_metrics}]
    else:
        mode = 'registered_multiview_floor_seam'
    registrations = {}
    if len(images) > 1:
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
        anchor_edge, anchor_metrics, anchor_valid = per_view[anchor_index]
        anchor = images[anchor_index]
        anchor_mask = (np.arange(height)[:, None] >= anchor_edge[None, :]) & anchor_valid[None, :]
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
            aligned, valid = aligned_floor_mask(per_view[index][0], per_view[index][2],
                                                registration, height, width)
            agreement += (anchor_mask & aligned & valid).astype(np.uint8)
            contributors.append(name)
            view_records.append({'frame': name, 'role': 'contributor', 'registration': registration, **metrics})
        if len(contributors) < MIN_REGISTERED_VIEWS:
            raise ValueError('fewer than two credible RGB views registered; metric fusion unavailable')
    # Only image rays where another view agrees (or the sole view supports a
    # credible seam) are accepted. The single-view patch is deliberately local.
    if len(images) > 1:
        supported = np.asarray([
            bool(np.any(agreement[row:min(height, row + SEAM_SUPPORT_ROWS), column]))
            for column, row in enumerate(anchor_edge)], dtype=bool)
    else:
        supported = anchor_valid
    groups = np.split(np.flatnonzero(supported), np.flatnonzero(np.diff(np.flatnonzero(supported)) > 1) + 1)
    valid_columns = max(groups, key=len) if groups else np.array([], dtype=int)
    if len(valid_columns) < width * MIN_COLUMN_SUPPORT_FRACTION:
        raise ValueError('registered views do not support enough common floor area')
    left, right = int(valid_columns[0]), int(valid_columns[-1])
    fx = width / (2 * math.tan(math.radians(manifest['camera']['fov_degrees']) / 2))
    fy = fx
    cx, cy = width / 2, height / 2
    rays = []
    step = max(1, width // PARAMETERS['max_boundary_rays'])
    columns = list(range(left, right + 1, step))
    if columns[-1] != right:
        columns.append(right)
    for column in columns:
        accepted = np.flatnonzero(agreement[:, column])
        if len(accepted) == 0:
            continue
        edge = max(int(anchor_edge[column]), int(accepted[0]))
        denominator = max(PARAMETERS['min_seam_denominator_px'], edge - cy)
        range_m = min(MAX_RANGE_M, EYE_HEIGHT_M * fy / denominator)
        x = (column - cx) * range_m / fx
        rays.append({'column': column, 'edge_row': edge, 'x_m': round(x, 5),
                     'z_m': round(range_m, 5),
                     'range_clipped': range_m >= MAX_RANGE_M - PARAMETERS['range_clip_epsilon_m']})
    if len(rays) < PARAMETERS['min_boundary_ray_count']:
        raise ValueError('insufficient supported floor rays')
    # Shrink single-image support to account for unknown pose and uncorroborated
    # seam/range estimates. The resulting footprint is a conservative proxy.
    if len(images) == 1:
        shrink = PLAYER_RADIUS_M * 2
        bounded = []
        for ray in rays:
            radial = math.hypot(ray['x_m'], ray['z_m'])
            # One view cannot triangulate depth. Keep only a near-camera fan
            # within two eye heights, even when the seam implies a distant wall.
            reach = min(max(0.0, radial - shrink), PARAMETERS['single_view_max_range_m'])
            scale = reach / radial if radial else 0.0
            bounded.append({**ray, 'x_m': round(ray['x_m'] * scale, 5),
                            'z_m': round(ray['z_m'] * scale, 5),
                            'range_clipped': ray['range_clipped'] or
                            radial - shrink > PARAMETERS['single_view_max_range_m']})
        rays = bounded
    polygon = [[0.0, 0.0]] + [[ray['x_m'], ray['z_m']] for ray in rays]
    area = abs(sum(polygon[i][0] * polygon[(i + 1) % len(polygon)][1] -
                   polygon[(i + 1) % len(polygon)][0] * polygon[i][1]
                   for i in range(len(polygon))) / 2)
    if area < PARAMETERS['min_trusted_area_m2']:
        raise ValueError('trusted RGB floor patch is too small')
    name = manifest['frames'][anchor_index]['file']
    wall = np.median(anchor[:max(1, int(height * PARAMETERS['wall_color_top_fraction'])),
                            left:right + 1], axis=(0, 1)).astype(int).tolist()
    floor = np.median(anchor[int(height * PARAMETERS['floor_color_bottom_fraction']):,
                             left:right + 1], axis=(0, 1)).astype(int).tolist()
    measured_walls = [[[rays[i]['x_m'], rays[i]['z_m']],
                       [rays[i + 1]['x_m'], rays[i + 1]['z_m']]]
                      for i in range(len(rays) - 1)
                      if not rays[i]['range_clipped'] and not rays[i + 1]['range_clipped']]
    visual_walls = [[[rays[i]['x_m'], rays[i]['z_m']],
                     [rays[i + 1]['x_m'], rays[i + 1]['z_m']]]
                    for i in range(len(rays) - 1)]
    if not measured_walls and len(images) > 1:
        raise ValueError('no measured wall within the configured RGB range')
    return {'schema': SCHEMA, 'implementation': VERSION,
            'coordinate_frame': 'anchor_camera_ground_m; +z forward, +x right, +y up',
            'camera': {'pose_source': 'eye_height_prior_and_rgb', 'position_m': [0, EYE_HEIGHT_M, 0],
                       'yaw_deg': PARAMETERS['camera_yaw_pitch_deg'][0],
                       'pitch_deg': PARAMETERS['camera_yaw_pitch_deg'][1],
                       'fov_degrees': manifest['camera']['fov_degrees'],
                       'image_width': width, 'image_height': height},
            'scale_prior': {'player_eye_height_m': EYE_HEIGHT_M, 'source': 'scene_independent_prior',
                            'metric_depth_available': False},
            'player_prior': {'radius_m': PLAYER_RADIUS_M, 'gravity_m_s2': GRAVITY_M_S2,
                             'move_dt_s': MOVE_DT_S, 'shape': 'upright_capsule_proxy'},
            'visual_geometry': {'type': 'floor_fan_and_wall_strip', 'mesh': 'visual.obj',
                                'floor_rgb': floor, 'wall_rgb': wall, 'wall_height_m': WALL_HEIGHT_M,
                                'wall_segments_m': visual_walls},
            'static_collision': {'type': 'floor_plane_and_radial_wall_segments',
                                 'floor_y_m': PARAMETERS['floor_y_m'],
                                 'floor_polygon_xz_m': polygon,
                                 'wall_segments_m': [] if len(images) == 1 else measured_walls,
                                 'dynamic_mass': None},
            'trusted_extent': {'polygon_xz_m': polygon, 'area_m2': round(area, 5),
                               'source': mode,
                               'unobserved_outside': True},
            'evidence': {'anchor_view': name, 'contributing_views': contributors,
                         'view_decisions': view_records, 'boundary_rays': rays,
                         'limitations': ['camera translation and absolute depth are unobserved',
                                         'registered overlap supports only an anchor-local floor patch',
                                         'clipped rays are interaction boundaries, not measured walls',
                                         'single RGB scale and pose use fixed priors; extent is shrunk by two player radii',
                                         'single RGB interaction rays are capped at two prior eye heights',
                                         'single-view walls are not collision-certified']}}


def write_obj(scene, path=None):
    rays = scene['evidence']['boundary_rays']
    floor = [value / 255 for value in scene['visual_geometry']['floor_rgb']]
    wall = [value / 255 for value in scene['visual_geometry']['wall_rgb']]
    floor_y = scene['static_collision']['floor_y_m']
    wall_top = floor_y + scene['visual_geometry']['wall_height_m']
    lines = ['# RGB-derived local floor and wall; colors are vertex RGB']
    lines.append(f'v 0 {floor_y} 0 {floor[0]:.5f} {floor[1]:.5f} {floor[2]:.5f}')
    for ray in rays:
        lines.append(f'v {ray["x_m"]} {floor_y} {ray["z_m"]} {floor[0]:.5f} {floor[1]:.5f} {floor[2]:.5f}')
    for index in range(len(rays) - 1):
        lines.append(f'f 1 {index + 2} {index + 3}')
    first_wall = len(rays) + 2
    for ray in rays:
        lines.append(f'v {ray["x_m"]} {floor_y} {ray["z_m"]} {wall[0]:.5f} {wall[1]:.5f} {wall[2]:.5f}')
        lines.append(f'v {ray["x_m"]} {wall_top} {ray["z_m"]} {wall[0]:.5f} {wall[1]:.5f} {wall[2]:.5f}')
    for index in range(len(rays) - 1):
        if rays[index]['range_clipped'] or rays[index + 1]['range_clipped']:
            continue
        a = first_wall + 2 * index
        lines.append(f'f {a} {a + 2} {a + 3}')
        lines.append(f'f {a} {a + 3} {a + 1}')
    content = '\n'.join(lines) + '\n'
    if path is not None:
        path.write_text(content)
    return content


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
    radius = scene['player_prior']['radius_m']
    for first, second in zip(polygon, polygon[1:] + polygon[:1]):
        if segment_distance(x, z, first, second) < radius:
            return False
    return True


def wall_contact(scene, x, z):
    radius = scene['player_prior']['radius_m']
    return any(segment_distance(x, z, first, second) <= radius
               for first, second in scene['static_collision']['wall_segments_m'])


def floor_contact(scene, x, foot_y, z):
    collision = scene['static_collision']
    return (point_inside(collision['floor_polygon_xz_m'], x, z)
            and foot_y <= collision['floor_y_m'] + PARAMETERS['floor_contact_epsilon_m'])


def move(scene, state, distance_m):
    x, foot_y, z = state['position_m']
    proposed_z = z + distance_m
    contact = None
    if wall_contact(scene, x, proposed_z):
        contact = 'measured_wall'
    elif not allowed(scene, x, proposed_z):
        contact = 'trusted_extent'
    else:
        z = proposed_z
    prior = scene['player_prior']
    velocity_y = state['velocity_y_m_s'] - prior['gravity_m_s2'] * prior['move_dt_s']
    foot_y += velocity_y * prior['move_dt_s']
    grounded = floor_contact(scene, x, foot_y, z)
    if grounded:
        foot_y = scene['static_collision']['floor_y_m']
        velocity_y = 0.0
    return ({**state, 'position_m': [round(x, 5), round(foot_y, 5), round(z, 5)],
             'velocity_y_m_s': round(velocity_y, 5), 'grounded': grounded}, contact)


def replay(scene):
    # Reloaded scene is the sole source of geometry here. Static environment
    # has no mass; the upright player is a kinematic vertical capsule proxy.
    search_start, search_end, search_step = PARAMETERS['initial_position_z_search_m']
    count = int(round((search_end - search_start) / search_step)) + 1
    initial_z = next((round(search_start + index * search_step, 5)
                      for index in range(count)
                      if allowed(scene, 0.0, search_start + index * search_step)), None)
    if initial_z is None:
        raise ValueError('no supported initial player footprint')
    foot_y = scene['static_collision']['floor_y_m']
    initial = {'position_m': [0.0, foot_y, initial_z],
               'yaw_deg': PARAMETERS['camera_yaw_pitch_deg'][0],
               'eye_height_m': scene['scale_prior']['player_eye_height_m'],
               'velocity_y_m_s': 0.0,
               'grounded': floor_contact(scene, 0.0, foot_y, initial_z), 'upright': True}
    if not initial['grounded']:
        raise ValueError('initial player has no collision floor support')
    forward_step = PARAMETERS['script_forward_step_m']
    after, contact = move(scene, initial, forward_step)
    if contact is not None:
        raise ValueError('trusted scene cannot support one forward movement step')
    if scene['trusted_extent']['source'] == 'single_rgb_floor_seam':
        return {'schema': 'pwm.indoor-static-replay.v1', 'player_shape': 'upright_capsule_proxy',
                'outcome': 'finite_success', 'player_radius_m': scene['player_prior']['radius_m'],
                'actions': [{'move_local_m': [0, forward_step],
                             'dt_s': scene['player_prior']['move_dt_s']}],
                'initial': initial, 'after': after, 'wall_probe_final_z_m': None,
                'wall_blocked': None, 'block_reason': None,
                'floor_supported': initial['grounded'] and after['grounded'],
                'contacts': [{'type': 'floor', 'stage': 'initial'},
                             {'type': 'floor', 'stage': 'after'}]}
    probe = after
    block_reason = None
    for _ in range(PARAMETERS['wall_probe_max_steps']):
        next_probe, block_reason = move(scene, probe, forward_step)
        if block_reason is not None:
            break
        probe = next_probe
    if block_reason != 'measured_wall':
        raise ValueError(f'no measured wall blocked the forward probe ({block_reason})')
    return {'schema': 'pwm.indoor-static-replay.v1', 'player_shape': 'upright_capsule_proxy',
            'outcome': 'finite_success',
            'player_radius_m': scene['player_prior']['radius_m'],
            'actions': [{'move_local_m': [0, forward_step], 'dt_s': scene['player_prior']['move_dt_s']}],
            'initial': initial, 'after': after, 'wall_probe_final_z_m': probe['position_m'][2],
            'wall_blocked': block_reason == 'measured_wall', 'block_reason': block_reason,
            'floor_supported': initial['grounded'] and after['grounded'],
            'contacts': [{'type': 'floor', 'stage': 'initial'}, {'type': 'floor', 'stage': 'after'},
                         {'type': 'measured_wall', 'stage': 'probe'}]}


def project(scene, x, y, z, camera_z):
    camera = scene['camera']
    width, height = camera['image_width'], camera['image_height']
    focal = width / (2 * math.tan(math.radians(camera['fov_degrees']) / 2))
    depth = z - camera_z
    if depth <= PARAMETERS['proxy_near_clip_m']:
        return None
    return (width / 2 + focal * x / depth,
            height / 2 - focal * (y - camera['position_m'][1]) / depth)


def render(scene, player):
    width, height = scene['camera']['image_width'], scene['camera']['image_height']
    picture = Image.new('RGB', (width, height), tuple(PARAMETERS['proxy_sky_rgb']))
    draw = ImageDraw.Draw(picture)
    floor_color = tuple(scene['visual_geometry']['floor_rgb'])
    wall_color = tuple(scene['visual_geometry']['wall_rgb'])
    draw.rectangle((0, height // 2, width, height), fill=floor_color)
    segments = scene['visual_geometry'].get('wall_segments_m',
                                            scene['static_collision']['wall_segments_m'])
    camera_z = player['position_m'][2]
    for index, (first, second) in enumerate(reversed(segments)):
        floor_y = scene['static_collision']['floor_y_m']
        wall_top = floor_y + scene['visual_geometry']['wall_height_m']
        corners = [project(scene, first[0], floor_y, first[1], camera_z),
                   project(scene, second[0], floor_y, second[1], camera_z),
                   project(scene, second[0], wall_top, second[1], camera_z),
                   project(scene, first[0], wall_top, first[1], camera_z)]
        if all(corner is not None for corner in corners):
            shade_min, shade_max = PARAMETERS['proxy_wall_shade_range']
            shade = shade_min + (shade_max - shade_min) * ((index % 4) / 3)
            color = tuple(int(value * shade) for value in wall_color)
            draw.polygon(corners, fill=color)
    return picture


def run(observations, output):
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory is not empty')
    output.mkdir(parents=True, exist_ok=True)
    chain = {'schema': 'pwm.indoor-static-chain.v1', 'status': 'running', 'stage': 'input',
             'implementation': VERSION, 'parameters': PARAMETERS,
             'stages': STAGE_VERSIONS,
             'inputs': {}, 'outputs': {}, 'timings_s': {}}
    started = time.perf_counter()
    try:
        tick = time.perf_counter()
        manifest, images, hashes = image_inputs(observations)
        chain['inputs'] = {'observation_directory': str(observations.resolve()),
                           'files_sha256': hashes, 'scene_version': manifest.get('scene_version'),
                           'camera': manifest['camera']}
        chain['timings_s']['input'] = time.perf_counter() - tick
        chain['stage'] = 'scene'
        tick = time.perf_counter()
        scene = infer_scene(manifest, images, hashes)
        chain['scale_prior'] = scene['scale_prior']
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
        render(reloaded, result['initial']).save(output / 'proxy' / 'initial.png')
        render(reloaded, result['after']).save(output / 'proxy' / 'after.png')
        chain['timings_s']['proxy'] = time.perf_counter() - tick
        chain['outputs'] = {str(path.relative_to(output)): sha256(path)
                            for path in output.rglob('*') if path.is_file() and path != output / 'chain.json'}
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
    try:
        chain = json.loads((output / 'chain.json').read_text())
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        return {'passed': False, 'outcome': 'unverified', 'checks': {'chain_manifest': False},
                'failure': None, 'reasons': {'chain_manifest': f'{type(exc).__name__}: {exc}'}}
    if not isinstance(chain, dict):
        return {'passed': False, 'outcome': 'unverified', 'checks': {'chain_manifest': False},
                'failure': None, 'reasons': {'chain_manifest': 'indoor chain manifest must be an object'}}
    checks = {}
    reasons = {}
    checks['chain_manifest'] = True
    checks['complete'] = chain.get('schema') == 'pwm.indoor-static-chain.v1' and chain.get('status') == 'complete'
    inputs = chain.get('inputs')
    inputs = inputs if isinstance(inputs, dict) else {}
    input_directory = inputs.get('observation_directory')
    input_root = Path(input_directory if isinstance(input_directory, str) else '/missing').resolve()
    input_hashes = inputs.get('files_sha256')
    input_hashes = input_hashes if isinstance(input_hashes, dict) else {}
    checks['input_hashes'] = (bool(input_hashes) and all(
        isinstance(name, str) and Path(name).name == name and isinstance(digest, str)
        and (input_root / name).is_file() and sha256(input_root / name) == digest
        for name, digest in input_hashes.items()))
    expected = chain.get('outputs')
    expected = expected if isinstance(expected, dict) else {}
    actual_files = {str(path.relative_to(output)) for path in output.rglob('*')
                    if path.is_file() and path != output / 'chain.json'}
    checks['output_hashes'] = (set(expected) == EXPECTED_OUTPUT_FILES
                                and actual_files == EXPECTED_OUTPUT_FILES
                                and all((output / name).is_file()
                                        and (output / name).resolve().is_relative_to(output)
                                        and isinstance(digest, str)
                                        and sha256(output / name) == digest for name, digest in expected.items()))
    stages = chain.get('stages', {})
    timings = chain.get('timings_s')
    timings = timings if isinstance(timings, dict) else {}
    scale_prior = chain.get('scale_prior')
    scale_prior = scale_prior if isinstance(scale_prior, dict) else {}
    checks['lineage'] = (stages == STAGE_VERSIONS
                         and all(name in timings and isinstance(timings[name], (int, float))
                                 and math.isfinite(timings[name]) and timings[name] >= 0
                                 for name in ('input', 'scene', 'replay', 'proxy', 'total'))
                         and sum(timings.get(name, 0) for name in ('input', 'scene', 'replay', 'proxy'))
                         <= timings.get('total', -1) + 1e-6
                         and chain.get('parameters') == PARAMETERS
                         and inputs.get('scene_version') is not None
                         and isinstance(inputs.get('camera'), dict)
                         and scale_prior.get('source') == 'scene_independent_prior')
    for name in ('scene_contract', 'rgb_scene_lineage', 'visual_mesh_lineage',
                 'replay_consistency', 'player_move',
                 'proxy_rgb', 'proxy_lineage', 'floor_support'):
        checks[name] = False
    wall_collision_verified = False
    single_view = False
    if checks['complete'] and checks['output_hashes']:
        try:
            scene = json.loads((output / 'scene' / 'scene.json').read_text())
            replay_data = json.loads((output / 'replay.json').read_text())
            single_view = scene.get('trusted_extent', {}).get('source') == 'single_rgb_floor_seam'
            checks['scene_contract'] = (scene.get('schema') == SCHEMA and
                                        len(scene['evidence']['contributing_views']) >= (1 if single_view else 2) and
                                        scene['trusted_extent']['area_m2'] > 0 and
                                        (single_view or bool(scene['static_collision']['wall_segments_m'])) and
                                        scene['scale_prior'] == chain.get('scale_prior'))
            if checks['input_hashes']:
                try:
                    original_manifest, original_images, original_hashes = image_inputs(input_root)
                    checks['input_hashes'] = original_hashes == input_hashes
                    if checks['input_hashes']:
                        reconstructed = infer_scene(original_manifest, original_images, original_hashes)
                        checks['rgb_scene_lineage'] = reconstructed == scene
                    else:
                        reasons['input_hashes'] = 'recorded input hash set differs from RGB observation package'
                    if checks['input_hashes'] and not checks['rgb_scene_lineage']:
                        reasons['rgb_scene_lineage'] = 'saved scene differs from deterministic RGB inference'
                except Exception as exc:
                    reasons['rgb_scene_lineage'] = f'RGB inference cannot be reproduced: {type(exc).__name__}: {exc}'
            else:
                reasons['rgb_scene_lineage'] = 'RGB inputs missing or hashes changed'
            checks['visual_mesh_lineage'] = ((output / 'scene' / 'visual.obj').read_text() == write_obj(scene))
            expected_replay = replay(scene)
            checks['replay_consistency'] = replay_data == expected_replay
            checks['player_move'] = (replay_data['after']['position_m'] != replay_data['initial']['position_m']
                                     and allowed(scene, *replay_data['after']['position_m'][::2]))
            forward_step = PARAMETERS['script_forward_step_m']
            floor_ok = (replay_data['floor_supported'] and
                        floor_contact(scene, *replay_data['after']['position_m']))
            checks['floor_support'] = bool(floor_ok and replay_data.get('outcome') == 'finite_success')
            if not single_view:
                wall_collision_verified = (replay_data['wall_blocked']
                                            and replay_data['block_reason'] == 'measured_wall'
                                            and wall_contact(scene, 0, replay_data['wall_probe_final_z_m'] + forward_step))
                checks['wall_collision'] = wall_collision_verified
            proxy_matches = []
            rgb_valid = []
            for name in ('initial', 'after'):
                with Image.open(output / 'proxy' / f'{name}.png') as image:
                    rgb_valid.append(image.mode == 'RGB' and image.size == (
                        scene['camera']['image_width'], scene['camera']['image_height']))
                    proxy_matches.append(np.array_equal(np.asarray(image),
                                                        np.asarray(render(scene, replay_data[name]))))
            checks['proxy_rgb'] = all(rgb_valid)
            checks['proxy_lineage'] = all(proxy_matches)
        except Exception as exc:
            reasons['replay_or_proxy'] = f'malformed or unreadable artifacts: {type(exc).__name__}: {exc}'
            checks['artifact_validation'] = False
    else:
        checks['floor_support'] = False
    passed = bool(checks) and all(checks.values())
    failure = chain.get('failure') if isinstance(chain.get('failure'), dict) else None
    verified_failure = None
    if chain.get('status') == 'failed' and checks['input_hashes']:
        # Authenticate a stage failure by replaying the deterministic producer
        # from the hashed observation package. Mutable failure metadata alone
        # is never evidence of scene or collision failure.
        try:
            manifest, images, hashes = image_inputs(input_root)
            if hashes == input_hashes:
                try:
                    replay_scene = infer_scene(manifest, images, hashes)
                except Exception:
                    verified_failure = 'scene'
                else:
                    scene_artifact = output / 'scene' / 'scene.json'
                    if scene_artifact.is_file():
                        try:
                            saved_scene = json.loads(scene_artifact.read_text())
                        except Exception:
                            verified_failure = 'unverified'
                        if verified_failure is None and saved_scene != replay_scene:
                            verified_failure = 'unverified'
                    if verified_failure is None:
                        try:
                            replay(replay_scene)
                        except Exception:
                            verified_failure = 'replay'
        except Exception:
            verified_failure = 'unverified'
    outcome = ('finite_success' if passed else
               'collision_failure' if verified_failure == 'replay' else
               'scene_failure' if verified_failure == 'scene' else 'unverified')
    evidence = {'floor_supported_move': bool(checks.get('floor_support')),
                'wall_collision': ('verified' if wall_collision_verified else
                                   'not_certified_single_view' if single_view
                                   else 'not_verified')}
    report = {'passed': passed, 'outcome': outcome, 'checks': checks,
              'failure': failure, 'verified_failure_stage': verified_failure,
              'evidence': evidence, 'reasons': reasons}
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
