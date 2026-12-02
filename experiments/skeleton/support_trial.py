"""Compare saved pilot scenes with experimental measured-support extension.

Example: python support_trial.py /path/to/attempt12-copy --radius 40
This reads saved DA3, subject masks, and scenes; it writes no artifacts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from extended_support import extend_measured_support
from scene_support import select_support_plane


def connected_to_subject(mask, cell_m, origin_x, subject_xy):
    """Four-connected component nearest the subject's grid position."""
    from collections import deque
    cells = np.argwhere(mask)
    if not len(cells):
        return np.zeros_like(mask, dtype=bool)
    distances = ((origin_x + cells[:, 1] * cell_m - subject_xy[0])**2 +
                 (cells[:, 0] * cell_m - subject_xy[1])**2)
    start = tuple(cells[np.argmin(distances)])
    result = np.zeros_like(mask, dtype=bool)
    result[start] = True
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for nr, nc in ((row-1,col), (row+1,col), (row,col-1), (row,col+1)):
            if (0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1]
                    and mask[nr,nc] and not result[nr,nc]):
                result[nr,nc] = True
                queue.append((nr,nc))
    return result


def connected_mesh_quads(vertices, cell_m, origin_x, subject_xy, heights=None,
                         max_step_m=None):
    """Match scene.py's four-supported-corners rule before measuring range."""
    quads = (vertices[:-1,:-1] & vertices[1:,:-1] &
             vertices[:-1,1:] & vertices[1:,1:])
    if max_step_m is not None:
        if heights is None:
            raise ValueError('height continuity requires measured heights')
        step_x = np.abs(heights[:,1:] - heights[:,:-1])
        step_y = np.abs(heights[1:,:] - heights[:-1,:])
        max_step = np.maximum.reduce((step_x[:-1], step_x[1:],
                                      step_y[:,:-1], step_y[:,1:]))
        quads &= np.isfinite(max_step) & (max_step <= max_step_m)
    return connected_to_subject(
        quads, cell_m, origin_x + cell_m/2,
        (subject_xy[0], subject_xy[1] - cell_m/2))


def evaluate(case, radius_m):
    saved = case / 'automatic'
    scene = json.loads((saved/'run/scene.json').read_text())
    heightmap = np.load(saved/'run/heightmap.npz')
    old_cell = scene['ground']['cell_m']
    old_mask = heightmap['traversable'].astype(bool)
    old_origin = -(old_mask.shape[1]-1) * old_cell / 2
    subject_xy = scene['car']['initial_position_m'][:2]
    old_connected = connected_to_subject(old_mask, old_cell, old_origin, subject_xy)
    old_quads = connected_mesh_quads(old_mask, old_cell, old_origin, subject_xy)

    prediction = np.load(saved/'observation/inputs/prediction.npz')
    depth = prediction['depth'][0]
    intrinsics = prediction['intrinsics'][0]
    height, width = depth.shape
    subject = np.asarray(Image.open(saved/'observation/inputs/car_mask.png').convert('L').resize(
        (width, height), Image.Resampling.NEAREST)) > 127
    row, col = np.indices(depth.shape)
    xx = (col-intrinsics[0,2]) / intrinsics[0,0] * depth
    yy = depth
    zz = -(row-intrinsics[1,2]) / intrinsics[1,1] * depth
    extent = scene['sector']['extent_evidence']
    cap = extent.get('resource_radius_limit_m', scene['sector']['radius_m'])
    minimum_depth = 0 if extent['method'].startswith('visible support') else 2
    eligible = (~subject & np.isfinite(depth) &
                (depth > minimum_depth) & (depth < cap))
    tolerance = scene['ground']['heightmap_method']['ground_inlier_m']
    coeff, plane_support, _ = select_support_plane(
        xx, yy, zz, eligible, subject, tolerance)
    if not np.allclose(coeff, scene['ground']['plane_z_ax_by_c'], atol=1e-4):
        raise ValueError(f'{case.name}: saved support plane was not reproduced')
    normal = np.array([-coeff[0], -coeff[1], 1.0])
    normal /= np.linalg.norm(normal)
    forward = np.array([0.0, 1.0, 0.0])
    forward -= forward.dot(normal) * normal
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, normal)
    points = np.stack((xx, yy, zz), axis=-1)
    world_x, world_y, world_z = points @ right, points @ forward, points @ normal
    core = plane_support & (depth <= scene['ground']['heightmap_method']['near_depth_m'])
    cell_m = max(old_cell, 2 * radius_m / 160)
    observed, trial_z, diagnostics = extend_measured_support(
        world_x, world_y, world_z, eligible & (depth <= radius_m), core,
        radius_m=radius_m, cell_m=cell_m, anchor_xy=subject_xy)
    # The saved scene already supplies a verified contact footprint and nearby
    # support. A new layer must preserve these cells instead of replacing them.
    new_origin = -(observed.shape[1]-1) * cell_m / 2
    prior_rows, prior_cols = np.where(old_connected)
    mapped_rows = np.rint(prior_rows * old_cell / cell_m).astype(int)
    mapped_cols = np.rint((old_origin + prior_cols * old_cell - new_origin) / cell_m).astype(int)
    inside = ((mapped_rows >= 0) & (mapped_rows < observed.shape[0]) &
              (mapped_cols >= 0) & (mapped_cols < observed.shape[1]))
    observed[mapped_rows[inside], mapped_cols[inside]] = True
    saved_z = heightmap['ground_z_exact_m']
    trial_z[mapped_rows[inside], mapped_cols[inside]] = saved_z[prior_rows[inside], prior_cols[inside]]
    observed = connected_to_subject(observed, cell_m, new_origin, subject_xy)
    old_rows = np.where(old_connected)[0]
    new_rows = np.where(observed)[0]
    step_x = np.abs(trial_z[:,1:] - trial_z[:,:-1])
    step_y = np.abs(trial_z[1:,:] - trial_z[:-1,:])
    quad_step = np.maximum.reduce((step_x[:-1], step_x[1:], step_y[:,:-1], step_y[:,1:]))
    raw_quads = (observed[:-1,:-1] & observed[1:,:-1] &
                 observed[:-1,1:] & observed[1:,1:])
    steep_quads = int((raw_quads & (quad_step > .18)).sum())
    new_quads = connected_mesh_quads(
        observed, cell_m, new_origin, subject_xy, trial_z, .18)
    old_quad_rows = np.where(old_quads)[0]
    new_quad_rows = np.where(new_quads)[0]
    mesh_steps = quad_step[new_quads]
    old_step_x = np.abs(saved_z[:,1:] - saved_z[:,:-1])
    old_step_y = np.abs(saved_z[1:,:] - saved_z[:-1,:])
    old_quad_step = np.maximum.reduce((old_step_x[:-1], old_step_x[1:],
                                       old_step_y[:,:-1], old_step_y[:,1:]))
    return {
        'image': case.name,
        'saved_connected_area_m2': round(float(old_connected.sum() * old_cell**2), 1),
        'trial_connected_area_m2': round(float(observed.sum() * cell_m**2), 1),
        'saved_forward_from_subject_m': round(float(old_rows.max() * old_cell - subject_xy[1]), 1),
        'trial_forward_from_subject_m': round(float(new_rows.max() * cell_m - subject_xy[1]), 1),
        'saved_connected_mesh_area_m2': round(float(old_quads.sum() * old_cell**2), 1),
        'trial_connected_mesh_area_m2': round(float(new_quads.sum() * cell_m**2), 1),
        'saved_mesh_forward_from_subject_m': round(float((old_quad_rows.max()+1) * old_cell - subject_xy[1]), 1) if len(old_quad_rows) else None,
        'trial_mesh_forward_from_subject_m': round(float((new_quad_rows.max()+1) * cell_m - subject_xy[1]), 1) if len(new_quad_rows) else None,
        'trial_mesh_step_p95_m': round(float(np.quantile(mesh_steps, .95)), 3) if len(mesh_steps) else None,
        'trial_mesh_step_max_m': round(float(mesh_steps.max()), 3) if len(mesh_steps) else None,
        'trial_mesh_rejected_steep_quads': steep_quads,
        'saved_mesh_quads_step_gt_18cm': int((old_quad_step[old_quads] > .18).sum()),
        **diagnostics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved_cases', type=Path)
    parser.add_argument('--radius', type=float, default=40)
    args = parser.parse_args()
    if not 0 < args.radius <= 100:
        parser.error('--radius must be in (0, 100]')
    for case in sorted(args.saved_cases.iterdir()):
        if (case/'automatic/run/scene.json').is_file():
            print(json.dumps(evaluate(case, args.radius), sort_keys=True))


if __name__ == '__main__':
    main()
