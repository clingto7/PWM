"""Experimental, evidence-based extension of measured ground support.

This module works in the ground-aligned world frame used by scene.py. It does
not infer a surface in unobserved cells: every promoted cell must contain DA3
points with a small vertical spread and connect to the existing support by a
height-continuous path.
"""
from collections import deque

import numpy as np


def extend_measured_support(x, y, z, valid, core, *, radius_m, cell_m,
                            min_points=3, max_spread_m=.18,
                            max_step_m=.18, anchor_xy=None):
    """Return (observed cells, heights, diagnostics) on a camera-centered grid.

    ``core`` contains the already selected subject-adjacent support pixels.
    Its cells anchor a four-connected flood fill through other measured cells.
    ``valid`` may cover a wider depth range, but no extrapolated cells enter
    the result. ``anchor_xy`` restricts the result to the subject-connected
    component. The caller must still apply its view-sector and subject masks.
    """
    x, y, z, valid, core = map(np.asarray, (x, y, z, valid, core))
    if not (x.shape == y.shape == z.shape == valid.shape == core.shape):
        raise ValueError('point and mask shapes differ')
    if radius_m <= 0 or cell_m <= 0 or min_points < 1:
        raise ValueError('invalid support grid parameters')
    n = int(np.ceil(2 * radius_m / cell_m)) + 1
    origin_x = -(n-1) * cell_m / 2
    finite = valid.astype(bool) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    finite &= (y > 0) & (x*x + y*y <= radius_m*radius_m)
    row = np.rint(y[finite] / cell_m).astype(np.intp)
    col = np.rint((x[finite] - origin_x) / cell_m).astype(np.intp)
    heights = z[finite]
    inside = (row >= 0) & (row < n) & (col >= 0) & (col < n)
    row, col, heights = row[inside], col[inside], heights[inside]
    counts = np.zeros((n, n), dtype=np.int32)
    median = np.full((n, n), np.nan, dtype=np.float64)
    spread = np.full((n, n), np.inf, dtype=np.float64)
    if len(row):
        flat = row * n + col
        order = np.lexsort((heights, flat))
        flat, heights = flat[order], heights[order]
        starts = np.r_[0, np.flatnonzero(np.diff(flat)) + 1]
        ends = np.r_[starts[1:], len(flat)]
        sizes = ends - starts
        ids = flat[starts]
        counts.ravel()[ids] = sizes
        median.ravel()[ids] = heights[starts + sizes // 2]
        spread.ravel()[ids] = (heights[starts + (sizes * .9).astype(int)] -
                              heights[starts + (sizes * .1).astype(int)])
    candidates = (counts >= min_points) & (spread <= max_spread_m)
    core_grid = np.zeros((n, n), dtype=bool)
    core_valid = core.astype(bool) & finite
    cr = np.rint(y[core_valid] / cell_m).astype(np.intp)
    cc = np.rint((x[core_valid] - origin_x) / cell_m).astype(np.intp)
    ci = (cr >= 0) & (cr < n) & (cc >= 0) & (cc < n)
    core_grid[cr[ci], cc[ci]] = True
    core_grid &= candidates
    observed = core_grid.copy()
    queue = deque(map(tuple, np.argwhere(core_grid)))
    while queue:
        r, c = queue.popleft()
        for nr, nc in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            if (0 <= nr < n and 0 <= nc < n and candidates[nr,nc]
                    and not observed[nr,nc]
                    and abs(median[nr,nc] - median[r,c]) <= max_step_m):
                observed[nr,nc] = True
                queue.append((nr,nc))
    dropped_islands = 0
    if anchor_xy is not None and observed.any():
        seeds = np.argwhere(core_grid)
        if not len(seeds):
            observed[:] = False
        else:
            anchor_x, anchor_y = anchor_xy
            distance = ((origin_x + seeds[:,1] * cell_m - anchor_x)**2 +
                        (seeds[:,0] * cell_m - anchor_y)**2)
            start = tuple(seeds[np.argmin(distance)])
            connected = np.zeros_like(observed)
            connected[start] = True
            queue = deque([start])
            while queue:
                r, c = queue.popleft()
                for nr, nc in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
                    if (0 <= nr < n and 0 <= nc < n and observed[nr,nc]
                            and not connected[nr,nc]):
                        connected[nr,nc] = True
                        queue.append((nr,nc))
            dropped_islands = int((observed & ~connected).sum())
            observed = connected
    return observed, median, {
        'core_cells': int(core_grid.sum()),
        'candidate_cells': int(candidates.sum()),
        'promoted_cells': int((observed & ~core_grid).sum()),
        'disconnected_or_steep_cells': int((candidates & ~observed).sum()),
        'dropped_island_cells': dropped_islands,
        'grid_cell_m': float(cell_m),
        'grid_radius_m': float(radius_m),
    }
