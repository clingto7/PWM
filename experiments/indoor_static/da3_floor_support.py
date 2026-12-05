"""Deterministic floor-plane fit and observed support evidence for DA3 frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from .da3_geometry import backproject_depth, camera_centers_shared_world, camera_to_shared_world
except ImportError:  # unittest discovery with -s experiments/indoor_static
    from da3_geometry import backproject_depth, camera_centers_shared_world, camera_to_shared_world


def _dot_points(points: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Project rows onto a vector without NumPy's problematic matmul path."""
    return points[:, 0] * vector[0] + points[:, 1] * vector[1] + points[:, 2] * vector[2]


@dataclass(frozen=True)
class FloorSupport:
    """Observed floor plane and per-frame evidence, in calibrated shared coordinates."""

    plane: np.ndarray  # unit normal and offset: n dot x + d = 0
    valid_point_count: int
    inlier_count: int
    residual_median: float
    residual_p95: float
    model_camera_height: float
    scale: float
    frames: tuple[dict, ...]


def fit_floor_support(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    *,
    grid_size: float = 0.5,
    seed: int = 0,
    exclude_masks: np.ndarray | None = None,
) -> FloorSupport:
    """Fit visible floor from DA3 arrays; evidence includes only observed pixels.

    Candidates are restricted to the lower 45% of each image and depths under
    12 DA3 units. RANSAC accepts planes within 25 degrees of vertical-up and
    uses a 4 cm residual threshold. Scale is fixed by the 1.6 m eye-height prior.
    """
    depth = np.asarray(depth, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if depth.ndim != 3 or depth.shape[0] == 0 or intrinsics.shape != (len(depth), 3, 3):
        raise ValueError("depth and intrinsics must have matching non-empty frame dimensions")
    if grid_size <= 0 or not np.isfinite(grid_size):
        raise ValueError("grid_size must be finite and positive")
    if exclude_masks is not None and (exclude_masks.shape != depth.shape or exclude_masks.dtype != bool):
        raise ValueError("excluded pixels must be a boolean mask matching DA3 depth")

    camera_points_by_frame, masks, counts = [], [], []
    height, width = depth.shape[1:]
    for image, k in zip(depth, intrinsics):
        camera_points, valid = backproject_depth(image, k)
        camera_points_by_frame.append(camera_points)
        masks.append(valid)
        counts.append(len(camera_points))

    # Pad the variable valid-pixel counts so the shared transform always uses
    # frame 0 as its common anchor, just like camera_centers_shared_world.
    max_count = max(counts, default=0)
    padded = np.zeros((len(counts), max_count, 3), dtype=np.float64)
    for frame, camera_points in enumerate(camera_points_by_frame):
        padded[frame, :len(camera_points)] = camera_points
    transformed = camera_to_shared_world(padded, extrinsics)

    candidate_points, candidate_pixels = [], []
    for frame, (image, valid, count) in enumerate(zip(depth, masks, counts)):
        shared = transformed[frame, :count]
        rows, cols = np.nonzero(valid)
        lower = rows >= int(height * 0.55)
        near = image[rows, cols] <= 12.0
        excluded = (exclude_masks[frame, rows, cols] if exclude_masks is not None
                    else np.zeros(len(rows), dtype=bool))
        keep = lower & near & ~excluded & np.isfinite(shared).all(axis=1)
        candidate_points.append(shared[keep])
        candidate_pixels.append(np.stack((cols[keep], rows[keep]), axis=1))
    camera_centers = camera_centers_shared_world(extrinsics)
    points = np.concatenate(candidate_points, axis=0)
    if len(points) < 30:
        raise ValueError("no trustworthy floor: fewer than 30 lower-image near-depth samples")

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(512):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if not np.isfinite(norm) or norm < 1e-8:
            continue
        normal /= norm
        if normal[1] < 0:
            normal = -normal
        if normal[1] < np.cos(np.deg2rad(25)):
            continue
        offset = -float(_dot_points(sample[0:1], normal)[0])
        residual = np.abs(_dot_points(points, normal) + offset)
        inliers = residual <= 0.04
        score = int(inliers.sum())
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None or best[0] < max(30, int(0.08 * len(points))):
        raise ValueError("no trustworthy floor: no near-horizontal plane has sufficient support")

    inlier_points = points[best[1]]
    # Least-squares refinement from the inlier covariance.
    center = inlier_points.mean(axis=0)
    _, _, vectors = np.linalg.svd(inlier_points - center, full_matrices=False)
    normal = vectors[-1]
    if not np.isfinite(normal).all():
        raise ValueError("no trustworthy floor: plane refinement is non-finite")
    if normal[1] < 0:
        normal = -normal
    if normal[1] < np.cos(np.deg2rad(25)):
        raise ValueError("no trustworthy floor: refined plane exceeds allowed slope")
    offset = -float(_dot_points(center[None, :], normal)[0])
    model_height = float(np.median(np.abs(_dot_points(camera_centers, normal) + offset)))
    scale = 1.6 / model_height if model_height > 1e-8 else np.inf
    if not np.isfinite(scale) or not 0.1 <= scale <= 10.0:
        raise ValueError(f"floor scale is implausible (model eye height {model_height:.4g}, scale {scale:.4g})")
    residual = np.abs(_dot_points(inlier_points, normal) + offset)

    frames = []
    for index, (candidate, pixels) in enumerate(zip(candidate_points, candidate_pixels)):
        count = len(candidate)
        local_residual = np.abs(_dot_points(candidate, normal) + offset)
        observed = local_residual <= 0.04
        # Grid cells are asserted only where observed inlier pixels exist.
        scaled = candidate[observed] * scale
        cells = np.floor(scaled[:, (0, 2)] / grid_size).astype(np.int64)
        unique = np.unique(cells, axis=0)
        frames.append({
            "frame": index,
            "observed_floor_sample_xz": (scaled[:, (0, 2)]).tolist(),
            "observed_pixel_xy": pixels[observed].tolist(),
            "supported_grid_xz": unique.tolist(),
            "grid_size_m": float(grid_size),
            "source": "da3_depth_lower_image_plane_inliers",
            "candidate_count": count,
            "inlier_count": int(observed.sum()),
        })
    return FloorSupport(
        plane=np.array([*normal, offset * scale]),
        valid_point_count=int(sum(counts)),
        inlier_count=int(best[0]),
        residual_median=float(np.median(residual) * scale),
        residual_p95=float(np.percentile(residual, 95) * scale),
        model_camera_height=model_height,
        scale=float(scale),
        frames=tuple(frames),
    )
