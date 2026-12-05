"""Small, explicit DA3 camera/depth adapter for static scene experiments.

DA3 depth is optical-axis z depth in OpenCV camera coordinates (x right,
y down, z forward).  Shared coordinates are anchored at the first camera and
use x right, y up, z forward.  The latter convention is intentionally stated
here because it is left-handed; the y sign change is a basis conversion, not
an estimated camera rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_ROTATION_ATOL = 1e-3
_INTRINSICS_CONDITION_LIMIT = 1e12


def _validate_intrinsics(matrix: np.ndarray, frame: int | None = None) -> None:
    label = "intrinsics" if frame is None else f"intrinsics[{frame}]"
    condition = np.linalg.cond(matrix)
    if not np.isfinite(condition) or condition > _INTRINSICS_CONDITION_LIMIT:
        raise ValueError(f"{label} must be invertible and well-conditioned")
    if not np.allclose(matrix[2, :], [0.0, 0.0, 1.0], atol=1e-8, rtol=0):
        raise ValueError(f"{label} must use standard camera form with bottom row [0,0,1]")
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError(f"{label} focal lengths fx and fy must be positive")


@dataclass(frozen=True)
class DA3Prediction:
    """Validated DA3 arrays. Extrinsics are normalized to 3x4 w2c matrices."""

    depth: np.ndarray
    intrinsics: np.ndarray
    extrinsics: np.ndarray


def _validate_prediction(depth: Any, intrinsics: Any, extrinsics: Any) -> DA3Prediction:
    depth = np.asarray(depth, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)

    if depth.ndim != 3 or any(size <= 0 for size in depth.shape):
        raise ValueError(f"depth must have shape (N,H,W) with positive sizes; got {depth.shape}")
    n = depth.shape[0]
    if intrinsics.shape != (n, 3, 3):
        raise ValueError(f"intrinsics must have shape ({n},3,3); got {intrinsics.shape}")
    if extrinsics.shape == (n, 4, 4):
        if not np.all(np.isfinite(extrinsics)):
            raise ValueError("extrinsics must contain only finite values")
        expected_bottom = np.broadcast_to([0.0, 0.0, 0.0, 1.0], (n, 4))
        if not np.allclose(extrinsics[:, 3, :], expected_bottom, atol=1e-8, rtol=0):
            raise ValueError("4x4 extrinsics must have homogeneous bottom row [0,0,0,1]")
        extrinsics = extrinsics[:, :3, :]
    elif extrinsics.shape != (n, 3, 4):
        raise ValueError(f"extrinsics must have shape ({n},3,4) or ({n},4,4); got {extrinsics.shape}")

    if not np.all(np.isfinite(depth)):
        raise ValueError("depth must contain only finite values")
    if np.any(depth <= 0):
        raise ValueError("depth values must be strictly positive")
    if not np.all(np.isfinite(intrinsics)):
        raise ValueError("intrinsics must contain only finite values")
    if not np.all(np.isfinite(extrinsics)):
        raise ValueError("extrinsics must contain only finite values")

    for frame, matrix in enumerate(intrinsics):
        _validate_intrinsics(matrix, frame)

    for frame, matrix in enumerate(extrinsics):
        rotation = matrix[:, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=_ROTATION_ATOL, rtol=0):
            raise ValueError(f"extrinsics[{frame}] rotation must be orthonormal")
        determinant = np.linalg.det(rotation)
        if not np.isclose(determinant, 1.0, atol=_ROTATION_ATOL, rtol=0):
            raise ValueError(f"extrinsics[{frame}] rotation must be right-handed (determinant +1)")

    return DA3Prediction(depth=depth, intrinsics=intrinsics, extrinsics=extrinsics)


def load_prediction(npz_path: str | Path) -> DA3Prediction:
    """Read and validate the required arrays from a DA3 prediction.npz."""
    with np.load(Path(npz_path), allow_pickle=False) as archive:
        missing = {"depth", "intrinsics", "extrinsics"} - set(archive.files)
        if missing:
            raise ValueError(f"prediction.npz is missing arrays: {', '.join(sorted(missing))}")
        # Copy out of the closed npz archive and normalize dtype once.
        return _validate_prediction(archive["depth"], archive["intrinsics"], archive["extrinsics"])


def backproject_depth(depth: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backproject an HxW optical-z depth map using K^-1.

    Returns only valid camera points as an (M,3) array and an HxW boolean mask
    that maps each returned point back to its source pixel in row-major order.
    Invalid (non-finite or non-positive) pixels are omitted.
    """
    depth = np.asarray(depth, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if depth.ndim != 2 or min(depth.shape, default=0) <= 0:
        raise ValueError(f"depth must have shape (H,W) with positive sizes; got {depth.shape}")
    if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    _validate_intrinsics(intrinsics)

    valid = np.isfinite(depth) & (depth > 0)
    rows, columns = np.nonzero(valid)
    inverse = np.linalg.inv(intrinsics)
    u, v = columns.astype(np.float64), rows.astype(np.float64)
    rays = np.stack((
        inverse[0, 0] * u + inverse[0, 1] * v + inverse[0, 2],
        inverse[1, 0] * u + inverse[1, 1] * v + inverse[1, 2],
        inverse[2, 0] * u + inverse[2, 1] * v + inverse[2, 2],
    ))
    # DA3 values are optical-axis z, not Euclidean ray length.
    points = (rays * depth[valid][None, :]).T
    return points, valid


def camera_to_shared_world(points_camera: np.ndarray, extrinsics: np.ndarray) -> np.ndarray:
    """Map per-frame OpenCV camera points into first-camera shared coordinates.

    `extrinsics` contains one world-to-camera matrix per frame. `points_camera`
    has the same leading frame dimension and a final xyz dimension.  The first
    camera is the origin and its optical axis is +z; the output y axis points
    up.  A single-frame input is supported.
    """
    points_camera = np.asarray(points_camera, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if points_camera.ndim < 2 or points_camera.shape[-1] != 3:
        raise ValueError("points_camera must have shape (N,...,3)")
    if extrinsics.ndim == 2:
        extrinsics = extrinsics[None, ...]
    n = points_camera.shape[0]
    if n == 0 or extrinsics.shape[0] != n:
        raise ValueError("points and extrinsics must have the same non-zero frame count")
    # Reuse the same rigid-pose checks; dummy valid depth/K avoid divergent rules.
    normalized = _validate_prediction(
        np.ones((n, 1, 1)), np.broadcast_to(np.eye(3), (n, 3, 3)), extrinsics
    ).extrinsics

    r0, t0 = normalized[0, :, :3], normalized[0, :, 3]
    shared = np.empty_like(points_camera, dtype=np.float64)
    for index, matrix in enumerate(normalized):
        rotation, translation = matrix[:, :3], matrix[:, 3]
        # Invert w2c_i to get camera-to-world, then express it in camera 0.
        relative_rotation = r0 @ rotation.T
        relative_translation = t0 - relative_rotation @ translation
        camera_points = points_camera[index].reshape(-1, 3)
        anchor_cv = np.stack((
            camera_points[:, 0] * relative_rotation[0, 0]
            + camera_points[:, 1] * relative_rotation[0, 1]
            + camera_points[:, 2] * relative_rotation[0, 2] + relative_translation[0],
            camera_points[:, 0] * relative_rotation[1, 0]
            + camera_points[:, 1] * relative_rotation[1, 1]
            + camera_points[:, 2] * relative_rotation[1, 2] + relative_translation[1],
            camera_points[:, 0] * relative_rotation[2, 0]
            + camera_points[:, 1] * relative_rotation[2, 1]
            + camera_points[:, 2] * relative_rotation[2, 2] + relative_translation[2],
        ), axis=1)
        anchor_cv[:, 1] *= -1.0
        shared[index] = anchor_cv.reshape(points_camera[index].shape)
    return shared


def camera_centers_shared_world(extrinsics: np.ndarray) -> np.ndarray:
    """Return each camera center in first-camera shared coordinates (N,3)."""
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if extrinsics.ndim == 2:
        extrinsics = extrinsics[None, ...]
    n = extrinsics.shape[0]
    normalized = _validate_prediction(
        np.ones((n, 1, 1)), np.broadcast_to(np.eye(3), (n, 3, 3)), extrinsics
    ).extrinsics
    origins = np.zeros((n, 1, 3), dtype=np.float64)
    return camera_to_shared_world(origins, normalized)[:, 0, :]


def adapt_prediction(npz_path: str | Path) -> dict[str, Any]:
    """Build per-frame point arrays, camera centers, and validity statistics.

    This is a geometry adapter result, not a scene description or scene.json.
    """
    prediction = load_prediction(npz_path)
    points_by_frame: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for depth, intrinsics in zip(prediction.depth, prediction.intrinsics):
        points, mask = backproject_depth(depth, intrinsics)
        points_by_frame.append(points)
        masks.append(mask)
    # Use a padded homogeneous batch to keep the shared transform frame aware
    # while allowing each image to have a different valid-pixel count.
    counts = [len(points) for points in points_by_frame]
    max_count = max(counts, default=0)
    padded = np.zeros((len(counts), max_count, 3), dtype=np.float64)
    for frame, points in enumerate(points_by_frame):
        padded[frame, :len(points)] = points
    transformed = camera_to_shared_world(padded, prediction.extrinsics)
    camera_centers = camera_centers_shared_world(prediction.extrinsics)
    frames = []
    for index, (count, mask) in enumerate(zip(counts, masks)):
        frames.append({
            "points_shared_world": transformed[index, :count],
            "camera_center_shared_world": camera_centers[index],
            "valid_point_count": count,
            "total_pixel_count": int(mask.size),
            "valid_fraction": float(count / mask.size),
        })
    return {
        "coordinate_convention": {
            "handedness": "left-handed",
            "x": "right",
            "y": "up",
            "z": "forward",
            "anchor_frame": 0,
            "depth": "optical_axis_z",
        },
        "frames": frames,
    }
