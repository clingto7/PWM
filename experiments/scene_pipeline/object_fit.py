"""Image evidence and view-aware low-poly selection for independent objects.

The functions operate on mesh arrays so the same checks can be used with a
Hunyuan provider or a saved candidate. Thresholds must be chosen on development
images before a result can be promoted to a verified movable object.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or
                faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4 or
                not np.isfinite(vertices).all() or
                np.any(faces < 0) or np.any(faces >= len(vertices))):
            raise ValueError("mesh requires finite vertices and valid triangle faces")
        if np.any(vertices.max(axis=0) - vertices.min(axis=0) <= 1e-8):
            raise ValueError("mesh has degenerate bounds")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True)
class FitLimits:
    silhouette_iou_min: float
    edge_f1_min: float
    depth_mae_max_m: float
    support_gap_abs_max_m: float
    yaw_margin_min: float
    overlap_pixels_min: int

    def __post_init__(self):
        if (not math.isfinite(self.silhouette_iou_min) or
                not 0 <= self.silhouette_iou_min <= 1 or
                not math.isfinite(self.edge_f1_min) or
                not 0 <= self.edge_f1_min <= 1 or
                not math.isfinite(self.depth_mae_max_m) or self.depth_mae_max_m < 0 or
                not math.isfinite(self.support_gap_abs_max_m) or self.support_gap_abs_max_m < 0 or
                not math.isfinite(self.yaw_margin_min) or self.yaw_margin_min < 0 or
                type(self.overlap_pixels_min) is not int or self.overlap_pixels_min <= 0):
            raise ValueError("invalid object fit limits")


def scaled_view_evidence(mask: np.ndarray, optical_depth: np.ndarray,
                         intrinsics: np.ndarray, depth_to_scene_scale: float,
                         *, max_width: int = 252) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align metric evidence to a bounded raster while preserving camera rays."""
    mask = np.asarray(mask)
    depth = np.asarray(optical_depth, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    if (mask.dtype != bool or mask.ndim != 2 or mask.shape != depth.shape or
            not mask.any() or k.shape != (3, 3) or not np.isfinite(k).all() or
            not math.isfinite(depth_to_scene_scale) or depth_to_scene_scale <= 0 or
            type(max_width) is not int or max_width <= 0):
        raise ValueError("invalid aligned object view evidence")
    if not np.any(mask & np.isfinite(depth) & (depth > 0)):
        raise ValueError("object mask lacks metric depth")
    height, width = mask.shape
    target_width = min(width, max_width)
    target_height = max(1, round(height * target_width / width))
    if (target_height, target_width) != mask.shape:
        mask = np.asarray(Image.fromarray(mask).resize(
            (target_width, target_height), Image.Resampling.NEAREST), dtype=bool)
        depth = np.asarray(Image.fromarray(depth.astype(np.float32)).resize(
            (target_width, target_height), Image.Resampling.NEAREST), dtype=np.float64)
        scale_x, scale_y = target_width / width, target_height / height
        k = np.diag([scale_x, scale_y, 1.0]) @ k
    return mask, depth * depth_to_scene_scale, k


def fit_extents(mesh: Mesh, dimensions_m: np.ndarray, center_m: np.ndarray,
                yaw_deg: float) -> Mesh:
    """Scale model bounds to a metric proxy and rotate around its center."""
    return place_like_reference(mesh, mesh, dimensions_m, center_m, yaw_deg)


def place_like_reference(mesh: Mesh, reference: Mesh, dimensions_m: np.ndarray,
                         center_m: np.ndarray, yaw_deg: float) -> Mesh:
    """Apply the raw mesh's metric transform to a decimated candidate unchanged."""
    dimensions = np.asarray(dimensions_m, dtype=np.float64)
    center = np.asarray(center_m, dtype=np.float64)
    if (dimensions.shape != (3,) or center.shape != (3,) or
            not np.isfinite(dimensions).all() or not np.isfinite(center).all() or
            np.any(dimensions <= 0) or not math.isfinite(yaw_deg)):
        raise ValueError("invalid metric fit")
    bounds = np.stack((reference.vertices.min(axis=0), reference.vertices.max(axis=0)))
    local = (mesh.vertices - bounds.mean(axis=0)) * (dimensions / (bounds[1] - bounds[0]))
    angle = math.radians(yaw_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotated = local.copy()
    rotated[:, 0] = cosine * local[:, 0] + sine * local[:, 2]
    rotated[:, 2] = -sine * local[:, 0] + cosine * local[:, 2]
    return Mesh(rotated + center, mesh.faces)


def _rotate_about(mesh: Mesh, center_m: np.ndarray, yaw_deg: float) -> Mesh:
    local = mesh.vertices - center_m
    angle = math.radians(yaw_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotated = local.copy()
    rotated[:, 0] = cosine * local[:, 0] + sine * local[:, 2]
    rotated[:, 2] = -sine * local[:, 0] + cosine * local[:, 2]
    return Mesh(rotated + center_m, mesh.faces)


def raster_depth(mesh: Mesh, intrinsics: np.ndarray, image_size_hw: tuple[int, int],
                 *, camera_position_m: np.ndarray | None = None) -> np.ndarray:
    """Two-sided CPU z-buffer reference with perspective-correct optical depth."""
    k = np.asarray(intrinsics, dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or
            not np.allclose(k[2], [0, 0, 1], atol=1e-8, rtol=0) or
            k[0, 0] <= 0 or k[1, 1] <= 0):
        raise ValueError("invalid camera intrinsics")
    if (len(image_size_hw) != 2 or any(type(v) is not int or v <= 0 for v in image_size_hw)):
        raise ValueError("invalid raster size")
    camera = np.zeros(3) if camera_position_m is None else np.asarray(camera_position_m, dtype=np.float64)
    if camera.shape != (3,) or not np.isfinite(camera).all():
        raise ValueError("invalid camera position")
    height, width = image_size_hw
    view = mesh.vertices - camera
    cv = view * np.array([1, -1, 1])
    z = cv[:, 2]
    homogeneous = cv @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = homogeneous[:, :2] / homogeneous[:, 2:3]
    buffer = np.full((height, width), np.inf, dtype=np.float64)
    for triangle in mesh.faces:
        triangle_z = z[triangle]
        if np.any(triangle_z <= 0.05):
            continue
        xy = projected[triangle]
        if not np.isfinite(xy).all():
            continue
        x0 = max(0, int(math.floor(xy[:, 0].min())))
        x1 = min(width - 1, int(math.ceil(xy[:, 0].max())))
        y0 = max(0, int(math.floor(xy[:, 1].min())))
        y1 = min(height - 1, int(math.ceil(xy[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        determinant = ((xy[1, 1] - xy[2, 1]) * (xy[0, 0] - xy[2, 0]) +
                       (xy[2, 0] - xy[1, 0]) * (xy[0, 1] - xy[2, 1]))
        if abs(determinant) < 1e-10:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        bary0 = ((xy[1, 1] - xy[2, 1]) * (xs - xy[2, 0]) +
                 (xy[2, 0] - xy[1, 0]) * (ys - xy[2, 1])) / determinant
        bary1 = ((xy[2, 1] - xy[0, 1]) * (xs - xy[2, 0]) +
                 (xy[0, 0] - xy[2, 0]) * (ys - xy[2, 1])) / determinant
        bary2 = 1 - bary0 - bary1
        inside = (bary0 >= -1e-8) & (bary1 >= -1e-8) & (bary2 >= -1e-8)
        if not inside.any():
            continue
        inverse_depth = bary0 / triangle_z[0] + bary1 / triangle_z[1] + bary2 / triangle_z[2]
        optical = np.where(inside, 1 / np.maximum(inverse_depth, 1e-12), np.inf)
        target = buffer[y0:y1 + 1, x0:x1 + 1]
        np.minimum(target, optical, out=target)
    return buffer


def _edge(mask: np.ndarray) -> np.ndarray:
    interior = mask.copy()
    interior[1:] &= mask[:-1]
    interior[:-1] &= mask[1:]
    interior[:, 1:] &= mask[:, :-1]
    interior[:, :-1] &= mask[:, 1:]
    return mask & ~interior


def _dilate(mask: np.ndarray) -> np.ndarray:
    expanded = mask.copy()
    expanded[1:] |= mask[:-1]
    expanded[:-1] |= mask[1:]
    expanded[:, 1:] |= mask[:, :-1]
    expanded[:, :-1] |= mask[:, 1:]
    return expanded


def compare_depth(rendered: np.ndarray, reference: np.ndarray,
                  *, observed_depth: np.ndarray | None = None) -> dict:
    """Compare silhouette, one-pixel edge tolerance, and metric depth."""
    rendered = np.asarray(rendered, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if rendered.shape != reference.shape or rendered.ndim != 2:
        raise ValueError("depth images must have matching 2D shapes")
    predicted = np.isfinite(rendered)
    expected = np.isfinite(reference)
    union = int(np.count_nonzero(predicted | expected))
    overlap = predicted & expected
    intersection = int(np.count_nonzero(overlap))
    if union == 0 or intersection == 0:
        return {"silhouette_iou": 0.0, "edge_f1": 0.0,
                "depth_mae_m": None, "overlap_pixels": intersection}
    edge_predicted, edge_expected = _edge(predicted), _edge(expected)
    precision = (np.count_nonzero(edge_predicted & _dilate(edge_expected)) /
                 max(1, np.count_nonzero(edge_predicted)))
    recall = (np.count_nonzero(edge_expected & _dilate(edge_predicted)) /
              max(1, np.count_nonzero(edge_expected)))
    edge_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    target_depth = reference if observed_depth is None else np.asarray(observed_depth, dtype=np.float64)
    if target_depth.shape != reference.shape:
        raise ValueError("observed depth shape differs")
    valid_depth = overlap & np.isfinite(target_depth) & (target_depth > 0)
    mae = (float(np.mean(np.abs(rendered[valid_depth] - target_depth[valid_depth])))
           if valid_depth.any() else None)
    return {"silhouette_iou": intersection / union, "edge_f1": float(edge_f1),
            "depth_mae_m": mae, "overlap_pixels": intersection}


def fit_original_view(mesh: Mesh, dimensions_m: np.ndarray, center_m: np.ndarray,
                      intrinsics: np.ndarray, observed_mask: np.ndarray,
                      observed_depth_m: np.ndarray, floor_plane: np.ndarray,
                      yaw_candidates_deg: list[float], *, limits: FitLimits | None = None) -> dict:
    """Rank metric yaw fits; verify only with calibrated quality limits."""
    mask = np.asarray(observed_mask)
    depth = np.asarray(observed_depth_m, dtype=np.float64)
    if mask.dtype != bool or mask.ndim != 2 or mask.shape != depth.shape or not mask.any():
        raise ValueError("fitting needs a nonempty aligned mask and metric depth")
    if not yaw_candidates_deg:
        raise ValueError("fitting requires yaw candidates")
    if any(not math.isfinite(yaw) for yaw in yaw_candidates_deg):
        raise ValueError("fitting yaw candidates must be finite")
    if len({round(float(yaw) % 360, 6) for yaw in yaw_candidates_deg}) != len(yaw_candidates_deg):
        raise ValueError("fitting yaw candidates must be distinct")
    plane = np.asarray(floor_plane, dtype=np.float64)
    if plane.shape != (4,) or not np.isfinite(plane).all() or np.linalg.norm(plane[:3]) <= 0:
        raise ValueError("invalid support plane")
    normal = plane[:3] / np.linalg.norm(plane[:3])
    offset = plane[3] / np.linalg.norm(plane[:3])
    candidates = []
    for yaw in yaw_candidates_deg:
        placed = fit_extents(mesh, dimensions_m, center_m, yaw)
        rendered = raster_depth(placed, intrinsics, mask.shape)
        target = np.where(mask, depth, np.inf)
        metrics = compare_depth(rendered, target, observed_depth=depth)
        support_gap = float(np.min(placed.vertices @ normal + offset))
        score = (metrics["silhouette_iou"] + 0.25 * metrics["edge_f1"] -
                 0.1 * metrics["depth_mae_m"] if metrics["depth_mae_m"] is not None else None)
        candidates.append({"yaw_deg": float(yaw), **metrics,
                           "support_gap_m": support_gap,
                           "score": float(score) if score is not None and math.isfinite(score) else None})
    ranked = sorted(candidates, key=lambda candidate: candidate["score"] if candidate["score"] is not None else -math.inf,
                    reverse=True)
    two_valid_orientations = len(ranked) > 1 and all(row["score"] is not None for row in ranked[:2])
    margin = ranked[0]["score"] - ranked[1]["score"] if two_valid_orientations else 0.0
    passed = (limits is not None and two_valid_orientations and
              ranked[0]["silhouette_iou"] >= limits.silhouette_iou_min and
              ranked[0]["edge_f1"] >= limits.edge_f1_min and
              ranked[0]["depth_mae_m"] is not None and
              ranked[0]["depth_mae_m"] <= limits.depth_mae_max_m and
              abs(ranked[0]["support_gap_m"]) <= limits.support_gap_abs_max_m and
              ranked[0]["overlap_pixels"] >= limits.overlap_pixels_min and
              margin >= limits.yaw_margin_min)
    return {"status": "verified" if passed else "candidate", "best": ranked[0],
            "yaw_trials": ranked, "yaw_score_margin": float(margin),
            "orientation_verified": bool(passed),
            "reason": None if passed else "fit or orientation evidence below calibrated limits"}


def select_lowpoly(raw: Mesh, candidates: list[Mesh], intrinsics: np.ndarray,
                   image_size_hw: tuple[int, int], *,
                   silhouette_iou_min: float, edge_f1_min: float,
                   depth_mae_max_m: float, yaw_offsets_deg: tuple[float, ...] = (0, -20, 20)
                   ) -> dict:
    """Choose the lightest mesh preserving raw shape in input and diagnostic views."""
    if not candidates or not yaw_offsets_deg:
        raise ValueError("low-poly selection needs candidates and views")
    if (not math.isfinite(silhouette_iou_min) or not 0 <= silhouette_iou_min <= 1 or
            not math.isfinite(edge_f1_min) or not 0 <= edge_f1_min <= 1 or
            depth_mae_max_m < 0 or not math.isfinite(depth_mae_max_m)):
        raise ValueError("invalid simplification quality limits")
    center = (raw.vertices.min(axis=0) + raw.vertices.max(axis=0)) / 2
    references = [raster_depth(_rotate_about(raw, center, yaw),
                               intrinsics, image_size_hw) for yaw in yaw_offsets_deg]
    trials = []
    for index, candidate in enumerate(candidates):
        views = []
        for yaw, reference in zip(yaw_offsets_deg, references):
            fitted = _rotate_about(candidate, center, yaw)
            metrics = compare_depth(raster_depth(fitted, intrinsics, image_size_hw), reference)
            views.append({"yaw_offset_deg": yaw, **metrics})
        passed = all(view["silhouette_iou"] >= silhouette_iou_min and
                     view["edge_f1"] >= edge_f1_min and
                     view["depth_mae_m"] is not None and
                     view["depth_mae_m"] <= depth_mae_max_m for view in views)
        passed = passed and len(candidate.faces) < len(raw.faces)
        trials.append({"index": index, "faces": len(candidate.faces),
                       "passed": passed, "views": views})
    passing = [trial for trial in trials if trial["passed"]]
    selected = min(passing, key=lambda trial: (trial["faces"], trial["index"])) if passing else None
    return {"status": "selected" if selected else "failed",
            "selected_index": selected["index"] if selected else None,
            "trials": trials,
            "thresholds": {"silhouette_iou_min": silhouette_iou_min,
                           "edge_f1_min": edge_f1_min,
                           "depth_mae_max_m": depth_mae_max_m},
            "yaw_offsets_deg": list(yaw_offsets_deg)}


def evaluate_object_meshes(raw: Mesh, candidates: list[Mesh], dimensions_m: np.ndarray,
                           center_m: np.ndarray, intrinsics: np.ndarray,
                           observed_mask: np.ndarray, observed_depth_m: np.ndarray,
                           floor_plane: np.ndarray, yaw_candidates_deg: list[float], *,
                           fit_limits: FitLimits | None,
                           simplification_limits: dict[str, float] | None) -> dict:
    """Evaluate raw Hunyuan shape and decimation tiers against one RGB observation.

    The input mask and depth must already be aligned and expressed in the same
    scaled metric coordinate frame as the object proxy. Missing calibration
    leaves the mesh as a candidate, regardless of its numerical measurements.
    """
    fit = fit_original_view(raw, dimensions_m, center_m, intrinsics,
                            observed_mask, observed_depth_m, floor_plane,
                            yaw_candidates_deg, limits=fit_limits)
    if simplification_limits is None:
        return {"status": "candidate", "failure_reason": "simplification limits uncalibrated",
                "fit": fit, "lowpoly": None, "selected_index": None}
    yaw = fit["best"]["yaw_deg"]
    fitted_raw = place_like_reference(raw, raw, dimensions_m, center_m, yaw)
    fitted_candidates = [place_like_reference(candidate, raw, dimensions_m, center_m, yaw)
                         for candidate in candidates]
    lowpoly = select_lowpoly(fitted_raw, fitted_candidates, intrinsics,
                             observed_mask.shape, **simplification_limits)
    verified = fit["status"] == "verified" and lowpoly["status"] == "selected"
    reason = (None if verified else
              "original-view fit or orientation unverified" if fit["status"] != "verified" else
              "no simplification tier preserved the raw projected shape")
    return {"status": "shape_verified" if verified else "candidate",
            "failure_reason": reason, "fit": fit, "lowpoly": lowpoly,
            "selected_index": lowpoly["selected_index"] if verified else None}
