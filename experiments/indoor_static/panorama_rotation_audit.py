"""Bounded RGB-only pure-rotation audit for six fixed-position views.

Correspondences are estimated from RGB with OpenCV; calibrated bearings use
only the declared camera intrinsics. No depth, engine state, or DA3 pose is an
input to the rotation fit. DA3 centers may be supplied separately for a drift
comparison and have no effect on the RGB fit or its acceptance.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

SCHEMA = 'pwm.six-view-rgb-rotation-audit.v1'
VIEW_COUNT = 6
MAX_SIDE = 1600
MIN_MATCHES = 12
MIN_INLIERS = 10
MIN_INLIER_RATIO = 0.35
MIN_INLIER_SPAN_FOCAL = 0.15
MAX_MEDIAN_DEG = 1.5
MAX_P95_DEG = 3.0
MAX_CENTER_DRIFT_M = 0.25


def _proper_rotation(matrix: np.ndarray) -> bool:
    return (matrix.shape == (3, 3) and np.isfinite(matrix).all()
            and np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5, rtol=0)
            and np.isclose(np.linalg.det(matrix), 1.0, atol=1e-5, rtol=0))


def fit_rotation(source_pixels: np.ndarray, target_pixels: np.ndarray,
                 intrinsics: np.ndarray, *, threshold_deg: float = 1.0) -> dict:
    """Estimate source-camera to target-camera rotation from pixel matches.

    Intrinsics are the declared 3x3 calibration matrix. The returned rotation
    maps calibrated source bearings into target bearings.
    """
    a, b, k = (np.asarray(x, dtype=np.float64) for x in
               (source_pixels, target_pixels, intrinsics))
    count = len(a) if a.ndim else 0
    if a.ndim != 2 or a.shape[1:] != (2,) or b.shape != a.shape or k.shape != (3, 3):
        return {'status': 'abstained', 'reason': 'invalid_input_shape', 'match_count': count}
    if count < MIN_MATCHES:
        return {'status': 'abstained', 'reason': 'insufficient_matches', 'match_count': count}
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(k).all()):
        return {'status': 'abstained', 'reason': 'non_finite_input', 'match_count': count}
    if abs(np.linalg.det(k)) < 1e-12 or k[0, 0] <= 0 or k[1, 1] <= 0 or threshold_deg <= 0:
        return {'status': 'abstained', 'reason': 'invalid_calibration_or_threshold', 'match_count': count}
    inv = np.linalg.inv(k)
    def bearings(p):
        h = np.column_stack((p, np.ones(len(p)))) @ inv.T
        norms = np.linalg.norm(h, axis=1)
        return h / norms[:, None]
    x, y = bearings(a), bearings(b)
    spread = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    if len(spread) < 2 or spread[1] < 1e-5 or spread[1] / max(spread[0], 1e-12) < 1e-3:
        return {'status': 'abstained', 'reason': 'degenerate_bearing_geometry', 'match_count': count}
    threshold = math.radians(threshold_deg)
    rng = np.random.default_rng(41)
    best = np.zeros(count, dtype=bool)
    for sample in (rng.choice(count, 3, replace=False) for _ in range(min(512, count * 8))):
        u, _, vt = np.linalg.svd(y[sample].T @ x[sample])
        fix = np.eye(3); fix[2, 2] = 1 if np.linalg.det(u @ vt) >= 0 else -1
        candidate = u @ fix @ vt
        err = np.arccos(np.clip(np.sum((x @ candidate.T) * y, axis=1), -1, 1))
        mask = err <= threshold
        if mask.sum() > best.sum(): best = mask
    inliers = np.flatnonzero(best)
    if len(inliers) < MIN_INLIERS or len(inliers) / count < MIN_INLIER_RATIO:
        return {'status': 'abstained', 'reason': 'insufficient_inliers',
                'match_count': count, 'inlier_count': int(len(inliers)),
                'inlier_ratio': float(len(inliers) / count)}
    inlier_spread = np.linalg.svd(x[inliers] - x[inliers].mean(axis=0), compute_uv=False)
    if inlier_spread[1] < 1e-5 or inlier_spread[1] / max(inlier_spread[0], 1e-12) < 1e-3:
        return {'status': 'abstained', 'reason': 'degenerate_inlier_geometry',
                'match_count': count, 'inlier_count': int(len(inliers))}
    span_floor = MIN_INLIER_SPAN_FOCAL * np.array([k[0, 0], k[1, 1]])
    if np.any(np.ptp(a[inliers], axis=0) < span_floor) or np.any(np.ptp(b[inliers], axis=0) < span_floor):
        return {'status': 'abstained', 'reason': 'localized_inlier_geometry',
                'match_count': count, 'inlier_count': int(len(inliers))}
    # A pure rotation makes all bearing pairs obey one 3D rotation. Fit only
    # the inliers and score every match to expose parallax/outlier failure.
    xx, yy = x[inliers], y[inliers]
    u, _, vt = np.linalg.svd(yy.T @ xx)
    fix = np.eye(3); fix[2, 2] = 1 if np.linalg.det(u @ vt) >= 0 else -1
    rotation = u @ fix @ vt
    predicted = x @ rotation.T
    dots = np.clip(np.sum(predicted * y, axis=1), -1, 1)
    errors = np.degrees(np.arccos(dots))
    inlier_errors = errors[inliers]
    median, p95 = float(np.median(inlier_errors)), float(np.percentile(inlier_errors, 95))
    ok = len(inliers) >= MIN_INLIERS and median <= MAX_MEDIAN_DEG and p95 <= MAX_P95_DEG
    return {'status': 'accepted' if ok else 'abstained',
            'reason': None if ok else 'rotation_residual_too_high',
            'rotation_source_to_target': rotation.tolist(), 'match_count': count,
            'inlier_count': int(len(inliers)), 'inlier_ratio': float(len(inliers)/count),
            'median_error_deg': median, 'p95_error_deg': p95}


def audit_six_views(images: list[np.ndarray], intrinsics: np.ndarray,
                    *, da3_centers: np.ndarray | None = None) -> dict:
    """Audit exactly six RGB observations in cyclic order; never infers translation."""
    if len(images) != VIEW_COUNT:
        raise ValueError('exactly six RGB views are required')
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError('OpenCV is required for RGB correspondence extraction') from exc
    features = cv2.SIFT_create(nfeatures=4000)
    desc = []
    digests = []
    for image in images:
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('views must be uint8 HxWx3 RGB observations')
        digests.append(hashlib.sha256(rgb.tobytes()).hexdigest())
        scale = min(1.0, MAX_SIDE / max(rgb.shape[:2]))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        kp, des = features.detectAndCompute(gray, None)
        desc.append((kp, des, scale))
    fits = []
    k = np.asarray(intrinsics, dtype=float)
    for i in range(VIEW_COUNT):
        j = (i + 1) % VIEW_COUNT
        kp1, d1, s1 = desc[i]; kp2, d2, s2 = desc[j]
        if d1 is None or d2 is None:
            fit = {'status':'abstained','reason':'insufficient_matches','match_count':0}
        else:
            matcher = cv2.BFMatcher(cv2.NORM_L2)
            pairs = matcher.knnMatch(d1, d2, k=2)
            reverse = matcher.knnMatch(d2, d1, k=2)
            reverse_best = {m.queryIdx: m.trainIdx for pair in reverse if len(pair) == 2
                            for m, n in [pair] if m.distance < .72 * n.distance}
            good = [m for pair in pairs if len(pair) == 2 for m, n in [pair]
                    if m.distance < .72 * n.distance and reverse_best.get(m.trainIdx) == m.queryIdx]
            p1 = np.array([kp1[m.queryIdx].pt for m in good], float).reshape(-1, 2) / s1
            p2 = np.array([kp2[m.trainIdx].pt for m in good], float).reshape(-1, 2) / s2
            fit = fit_rotation(p1, p2, k)
        fits.append({'source_view':i,'target_view':j,**fit})
    all_fit = all(x['status']=='accepted' for x in fits)
    result = {'schema':SCHEMA,'status':'accepted' if all_fit else 'abstained',
        'claim':'rgb_only_pure_rotation_diagnostic_no_trusted_room_claim',
        'input_policy':'six_rgb_views_declared_intrinsics_only', 'view_rgb_sha256':digests,
        'rotation_acceptance':{'minimum_inliers':MIN_INLIERS,'minimum_inlier_ratio':MIN_INLIER_RATIO,
            'minimum_inlier_span_focal':MIN_INLIER_SPAN_FOCAL,
            'median_error_deg_max':MAX_MEDIAN_DEG,
            'p95_error_deg_max':MAX_P95_DEG,'edges_accepted':sum(x['status']=='accepted' for x in fits),
            'edge_count':VIEW_COUNT},'edges':fits,
        'translation_inference':'none; fixed-position assumption is audited, not estimated'}
    if da3_centers is not None:
        centers = np.asarray(da3_centers, float)
        if centers.shape != (VIEW_COUNT,3) or not np.isfinite(centers).all():
            raise ValueError('DA3 comparison requires six finite 3D centers')
        drift = np.linalg.norm(centers-centers[0], axis=1)
        result['independent_da3_comparison'] = {'role':'comparison_only_no_rgb_fit_input',
            'maximum_center_drift_m':float(drift.max()), 'center_drift_flag':bool(drift.max()>MAX_CENTER_DRIFT_M),
            'flag_threshold_m':MAX_CENTER_DRIFT_M}
    return result
