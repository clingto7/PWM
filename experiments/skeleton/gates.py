"""Measured first-round bounds and deliberately unset failure gates."""

BASELINE_INITIAL_MASK_IOU = 0.3749
THRESHOLDS = {
    # Ten-image pilot: allow 5 cm local support RMS (one third of the
    # 15 cm support inlier band) and 2 cm contact penetration.
    # Allow 0.005 J/kg single-step numerical energy gain on uneven support.
    # Report the measured values for every image; visual review remains separate.
    'penetration_m': 0.02, 'resting_height_error_m': 0.01,
    'final_speed_m_s': 0.001, 'energy_gain_j_kg': 0.005,
    'ground_fit_rms_m': 0.05, 'final_angular_speed_rad_s': 0.001,
    'coast_distance_error_m': 0.05, 'flight_time_error_s': 0.02,
    'range_error_m': 0.05, 'parabola_vertical_residual_m': 0.01,
    'parabola_horizontal_residual_m': 1e-6,
    # Pilot: .75 minimum visible mesh silhouette; keep exact IoU for review.
    # First road grid: 0/52 false positives; .02 allows about one road cell.
    # These are scene-specific prototype bounds, not general accuracy claims.
    'initial_mask_iou_min': 0.75, 'road_false_positive_ratio_max': 0.02,
}
