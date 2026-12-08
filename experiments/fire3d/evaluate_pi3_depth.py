"""Evaluate saved Pi3 depth against the matching Webots diagnostic after inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def read_input(root, scene, rgb_hash):
    directory = root / "data" / scene
    if hashlib.sha256((directory / "rgb.jpeg").read_bytes()).hexdigest() != rgb_hash:
        raise ValueError(f"RGB lineage mismatch in {directory}")
    camera = json.loads((directory / "camera.json").read_text())["native"]
    if camera["frame"] != {"eye": [0, 0, 0], "lookat": [0, 1, 0], "up": [0, 0, 1]}:
        raise ValueError(f"Expected a camera-relative Z-up point map in {directory}")
    points = trimesh.load(directory / "aligned_pcd.ply", process=False).vertices
    depth = np.asarray(points)[:, 1].copy()
    depth[~np.isfinite(points).all(axis=1)] = np.nan
    return depth.reshape(camera["height"] // 2, camera["width"] // 2), camera


def compare(estimate, truth):
    if estimate.shape != truth.shape:
        raise ValueError("RGB-aligned prediction and diagnostic grids differ")
    reference = np.isfinite(truth) & (truth > 0)
    valid = np.isfinite(estimate) & (estimate > 0) & reference
    if not valid.any():
        raise ValueError("No paired finite positive depths")
    observed = truth[valid]
    predicted = estimate[valid]
    scale = float(np.median(observed / predicted))
    aligned_error = np.abs(predicted * scale - observed)
    return {"reference_points": int(reference.sum()), "paired_points": int(valid.sum()),
            "coverage_of_valid_reference": float(valid.sum() / reference.sum()),
            "median_predicted_depth_model_units": float(np.median(predicted)),
            "median_reference_depth_m": float(np.median(observed)),
            "diagnostic_meters_per_model_unit": scale,
            "mae_m_if_one_model_unit_is_one_meter": float(np.mean(np.abs(predicted - observed))),
            "median_scale_aligned_mae_m": float(np.mean(aligned_error)),
            "median_scale_aligned_p95_abs_error_m": float(np.percentile(aligned_error, 95))}


def evaluate(pi3_root, diagnostic_root):
    info = json.loads((pi3_root / "pi3_input.json").read_text())
    scene = info["scene"]
    if info["source"] != "single RGB, Pi3 local_points" or Path(scene).name != scene:
        raise ValueError("Expected the Pi3 single-RGB input record")
    cases = json.loads((diagnostic_root / "diagnostic_inputs.json").read_text())
    diagnostic, = [case for case in cases if case["scene"] == scene]
    if diagnostic["rgb_sha256"] != info["rgb_sha256"]:
        raise ValueError("Reference and prediction correspond to different RGB images")
    estimate, camera = read_input(pi3_root, scene, info["rgb_sha256"])
    if "validity_mask" in info:
        measured = np.load(pi3_root / info["validity_mask"], allow_pickle=False)
        if measured.dtype != np.bool_ or measured.shape != estimate.shape:
            raise ValueError("Invalid Pi3 confidence mask")
        estimate[~measured] = np.nan
    reference, reference_camera = read_input(diagnostic_root, scene, info["rgb_sha256"])
    return {"scene": scene, "rgb_sha256": info["rgb_sha256"],
            "pi3_weights_sha256": info["weights_sha256"], "reference_depth_sha256": diagnostic["depth_sha256"],
            "estimated_K": camera["K"], "reference_K": reference_camera["K"],
            **compare(estimate, reference)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pi3_root", type=Path)
    parser.add_argument("diagnostic_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.pi3_root, args.diagnostic_root), indent=2, allow_nan=False))
