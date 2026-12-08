"""Prepare the two Spec 42 Webots RGB + simulator-depth diagnostic inputs."""
import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


INPUTS = Path(__file__).resolve().parents[1] / "scene_pipeline" / "inputs"


def prepare(capture, case, step, output):
    meta = json.loads((capture / "meta.json").read_text())
    rows = [json.loads(line) for line in (capture / "frames_meta.jsonl").read_text().splitlines()]
    frame, = [row for row in rows if row["step"] == step]
    stem = f"frame_{frame['frame']:05d}"
    rgb = capture / "rgb" / (stem + ".jpg")
    depth = capture / "depth" / (stem + ".npy")
    if hashlib.sha256(rgb.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"RGB differs from the PWM input for {case['id']}")
    with Image.open(rgb) as image:
        w, h = image.size
    ranges = np.load(depth, allow_pickle=False)
    dh, dw = ranges.shape
    cam, rf = meta["camera"], meta["depth"]
    if ((w, h) != (cam["width"], cam["height"]) or (dw, dh) != (rf["width"], rf["height"])
            or cam["fov_rad"] != rf["fov_rad"] or (w, h) != (4 * dw, 4 * dh)
            or w % 32 or h % 32 or frame["cam_pitch_rad"] != 0):
        raise ValueError("Expected the co-mounted level cameras and 4:1 resolution of the pilot")
    # Webots planar fieldOfView is horizontal. Depth measures forward camera Z.
    fx = w / (2 * math.tan(cam["fov_rad"] / 2))
    yy, xx = np.indices((h // 2, w // 2))
    z = ranges[yy // 2, xx // 2].copy()
    z[(z <= rf["min_range_m"]) | (z >= rf["max_range_m"]) | ~np.isfinite(z)] = np.nan
    if not np.any(np.isfinite(z)):
        raise ValueError("No usable depth")
    # Local Z-up room coordinates: right +X, forward +Y, up +Z.
    points = np.stack(((2 * xx + 1 - w / 2) * z / fx, z,
                       (h / 2 - 2 * yy - 1) * z / fx), axis=-1)
    scene = output / "data" / case["id"]
    scene.mkdir(parents=True)
    shutil.copyfile(rgb, scene / "rgb.jpeg")
    with (scene / "aligned_pcd.ply").open("wb") as f:
        header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {z.size}\n"
                  "property float x\nproperty float y\nproperty float z\nend_header\n")
        f.write(header.encode("ascii"))
        f.write(points.astype("<f4").tobytes())
    camera = {"frame": {"eye": [0, 0, 0], "lookat": [0, 1, 0], "up": [0, 0, 1]},
              "forward": [0, 1, 0], "K": [[fx, 0, w/2], [0, fx, h/2], [0, 0, 1]],
              "width": w, "height": h, "crop_left": 0, "crop_top": 0, "source_size": [h, w]}
    (scene / "camera.json").write_text(json.dumps({"schema": "fire3d_single_image_camera_v1",
        "scene_id": case["id"], "native": camera, "reconstruction": camera}, indent=2))
    return {"scene": case["id"], "geometry_source": "Webots ground-truth planar depth",
            "rgb_sha256": case["sha256"], "depth_sha256": hashlib.sha256(depth.read_bytes()).hexdigest(),
            "step": step, "depth_size_wh": [dw, dh], "sampling": "nearest depth on half-resolution rays",
            "finite_points": int(np.isfinite(z).sum()), "total_points": z.size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("single", "tabletop", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    provenance = json.loads((INPUTS / "provenance.json").read_text())
    captures = {"webots_single_room": args.single, "webots_tabletop_room": args.tabletop}
    if args.output.exists():
        parser.error("output directory already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp) / "single_image"
        rows = [prepare(captures[c["id"]], c, provenance["capture"]["frame"], root)
                for c in provenance["cases"] if c["id"] in captures]
        if {row["scene"] for row in rows} != set(captures):
            raise ValueError("Missing PWM input provenance")
        (root / "single_image_valid.txt").write_text("".join(row["scene"] + "\n" for row in rows))
        (root / "diagnostic_inputs.json").write_text(json.dumps(rows, indent=2) + "\n")
        root.rename(args.output)


if __name__ == "__main__":
    main()
