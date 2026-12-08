"""Estimate the FIRE3D single-image inputs from one indoor RGB image with Pi3."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from fire3d_single_image import write_scene


def load_rgb(path):
    """Match the pinned Pi3 loader for a single JPEG."""
    import torch

    with Image.open(path) as image:
        width, height = image.size
        scale = math.sqrt(255000 / (width * height))
        cols, rows = round(width * scale / 14), round(height * scale / 14)
        while cols * rows * 14**2 > 255000:
            if cols / rows > width * scale / (height * scale):
                cols -= 1
            else:
                rows -= 1
        size = max(1, cols) * 14, max(1, rows) * 14
        pixels = np.array(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    channels = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
    return channels.float().div_(255).unsqueeze(0)


def estimate(rgb, weights, device):
    import torch
    from pi3.models.pi3 import Pi3
    from pi3.utils.geometry import depth_normal_edge, recover_intrinsic_from_rays_d
    from safetensors.torch import load_file

    images = load_rgb(rgb)
    model = Pi3().eval()
    model.load_state_dict(load_file(str(weights)), strict=True, assign=True)
    model.to(device)
    with torch.inference_mode(), torch.autocast(device, enabled=device == "cuda", dtype=torch.bfloat16):
        prediction = model(images[None].to(device))
    points = prediction["local_points"].float()
    mask = torch.sigmoid(prediction["conf"][..., 0]) > 0.1
    mask &= ~depth_normal_edge(points, rtol=0.03, mask=mask)
    intrinsics = recover_intrinsic_from_rays_d(points)
    return (points[0, 0].cpu().numpy(), mask[0, 0].cpu().numpy(),
            intrinsics[0, 0].cpu().numpy())


def native_camera_map(points, mask, intrinsics, w, h):
    ph, pw = points.shape[:2]
    if not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
        raise ValueError("Pi3 produced invalid camera intrinsics")
    # Pi3 resizes the complete input. Pixel centers transform with a half-pixel offset.
    k = intrinsics.copy()
    for axis, scale in enumerate((w / pw, h / ph)):
        k[axis, axis] *= scale
        k[axis, 2] = (k[axis, 2] + 0.5) * scale - 0.5
    y, x = np.indices((h // 2, w // 2))
    # Nearest resized pixel center to original RGB pixel (2*x, 2*y).
    iy = (4 * y + 1) * ph // (2 * h)
    ix = (4 * x + 1) * pw // (2 * w)
    xyz = points[iy, ix]
    valid = mask[iy, ix] & np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    if not valid.any():
        raise ValueError("No valid points after Pi3 confidence and edge filtering")
    z_up = xyz[..., [0, 2, 1]].copy()
    z_up[..., 2] *= -1
    # Perception pairs every image patch with one finite grid point. Mirror
    # the reconstruction loader's nearest-valid fill before perception.
    if not valid.all():
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        z_up[~valid] = z_up[nearest[0, ~valid], nearest[1, ~valid]]
    return z_up, k.tolist(), valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New single_image dataset root")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory exists")
    with Image.open(args.rgb) as image:
        if image.format != "JPEG":
            parser.error("expected original indoor JPEG")
        w, h = image.size
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp)
        points, mask, k = estimate(args.rgb, args.weights, args.device)
        points, k, measured = native_camera_map(points, mask, k, w, h)
        root = stage / "single_image"
        scene = args.rgb.stem
        write_scene(root, scene, args.rgb, w, h, points, k)
        np.save(root / "pi3_valid.npy", measured, allow_pickle=False)
        (root / "single_image_valid.txt").write_text(scene + "\n")
        info = {"scene": scene, "source": "single RGB, Pi3 local_points",
                "scale": "model units, metric scale unverified", "device": args.device,
                "rgb_sha256": hashlib.sha256(args.rgb.read_bytes()).hexdigest(),
                "validity_mask": "pi3_valid.npy",
                "nearest_filled_points": int((~measured).sum()),
                "finite_points": int(np.isfinite(points).all(-1).sum())}
        with args.weights.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        info["weights_sha256"] = digest.hexdigest()
        (root / "pi3_input.json").write_text(json.dumps(info, indent=2) + "\n")
        root.rename(args.output)


if __name__ == "__main__":
    main()
