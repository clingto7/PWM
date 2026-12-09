"""Score independent predictions with withheld Webots depths and recognition masks."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_pi3_depth import compare, read_input


def iou(mask, truth):
    return float(np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth))


def best_label(labels, truth):
    return max((iou(labels == i, truth), int(i)) for i in np.unique(labels))


def score(args, scene, capture, row, board):
    out = args.results
    data = out / "da3" / scene / "single_image"
    pi3 = args.pi3 / scene / "single_image"
    info = json.loads((pi3 / "pi3_input.json").read_text())
    image = data / "data" / scene / "rgb.jpeg"
    rgb = Image.open(image).convert("RGB")
    matches = [p for p in (capture / "rgb").glob("*.jpg")
               if hashlib.sha256(p.read_bytes()).hexdigest() == info["rgb_sha256"]]
    if len(matches) != 1:
        raise ValueError("Expected exactly one matching Webots capture")
    truth_image = Image.open(capture / "seg" / (matches[0].stem + ".png")).convert("RGB")
    truth = np.array(truth_image).any(axis=-1)
    if len(np.unique(np.array(truth_image).reshape(-1, 3), axis=0)) != 2:
        raise ValueError("Expected one recognition color and black")
    target = truth[::16, ::16].reshape(-1)
    reference, _ = read_input(args.diagnostic, scene, info["rgb_sha256"])
    valid = np.load(pi3 / "pi3_valid.npy") & np.load(data / "da3.npz")["valid"]
    depth_scores = {}
    for name, path in [("pi3", pi3), ("da3", data)]:
        depth, _ = read_input(path, scene, info["rgb_sha256"])
        depth[~valid] = np.nan
        depth_scores[name] = compare(depth, reference)

    sam = np.load(out / "sam" / scene / "auto.npz")
    base = sam["baseline"]
    labels = sam["labels"]
    baseline_iou, before = best_label(base, target)
    fused_iou, after = best_label(labels, target)
    with (out / "perception/da3" / scene / "perception/single_image" / scene /
          "point_instance_masks.pkl").open("rb") as f:
        da3labels = pickle.load(f)["pred"]
    da3_iou, _ = best_label(da3labels, target)
    proposals = sam["proposals"]
    scores = [iou(mask, truth) for mask in sam["accepted_masks"]]
    sam_scores = dict(fire3d_pi3_iou=baseline_iou, fire3d_da3_iou=da3_iou,
                      augmented_iou=fused_iou, target_grid_points=int(target.sum()),
                      new_ids=len(proposals), distinct_candidates=int(sam["auto_candidates"]),
                      best_new_pixel_iou=max(scores, default=0.0),
                      winning_label=after, winning_label_is_new=bool(after > base.max()))
    click = out / "sam" / scene / "click.npz"
    if click.exists():
        mask = np.load(click)["mask"]
        sam_scores.update(click_iou=iou(mask, truth), click_grid_iou=iou(mask[::16, ::16].ravel(), target))
    # Export the sampled Pi3 point lattice with original and augmented FIRE3D IDs.
    import trimesh
    points = trimesh.load(pi3 / "data" / scene / "aligned_pcd.ply", process=False).vertices
    xyz = points.reshape(rgb.height // 2, rgb.width // 2, 3)[::8, ::8].reshape(-1, 3)
    assert len(xyz) == len(labels) and np.isfinite(xyz).all()
    np.savez_compressed(out / ("labeled-" + scene + ".npz"), xyz=xyz, original_ids=base,
                        augmented_ids=labels, units="Pi3 model units")
    overlay_masks = [None, base == before, labels == after, labels > base.max()]
    for col, grid in enumerate(overlay_masks):
        tile = rgb.copy()
        if grid is not None:
            draw = ImageDraw.Draw(tile)
            for y, x in zip(*np.where(grid.reshape(rgb.height // 16, rgb.width // 16))):
                px, py = int(16 * x), int(16 * y)
                draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill="#ffda18", outline="#402b00")
        board.paste(tile.resize((320, 240)), (320 * col, 40 + 250 * row))
    return {"scene": scene, "depth": depth_scores, "instances": sam_scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "pi3", "diagnostic", "single", "tabletop"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    board = Image.new("RGB", (1280, 540), "white")
    draw = ImageDraw.Draw(board)
    for col, name in enumerate(("RGB", "FIRE3D / best target ID", "SAM + FIRE3D / best target ID", "All newly assigned points")):
        draw.text((320 * col + 5, 8), name, fill="black", font=ImageFont.load_default(size=17))
    results = [score(args, scene, path, i, board) for i, (scene, path) in enumerate(
        [("webots_single_room", args.single), ("webots_tabletop_room", args.tabletop)])]
    board.save(args.results / "mask-comparison.png")
    (args.results / "scores.json").write_text(json.dumps(results, indent=2, allow_nan=False))
