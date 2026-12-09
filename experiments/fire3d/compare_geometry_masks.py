"""Run the two indoor RGBs independently. Model inputs never include Webots labels."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fire3d_single_image import write_scene
from prepare_pi3_rgb import native_camera_map

SCENES = ("webots_single_room", "webots_tabletop_room")


def da3(args):
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(str(args.weights)).eval().cuda()
    for scene in SCENES:
        rgb = args.images / (scene + ".jpg")
        w, h = Image.open(rgb).size
        pred = model.inference([str(rgb)], process_res=504, process_res_method="upper_bound_resize",
                               infer_gs=False)
        z = pred.depth[0]
        k = pred.intrinsics[0]
        y, x = np.indices(z.shape, dtype=np.float32)
        points = np.stack([(x - k[0, 2]) * z / k[0, 0],
                           (y - k[1, 2]) * z / k[1, 1], z], axis=-1)
        points, camera, valid = native_camera_map(points, np.isfinite(z) & (z > 0), k, w, h)
        dest = args.output / scene / "single_image"
        write_scene(dest, scene, rgb, w, h, points, camera)
        (dest / "single_image_valid.txt").write_text(scene + "\n")
        np.savez_compressed(dest / "da3.npz", valid=valid, metric=bool(pred.is_metric),
                            depth=z, K=k)


def sam_masks(model, embedding, prompts, wh):
    w, h = wh
    masks, scores = [], []
    for chunk in np.array_split(prompts, (len(prompts) + 31) // 32):
        points = torch.tensor(chunk * [1024 / w, 1024 / h], dtype=torch.float32, device="cuda")
        pred = model(image_embeddings=embedding, input_points=points[None, :, None],
                     multimask_output=True)
        score, best = pred.iou_scores[0].max(-1)
        logit = pred.pred_masks[0, torch.arange(len(chunk), device="cuda"), best]
        masks.extend((logit > 0).cpu().numpy())
        scores.extend(score.float().cpu().tolist())
    return np.array(masks), np.array(scores)


def augment(masks, scores, wh, baseline, out):
    w, h = wh
    selected = []
    labels = baseline.copy()
    records = []
    big_masks = []
    for i in scores.argsort()[::-1]:
        mask = masks[i]
        if scores[i] < .80 or not .0005 < mask.mean() < .70:
            continue
        if any((mask & prev).sum() / (mask | prev).sum() >= .80 for prev in selected):
            continue
        selected.append(mask)
        full = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST))
        grid = full[::16, ::16].reshape(-1)
        if grid.sum() < 3 or grid.mean() > .15:
            continue
        if any((grid & (labels == label)).sum() / (grid | (labels == label)).sum() >= .65
               for label in np.unique(labels)):
            continue
        fresh = grid & (labels <= baseline.max())
        if fresh.sum() < max(3, .8 * grid.sum()):
            continue
        new_id = labels.max() + 1
        labels[fresh] = new_id
        records.append((new_id, scores[i], fresh.sum()))
        big_masks.append(full)
    np.savez_compressed(out, labels=labels, proposals=np.asarray(records).reshape(-1, 3),
                        accepted_masks=np.asarray(big_masks, bool).reshape(-1, h, w),
                        baseline=baseline, auto_candidates=len(selected))


@torch.inference_mode()
def sam(args):
    import pickle
    from transformers import Sam2Model
    model = Sam2Model.from_pretrained(str(args.weights), local_files_only=True).eval().cuda()
    for scene in SCENES:
        im = Image.open(args.images / (scene + ".jpg")).convert("RGB")
        w, h = im.size
        image = np.array(im.resize((1024, 1024), Image.Resampling.BILINEAR), np.float32) / 255
        image = (image - [.485, .456, .406]) / [.229, .224, .225]
        emb = model.get_image_embeddings(torch.tensor(image.transpose(2, 0, 1),
                                         dtype=torch.float32, device="cuda")[None])
        prompts = np.array([((x + .5) * w / 32, (y + .5) * h / 24)
                            for y in range(24) for x in range(32)])
        masks, scores = sam_masks(model, emb, prompts, im.size)
        root = args.output / scene
        root.mkdir(parents=True)
        path = args.baseline / scene / "perception/single_image" / scene / "point_instance_masks.pkl"
        with path.open("rb") as stream:
            baseline = pickle.load(stream)["pred"]
        augment(masks, scores, im.size, baseline, root / "auto.npz")
        if scene == "webots_tabletop_room":
            # One manual positive click selected visually on the original RGB.
            xy = np.array([[314., 307.]])
            mask, score = sam_masks(model, emb, xy, im.size)
            full = np.array(Image.fromarray(mask[0]).resize(im.size, Image.Resampling.NEAREST))
            np.savez_compressed(root / "click.npz", mask=full, score=score, xy=xy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("da3", "sam"))
    for name in ("weights", "images", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="FIRE3D perception runs from Pi3 input")
    a = p.parse_args()
    if a.mode == "sam" and a.baseline is None:
        p.error("sam requires --baseline")
    torch.manual_seed(42)
    (da3 if a.mode == "da3" else sam)(a)
