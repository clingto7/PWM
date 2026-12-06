"""Generate and place a Hunyuan3D low-poly mesh for a checked single-frame object.

The saved SAM selection is reused verbatim. Metric placement uses the DA3 box
as a weak extent prior; the generated mesh and its hull remain separately
inspectable and do not silently replace the checked scene's collision layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .da3_single_completion import combine_obj, sha
from ..indoor_objects import object_physics, skeleton_mesh_bridge

SCHEMA = "pwm.da3-single-lowpoly.v1"


def run(reconstruction: Path, da3_dir: Path, proposals_path: Path,
        output: Path, weights: Path, provider=None, object_id: str | None = None) -> dict:
    import trimesh

    reconstruction, da3_dir, proposals_path, output, weights = (
        Path(p).resolve() for p in (reconstruction, da3_dir, proposals_path, output, weights))
    if output.exists() and any(output.iterdir()):
        raise ValueError("low-poly output directory must be empty")
    previous = json.loads((reconstruction / "run.json").read_text())
    objects_doc = json.loads((reconstruction / "objects.json").read_text())
    entries = objects_doc["objects"]
    if object_id is None:
        if len(entries) != 1:
            raise ValueError("choose --object-id when the scene has multiple objects")
        object_id = entries[0]["object_id"]
    match = [entry for entry in entries if entry["object_id"] == object_id]
    if len(match) != 1:
        raise ValueError("object ID is absent or ambiguous")
    object_path = reconstruction / match[0]["record"]
    obj = json.loads(object_path.read_text())
    scene = json.loads((reconstruction / "scene.json").read_text())
    if previous.get("status") != "complete" or obj.get("schema") != "pwm.da3-single-object-candidate.v1":
        raise ValueError("checked single-frame reconstruction required")
    if sha(proposals_path) != previous["inputs"]["sam_proposals_sha256"]:
        raise ValueError("SAM proposal archive differs from reconstruction")
    frames = json.loads((da3_dir / "run.json").read_text())["input"]["frames"]
    if len(frames) != 1:
        raise ValueError("one input frame required")
    rgb_path = da3_dir / "inputs" / frames[0]["file"]
    if sha(rgb_path) != previous["inputs"]["rgb_sha256"]:
        raise ValueError("source RGB differs from reconstruction")
    with np.load(proposals_path, allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"], dtype=bool)
    selected_index = obj["inference"]["sam_proposal_index"]
    if selected_index < 0 or selected_index >= len(masks):
        raise ValueError("selected SAM proposal index out of range")
    mask = masks[selected_index]
    if hashlib.sha256(np.packbits(mask).tobytes()).hexdigest() != obj["inference"]["sam_mask_sha256"]:
        raise ValueError("selected SAM mask differs from reconstruction")
    if mask.shape != np.asarray(Image.open(rgb_path)).shape[:2]:
        raise ValueError("selected SAM mask and image dimensions differ")
    output.mkdir(parents=True, exist_ok=True)
    rgba, crop = skeleton_mesh_bridge.prepare_rgba(rgb_path, mask)
    rgba_path = output / "visual_input.png"
    rgba.save(rgba_path)
    raw_path = output / "hunyuan_raw.glb"
    if provider is None:
        import torch
        torch.manual_seed(42)
    model_record = (provider or object_physics.hunyuan_provider)(rgba_path, raw_path, weights)
    object_physics.validate_visual_glb(raw_path)
    low_path = output / "hunyuan_lowpoly.glb"
    low_path.write_bytes(raw_path.read_bytes())
    decimation = object_physics.decimate_visual_glb(low_path)
    model_mesh = trimesh.load(low_path, force="mesh", process=False)
    if len(model_mesh.faces) < 4 or not np.isfinite(model_mesh.vertices).all():
        raise ValueError("generated mesh has invalid geometry")
    source_bounds = np.asarray(model_mesh.bounds, dtype=np.float64)
    source_size = source_bounds[1] - source_bounds[0]
    if np.any(source_size <= 1e-6):
        raise ValueError("generated mesh has degenerate bounds")
    proxy = obj["proxy"]
    target_size = np.asarray(proxy["dimensions_m"], dtype=np.float64)
    target_center = np.asarray(proxy["center_world_m"], dtype=np.float64)
    floor_plane = np.asarray(scene["floor"]["plane"], dtype=np.float64)
    floor_y = -float(floor_plane[3] + floor_plane[0]*target_center[0] +
                     floor_plane[2]*target_center[2]) / float(floor_plane[1])
    target_center[1] = floor_y + target_size[1]/2
    # This is an extent fit, not a recovered object pose. Preserve the model's
    # non-box silhouette, then ground it on the inferred support plane.
    scale_xyz = target_size / source_size
    fitted = model_mesh.copy()
    fitted.vertices = ((np.asarray(model_mesh.vertices) - source_bounds.mean(axis=0))
                       * scale_xyz + target_center)
    fitted.export(output / "object_visual.obj")
    hull = fitted.convex_hull
    if len(hull.faces) < 4 or not hull.is_watertight:
        raise ValueError("generated collision hull is invalid")
    hull.export(output / "object_collision_hull.obj")
    other_objects = [(entry["object_id"], reconstruction / entry["mesh"])
                     for entry in entries if entry["object_id"] != object_id]
    combine_obj(output / "visual_complete_hunyuan.obj", [
        ("observed_static", reconstruction / "visual.obj"),
        ("inferred_floor", reconstruction / "inferred_floor.obj"),
        ("hunyuan_lowpoly_object", output / "object_visual.obj"),
        *other_objects])
    output_doc = {
        "schema": SCHEMA, "status": "candidate", "source_reconstruction_sha256": sha(reconstruction / "run.json"),
        "source_object_sha256": sha(object_path), "object_id": object_id,
        "source_rgb_sha256": sha(rgb_path), "selected_sam_index": selected_index,
        "selected_mask_pixels_sha256": obj["inference"]["sam_mask_sha256"],
        "crop": crop, "model": model_record, "model_seed": 42 if provider is None else None,
        "decimation": decimation,
        "fit": {"method": "axis_aligned_extent_and_floor_contact_from_DA3_proxy",
                "model_bounds": source_bounds.tolist(), "scale_xyz": scale_xyz.tolist(),
                "world_center_m": target_center.tolist(), "world_dimensions_m": target_size.tolist(),
                "floor_y_m": floor_y, "yaw_verified": False,
                "hidden_geometry_verified": False},
        "geometry": {"visual_faces": len(fitted.faces), "hull_faces": len(hull.faces),
                     "hull_watertight": bool(hull.is_watertight)},
        "collision_policy": "candidate_convex_hull_not_yet_used_in_physics",
        "scene_visual": "visual_complete_hunyuan.obj",
        "files": {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    (output / "lowpoly.json").write_text(json.dumps(output_doc, indent=2, sort_keys=True) + "\n")
    return output_doc


def check(output: Path) -> dict:
    output = Path(output)
    doc = json.loads((output / "lowpoly.json").read_text())
    if doc.get("schema") != SCHEMA or doc.get("status") != "candidate":
        raise ValueError("invalid low-poly record")
    if any(sha(output / name) != digest for name, digest in doc["files"].items()):
        raise ValueError("low-poly artifact hash mismatch")
    if doc["geometry"]["visual_faces"] > object_physics.VISUAL_FACE_TARGET:
        raise ValueError("low-poly face target exceeded")
    if not doc["geometry"]["hull_watertight"]:
        raise ValueError("collision hull is open")
    return {"passed": True, "files": len(doc["files"]), "visual_faces": doc["geometry"]["visual_faces"]}


def run_all(reconstruction: Path, da3_dir: Path, proposals_path: Path,
            output: Path, weights: Path, provider=None) -> dict:
    """Model every discovered object, then assemble one full-scene visual."""
    output = Path(output).resolve()
    reconstruction = Path(reconstruction).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("low-poly scene output directory must be empty")
    entries = json.loads((reconstruction / "objects.json").read_text())["objects"]
    output.mkdir(parents=True, exist_ok=True)
    models = []
    parts = [("observed_static", reconstruction / "visual.obj"),
             ("inferred_floor", reconstruction / "inferred_floor.obj")]
    for entry in entries:
        object_id = entry["object_id"]
        result = run(reconstruction, da3_dir, proposals_path,
                     output / object_id, weights, provider=provider, object_id=object_id)
        models.append({"object_id":object_id,
                       "record":f"{object_id}/lowpoly.json",
                       "visual":f"{object_id}/object_visual.obj",
                       "collision_hull":f"{object_id}/object_collision_hull.obj",
                       "visual_faces":result["geometry"]["visual_faces"]})
        parts.append((object_id, output / object_id / "object_visual.obj"))
    combine_obj(output / "visual_complete_hunyuan.obj", parts)
    document = {"schema":"pwm.da3-single-lowpoly-scene.v1", "status":"complete",
                "source_reconstruction_sha256":sha(reconstruction / "run.json"),
                "objects":models, "object_count":len(models),
                "scene_visual":"visual_complete_hunyuan.obj",
                "scene_visual_sha256":sha(output / "visual_complete_hunyuan.obj")}
    (output / "lowpoly_scene.json").write_text(json.dumps(document,indent=2,sort_keys=True)+"\n")
    return document


def check_all(output: Path) -> dict:
    output = Path(output)
    doc = json.loads((output / "lowpoly_scene.json").read_text())
    if doc.get("schema") != "pwm.da3-single-lowpoly-scene.v1" or doc.get("status") != "complete":
        raise ValueError("invalid low-poly scene record")
    if doc["object_count"] != len(doc["objects"]):
        raise ValueError("low-poly scene object count differs")
    if sha(output / doc["scene_visual"]) != doc["scene_visual_sha256"]:
        raise ValueError("low-poly scene visual hash mismatch")
    for entry in doc["objects"]:
        if check(output / entry["object_id"])["visual_faces"] != entry["visual_faces"]:
            raise ValueError("object face count differs")
    return {"passed":True,"objects":doc["object_count"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    for name in ("reconstruction", "da3_dir", "proposals", "output", "weights"):
        run_parser.add_argument(name, type=Path)
    run_parser.add_argument("--object-id")
    check_parser = sub.add_parser("check")
    check_parser.add_argument("output", type=Path)
    all_parser = sub.add_parser("run-all")
    for name in ("reconstruction", "da3_dir", "proposals", "output", "weights"):
        all_parser.add_argument(name, type=Path)
    check_all_parser = sub.add_parser("check-all")
    check_all_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = (run(args.reconstruction, args.da3_dir, args.proposals, args.output, args.weights,
                  object_id=args.object_id)
              if args.command == "run" else
              run_all(args.reconstruction, args.da3_dir, args.proposals, args.output, args.weights)
              if args.command == "run-all" else
              check_all(args.output) if args.command == "check-all" else check(args.output))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
