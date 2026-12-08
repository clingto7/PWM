"""Single RGB reconstruction with bounded inferred floor and a separate object.

The only inference inputs are the checked DA3 RGB observation and SAM2 mask
proposals from the same RGB frame. Inferred support is explicitly recorded and
never presented as directly observed floor evidence.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import da3_floor_support, da3_observation, da3_scene_builder
from ..indoor_objects import da3_mask_proxy, object_physics
from .da3_geometry import load_prediction

SCHEMA = "pwm.da3-single-completion.v1"
CELL_M = 0.1
MAX_BRIDGE_M = 4.5
PLAYER_RADIUS_M = 0.18
STRUCTURAL_SLIVER_MIN_HEIGHT_M = 2.5
STRUCTURAL_SLIVER_MIN_ASPECT_RATIO = 2.0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def discover_objects(rgb: np.ndarray, masks: np.ndarray, scores: np.ndarray,
                     prediction, process_res: int) -> list[dict]:
    """Find every distinct floor-supported 3D instance in SAM proposals.

    This uses depth relative to the measured floor, never color, image row, or
    a predetermined number of objects. Planar floor/wall proposals fail the
    above-floor volume or floor-contact checks. Tall narrow wall fragments
    may spuriously touch the fitted floor, so their metric shape is excluded.
    Unsupported or missed objects
    remain an explicit coverage limitation of the single-view observation.
    """
    h, w = rgb.shape[:2]
    if (masks.ndim != 3 or masks.shape[1:] != (h, w) or
            scores.shape != (len(masks),)):
        raise ValueError("SAM mask shape differs from the checked RGB frame")
    _, first, final = da3_mask_proxy.preprocess_rgb(rgb, process_res)
    support = da3_floor_support.fit_floor_support(
        prediction.depth, prediction.intrinsics, prediction.extrinsics)
    plane = np.asarray(support.plane)
    candidates = []
    for index, mask in enumerate(masks):
        quality = float(scores[index])
        if quality < .8:
            continue
        ys, xs = np.nonzero(mask)
        area = len(xs)
        if not int(.002 * h * w) <= area <= int(.35 * h * w):
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)
        aligned = da3_mask_proxy.align_mask(mask, first, final)
        try:
            probe = da3_mask_proxy._proxy(
                aligned, prediction.depth[0], prediction.intrinsics[0],
                prediction.extrinsics[0], plane, set(), CELL_M,
                float(support.scale), True, set())
        except ValueError:
            continue
        if probe["floor_support_fraction"] < .05:
            continue
        extent_x, extent_y, extent_z = probe["dimensions_m"]
        if (extent_y >= STRUCTURAL_SLIVER_MIN_HEIGHT_M and
                extent_y >= STRUCTURAL_SLIVER_MIN_ASPECT_RATIO * max(extent_x, extent_z)):
            continue
        candidates.append({"index": index, "mask": mask, "area": area,
                           "bbox_xyxy_px": [x0, y0, x1, y1],
                           "floor_support_fraction": probe["floor_support_fraction"],
                           "sam_score": round(quality, 6)})
    candidates.sort(key=lambda c: (-c["area"], -c["sam_score"], c["index"]))
    groups = []
    for candidate in candidates:
        for group in groups:
            anchor = group[0]["mask"]
            intersection = np.count_nonzero(candidate["mask"] & anchor)
            union = candidate["area"] + group[0]["area"] - intersection
            if intersection / union >= .75:
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    selected = []
    for group in groups:
        chosen = sorted(group, key=lambda c: (-c["area"], -c["sam_score"], c["index"]))[0]
        x0, y0, x1, y1 = chosen["bbox_xyxy_px"]
        selected.append({**chosen,
            "truncated_edges": [edge for edge, yes in (("left", x0 == 0),
                ("right", x1 == w), ("top", y0 == 0), ("bottom", y1 == h)) if yes],
            "group_size": len(group)})
    selected.sort(key=lambda c: (c["bbox_xyxy_px"][0], c["bbox_xyxy_px"][1], c["index"]))
    return selected


def infer_floor_cells(observed: set[tuple[int, int]], obstacles: set[tuple[int, int]],
                      *, cell_m: float = CELL_M, max_bridge_m: float = MAX_BRIDGE_M) -> tuple[set[tuple[int, int]], dict]:
    """Extend a measured level floor toward the camera within its visible fan.

    The inference uses no engine floor geometry. The minimum visible floor must
    be nearby and have support on both sides of the camera-forward axis.
    """
    forward = [z for _, z in observed if z > 0]
    if not forward:
        raise ValueError("no measured floor in front of the input camera")
    near = min(forward)
    if near * cell_m > max_bridge_m:
        raise ValueError("nearest measured floor exceeds bounded bridge distance")
    anchors = [(x, z) for x, z in observed if near <= z <= near + 12 and z > 0]
    slopes = np.asarray([x/z for x, z in anchors], dtype=np.float64)
    if len(slopes) < 20:
        raise ValueError("too few measured floor anchors for planar support")
    left = max(-.7, float(np.percentile(slopes, 10)))
    right = min(.7, float(np.percentile(slopes, 90)))
    if left > -.1 or right < .1:
        raise ValueError("measured floor does not bracket the camera-forward route")
    radius_cells = math.ceil(PLAYER_RADIUS_M/cell_m) + 1
    limit = min(math.floor(max_bridge_m/cell_m), near + 10)
    inferred = set()
    for z in range(-radius_cells, limit+1):
        for x in range(-math.ceil(.7*max(0,z))-radius_cells,
                       math.ceil(.7*max(0,z))+radius_cells+1):
            if z <= radius_cells + 2:
                # The player's full footprint needs a short contiguous seed
                # under the camera before the visible-floor fan widens.
                allowed = abs(x) <= radius_cells
            else:
                allowed = left*z-1 <= x <= right*z+1
            if allowed and (x,z) not in observed and (x,z) not in obstacles:
                inferred.add((x,z))
    return inferred, {"method": "bounded_camera_to_measured_floor_plane_fan",
                      "nearest_observed_floor_m": round(near*cell_m, 4),
                      "forward_limit_m": round(limit*cell_m, 4),
                      "slope_bounds": [round(left, 6), round(right, 6)],
                      "source": "DA3 measured floor plane and observed cells; not engine truth"}


def infer_occluded_floor_cells(observed: set[tuple[int,int]],
                               already_inferred: set[tuple[int,int]],
                               obstacles: set[tuple[int,int]], proxy: dict,
                               *, cell_m: float = CELL_M) -> tuple[set[tuple[int,int]], dict]:
    """Bridge the selected object's shadow only where floor is seen on both sides."""
    cx, _, cz = proxy["center_world_m"]
    sx, _, sz = proxy["dimensions_m"]
    front, back = cz-sz/2, cz+sz/2
    if front <= 0 or sx <= 0 or sz <= 0:
        raise ValueError("object proxy must be in front of the source camera")
    slope_left, slope_right = (cx-sx/2)/front, (cx+sx/2)/front
    start = math.ceil(back/cell_m)
    end = min(max(z for _,z in observed), math.floor((back+6.0)/cell_m))
    max_gap_cells = math.ceil(min(3.0,max(1.0,3*sx))/cell_m)
    rows = {}
    for x,z in observed:
        rows.setdefault(z,[]).append(x)
    for xs in rows.values():
        xs.sort()
    inferred = set()
    stopped_by_wall_at = None
    for z in range(start,end+1):
        center = round(cx/cz*z)
        if any((x,z) in obstacles for x in range(center-1,center+2)):
            stopped_by_wall_at = z
            break
        xs = rows.get(z,[])
        if len(xs) < 2:
            continue
        left = math.ceil(slope_left*z)-1
        right = math.floor(slope_right*z)+1
        for x in range(left,right+1):
            if (x,z) in observed or (x,z) in already_inferred or (x,z) in obstacles:
                continue
            at = bisect.bisect_left(xs,x)
            if 0 < at < len(xs) and xs[at]-xs[at-1] <= max_gap_cells:
                inferred.add((x,z))
    return inferred, {"method":"two_sided_floor_support_inside_object_occlusion_cone",
                      "object_front_m":round(front,4),"object_back_m":round(back,4),
                      "shadow_slope_bounds":[round(slope_left,6),round(slope_right,6)],
                      "maximum_lateral_gap_m":round(max_gap_cells*cell_m,4),
                      "forward_limit_m":round(end*cell_m,4),
                      "stopped_by_static_wall_m":round(stopped_by_wall_at*cell_m,4) if stopped_by_wall_at is not None else None,
                      "source":"object proxy and laterally bracketed DA3 floor; not engine truth"}


def write_inferred_floor(path: Path, cells: set[tuple[int,int]], plane: list[float], cell_m: float) -> None:
    normal = np.asarray(plane[:3], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    origin = -float(plane[3])/np.linalg.norm(plane[:3])*normal
    axis_x, axis_z = da3_scene_builder._basis(normal)
    with path.open("w") as stream:
        stream.write("# inferred planar support; not directly observed\ng inferred_floor\n")
        for x,z in sorted(cells):
            for dx,dz in ((0,0),(0,1),(1,1),(1,0)):
                p = origin + (x+dx)*cell_m*axis_x + (z+dz)*cell_m*axis_z
                stream.write("v %.6f %.6f %.6f\n" % tuple(p))
        for i in range(len(cells)):
            stream.write("f %d %d %d %d\n" % tuple(4*i+j for j in (1,2,3,4)))


def write_object_box(path: Path, proxy: dict) -> None:
    cx,cy,cz = proxy["center_world_m"]
    sx,sy,sz = proxy["dimensions_m"]
    with path.open("w") as stream:
        stream.write("# separate observed-depth object box; hidden thickness uncertain\ng object_proxy\n")
        for dx,dy,dz in ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                         (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)):
            stream.write("v %.6f %.6f %.6f\n" % (cx+dx*sx/2,cy+dy*sy/2,cz+dz*sz/2))
        for face in ((1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(4,8,5,1)):
            stream.write("f %d %d %d %d\n" % face)


def complete_box_depth(proxy: dict, floor_cells: set[tuple[int,int]],
                       static_voxels: set[tuple[int,int,int]], cell_m: float) -> dict:
    """Add an explicitly inferred hidden depth while holding the front fixed."""
    result = json.loads(json.dumps(proxy))
    sx, sy, observed_depth = result["dimensions_m"]
    completed_depth = max(observed_depth, min(sx, sy))
    front = result["center_world_m"][2] - observed_depth/2
    result["dimensions_m"][2] = round(completed_depth, 5)
    result["center_world_m"][2] = round(front + completed_depth/2, 5)
    result["shape_completion"] = {
        "method": "box_width_height_prior_keep_visible_front",
        "observed_depth_extent_m": observed_depth,
        "inferred_hidden_depth_m": round(completed_depth-observed_depth, 5),
        "certainty": "prior_not_observed"}
    cx, _, cz = result["center_world_m"]
    xs = da3_mask_proxy._positive_volume_cells(cx-sx/2,cx+sx/2,cell_m)
    zs = da3_mask_proxy._positive_volume_cells(cz-completed_depth/2,cz+completed_depth/2,cell_m)
    hs = da3_mask_proxy._positive_volume_cells(0,sy,cell_m)
    footprint = {(x,z) for x in xs for z in zs}
    result["footprint_floor_cells"] = len(footprint)
    result["footprint_floor_coverage"] = round(len(footprint & floor_cells)/len(footprint),6) if footprint else 0
    result["static_clearance"] = not any((x,z,h) in static_voxels for x,z in footprint for h in hs)
    return result


def combine_obj(output: Path, parts: list[tuple[str, Path]]) -> None:
    """Write one inspectable mesh with independent named component groups."""
    offset = 0
    with output.open("w") as stream:
        stream.write("# observed static, inferred floor, and separate object\n")
        for label, path in parts:
            vertices, faces = [], []
            for line in path.read_text().splitlines():
                if line.startswith("v "):
                    vertices.append(line)
                elif line.startswith("f "):
                    face = [int(value) for value in line.split()[1:]]
                    if not face or min(face) < 1:
                        raise ValueError("OBJ face has invalid vertex index")
                    faces.append(face)
            if any(max(face) > len(vertices) for face in faces):
                raise ValueError("OBJ face refers to a missing vertex")
            stream.write(f"g {label}\n")
            for vertex in vertices:
                stream.write(vertex + "\n")
            for face in faces:
                stream.write("f " + " ".join(str(index+offset) for index in face) + "\n")
            offset += len(vertices)


def _outputs(root: Path) -> dict[str,str]:
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "run.json"}


def run(da3_dir: Path, proposals_path: Path, output: Path, sam_weights: Path | None = None) -> dict:
    da3_dir, proposals_path, output = map(lambda p: Path(p).resolve(),
                                           (da3_dir, proposals_path, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("completion output directory must be empty")
    record = da3_observation.check(da3_dir)
    frames = record["input"]["frames"]
    if len(frames) != 1 or not record.get("metric"):
        raise ValueError("checked single-frame metric DA3 observation required")
    rgb_path = da3_dir/"inputs"/frames[0]["file"]
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    with np.load(proposals_path, allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"], dtype=bool)
        scores = np.asarray(archive["scores"], dtype=np.float32)
    expected, first, final = da3_mask_proxy.preprocess_rgb(rgb, record["parameters"]["process_res"])
    prediction = load_prediction(da3_dir/"prediction.npz")
    with np.load(da3_dir/"prediction.npz", allow_pickle=False) as archive:
        processed = archive["processed_images"] if "processed_images" in archive else None
    if processed is None or not np.array_equal(processed[0], expected):
        raise ValueError("DA3 processed RGB differs from SAM source frame")
    selected = discover_objects(rgb, masks, scores, prediction, record["parameters"]["process_res"])
    aligned_masks = [da3_mask_proxy.align_mask(item["mask"], first, final) for item in selected]
    exclusion = np.logical_or.reduce(aligned_masks) if aligned_masks else None
    mask_hash = (hashlib.sha256(np.packbits(exclusion).tobytes()).hexdigest()
                 if exclusion is not None else None)
    output.mkdir(parents=True, exist_ok=True)
    measured = output/"measured"
    measured.mkdir()
    exclusion_info = ({"selected_mask_pixels_sha256":mask_hash,
                       "sam_archive_sha256":sha(proposals_path),
                       "sam_indices":[item["index"] for item in selected],
                       "rgb_sha256":sha(rgb_path)} if selected else None)
    base = da3_scene_builder.build(da3_dir/"prediction.npz", measured,
        exclude_aligned_mask=exclusion[None] if exclusion is not None else None,
        exclusion_provenance=exclusion_info)
    observed = {tuple(row) for row in base["floor"]["cells_xz"]}
    obstacle_columns = {(x,z) for x,z,h in base["static_geometry"]["voxels_xzh"]
                        if 2 <= h <= 18}
    near_inferred, near_inference = infer_floor_cells(observed, obstacle_columns)
    scene = json.loads(json.dumps(base))
    scene["mesh"]["inferred_floor"] = "inferred_floor.obj"
    scene["mesh"]["combined_visual"] = "visual_complete.obj"
    scene["mesh"]["separate_objects"] = [f"objects/object_{i:03d}.obj" for i in range(len(selected))]
    static = scene["static_geometry"]
    static_voxels = {tuple(row) for row in static["voxels_xzh"]}
    objects = []
    occluded_inferred = set()
    occlusion_inferences = []
    object_dir = output/"objects"
    object_dir.mkdir()
    for i, (item, aligned) in enumerate(zip(selected, aligned_masks)):
        raw_proxy = da3_mask_proxy._proxy(aligned, prediction.depth[0], prediction.intrinsics[0],
            prediction.extrinsics[0], np.asarray(scene["floor"]["plane"]),
            static_voxels, float(static["voxel_size_m"]),
            float(scene["source"]["eye_height_calibration"]["depth_to_scene_scale"]),
            True, observed|near_inferred)
        raw_proxy = complete_box_depth(raw_proxy, observed|near_inferred,
            static_voxels, float(static["voxel_size_m"]))
        shadow, detail = infer_occluded_floor_cells(
            observed,near_inferred|occluded_inferred,obstacle_columns,raw_proxy)
        occluded_inferred |= shadow
        occlusion_inferences.append({"object_id":f"object_{i:03d}",**detail})
        provisional = (raw_proxy["footprint_floor_coverage"] == 1 and
                       raw_proxy["static_clearance"] and
                       raw_proxy["depth_samples"] >= 24 and raw_proxy["dimensions_m"][1] >= .15)
        item_hash = hashlib.sha256(np.packbits(item["mask"]).tobytes()).hexdigest()
        obj = {"schema":"pwm.da3-single-object-candidate.v1",
               "object_id":f"object_{i:03d}",
               "shape":"axis_aligned_box_extent_prior", "proxy":raw_proxy,
               "mobility_status":"provisional_inferred_support" if provisional else "uncertain_static",
               "inference":{"sam_proposal_index":item["index"],
                            "sam_mask_sha256":item_hash,
                            "bbox_xyxy_px":item["bbox_xyxy_px"],
                            "truncated_edges":item["truncated_edges"],
                            "floor_support_fraction":item["floor_support_fraction"],
                            "sam_score":item["sam_score"],
                            "mask_group_size":item["group_size"],
                            "source_rgb_sha256":sha(rgb_path),
                            "hidden_depth_and_cropped_extent_uncertain":True}}
        save(object_dir/f"object_{i:03d}.json",obj)
        write_object_box(object_dir/f"object_{i:03d}.obj",raw_proxy)
        objects.append(obj)
    inferred = near_inferred | occluded_inferred
    scene["floor"].update({"observed_cells_xz":[list(row) for row in sorted(observed)],
                           "inferred_cells_xz":[list(row) for row in sorted(inferred)],
                           "near_camera_inferred_cells_xz":[list(row) for row in sorted(near_inferred)],
                           "object_occlusion_inferred_cells_xz":[list(row) for row in sorted(occluded_inferred)],
                           "inferred_cell_count":len(inferred),
                           "cells_xz":[list(row) for row in sorted(observed|inferred)],
                           "completion":{"near_camera":near_inference,
                                         "object_occlusion":occlusion_inferences}})
    scene["limitations"].extend([
        "near-camera floor is a bounded planar prior, not direct visual evidence",
        "floor behind the object is inferred only between laterally observed floor cells; hidden pits remain possible"])
    save(output/"scene.json",scene)
    save(output/"objects.json",{"schema":"pwm.da3-single-objects.v1",
        "objects":[{"object_id":obj["object_id"],
                    "record":f"objects/{obj['object_id']}.json",
                    "mesh":f"objects/{obj['object_id']}.obj"} for obj in objects],
        "object_count":len(objects),"selection_method":"SAM2_proposals_DA3_floor_relative_3D_contact",
        "coverage_limit":"single-view proposals can miss or merge objects; unsupported objects require review"})
    if len(objects) == 1:
        scene["mesh"]["separate_object"] = "object.obj"
        save(output/"object.json",objects[0])
        (output/"object.obj").write_bytes((object_dir/"object_000.obj").read_bytes())
        save(output/"scene.json",scene)
    write_inferred_floor(output/"inferred_floor.obj",inferred,scene["floor"]["plane"],CELL_M)
    # The measured static mesh excludes the selected object. Keep it separate
    # from both the inferred support and the independent box visual.
    (output/"visual.obj").write_bytes((measured/"visual.obj").read_bytes())
    (output/"collision.obj").write_bytes((measured/"collision.obj").read_bytes())
    combine_obj(output/"visual_complete.obj",[("observed_static",output/"visual.obj"),
        ("inferred_floor",output/"inferred_floor.obj")] +
        [(obj["object_id"],object_dir/f"{obj['object_id']}.obj") for obj in objects])
    weights_hash = sha(sam_weights/"model.safetensors") if sam_weights else None
    result = {"schema":SCHEMA,"status":"complete",
              "inputs":{"da3_dir":str(da3_dir),"da3_run_sha256":sha(da3_dir/"run.json"),
                        "rgb_sha256":sha(rgb_path),"sam_proposals_path":str(proposals_path),
                        "sam_proposals_sha256":sha(proposals_path),
                        "sam_weights_path":str(sam_weights.resolve()) if sam_weights else None,
                        "sam_weights_sha256":weights_hash},
              "outputs":_outputs(output)}
    save(output/"run.json",result)
    return result


def check(output: Path) -> dict:
    output = Path(output).resolve()
    recorded = json.loads((output/"run.json").read_text())
    if recorded.get("schema") != SCHEMA or recorded.get("status") != "complete":
        raise ValueError("invalid single-completion run record")
    inputs = recorded["inputs"]
    da3_dir = Path(inputs["da3_dir"])
    proposals = Path(inputs["sam_proposals_path"])
    weights = Path(inputs["sam_weights_path"]) if inputs.get("sam_weights_path") else None
    if (sha(da3_dir/"run.json") != inputs["da3_run_sha256"] or
            sha(proposals) != inputs["sam_proposals_sha256"] or
            (weights and sha(weights/"model.safetensors") != inputs["sam_weights_sha256"])):
        raise ValueError("input lineage changed")
    if _outputs(output) != recorded["outputs"]:
        raise ValueError("output artifact hash mismatch")
    with tempfile.TemporaryDirectory(prefix="pwm-single-completion-check-", dir=output.parent) as temp:
        rebuilt = run(da3_dir, proposals, Path(temp)/"rebuilt", weights)
    if rebuilt["outputs"] != recorded["outputs"]:
        raise ValueError("single reconstruction is not deterministic")
    return {"passed":True,"schema":SCHEMA,"outputs":len(recorded["outputs"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("da3_dir", type=Path)
    r.add_argument("proposals", type=Path)
    r.add_argument("output", type=Path)
    r.add_argument("--sam-weights", type=Path)
    c = sub.add_parser("check")
    c.add_argument("output", type=Path)
    args = p.parse_args()
    result = run(args.da3_dir,args.proposals,args.output,args.sam_weights) if args.command == "run" else check(args.output)
    print(json.dumps(result,sort_keys=True))


if __name__ == "__main__":
    main()
