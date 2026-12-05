"""Checked floor-relative collision box from an associated multiview DA3 mask."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

try:
    from ..indoor_static import da3_geometry, da3_observation, da3_scene_builder
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'indoor_static'))
    from da3_geometry import backproject_depth, camera_to_shared_world, load_prediction
    import da3_geometry, da3_observation, da3_scene_builder

SCHEMA = 'pwm.da3-multiview-object-proxy.v1'
CHECK_SCHEMA = 'pwm.da3-multiview-object-proxy-check.v1'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _positive_cells(low: float, high: float, size: float) -> tuple[int, ...]:
    if high <= low:
        return ()
    first = math.floor(low / size)
    last = math.ceil(high / size) - 1
    return tuple(range(first, last + 1))


def _infer(mask: np.ndarray, prediction, floor_plane: np.ndarray, static_voxels: set,
           voxel_size: float, scale: float, floor_cells: set, excludes_mask: bool) -> dict:
    if mask.shape != prediction.depth.shape or mask.shape[0] < 2:
        raise ValueError('aligned multiview mask stack must match at least two DA3 frames')
    points_by_frame = []
    total_kept = 0
    frame_counts = []
    frame_floor_support = []
    for i, (frame_mask, depth, intrinsics) in enumerate(zip(mask, prediction.depth, prediction.intrinsics)):
        ys, xs = np.nonzero(frame_mask)
        vals = depth[ys, xs]
        valid = np.isfinite(vals) & (vals > 0)
        ys, xs, vals = ys[valid], xs[valid], vals[valid]
        if len(vals) < 12:
            frame_counts.append(0); frame_floor_support.append(0.0); points_by_frame.append(np.empty((0,3))); continue
        med = float(np.median(vals)); mad = float(np.median(np.abs(vals-med)))
        keep = np.abs(vals-med) <= max(0.08, 3.5 * 1.4826 * mad)
        ys, xs, vals = ys[keep], xs[keep], vals[keep]
        if len(vals) < 12:
            frame_counts.append(0); frame_floor_support.append(0.0); points_by_frame.append(np.empty((0,3))); continue
        inv = np.linalg.inv(intrinsics)
        rays = np.stack((xs * inv[0, 0] + ys * inv[0, 1] + inv[0, 2],
                         xs * inv[1, 0] + ys * inv[1, 1] + inv[1, 2],
                         xs * inv[2, 0] + ys * inv[2, 1] + inv[2, 2]), axis=1).astype(float)
        points_by_frame.append(rays * vals[:, None])
        frame_counts.append(len(vals)); total_kept += len(vals)
        frame_floor_support.append(float(np.mean(vals <= 0)))
    if sum(c >= 12 for c in frame_counts) < 2 or total_kept < 24:
        return {'shape':'axis_aligned_box_proxy','status':'immovable','movable':False,
                'mobility_reason':'insufficient_multiview_depth_support','depth_samples':total_kept}
    # Pad and transform all views together: frame 0 remains the common origin.
    counts = [len(p) for p in points_by_frame]; width = max(counts)
    padded = np.zeros((len(counts), width, 3), dtype=np.float64)
    for i, p in enumerate(points_by_frame): padded[i,:len(p)] = p
    world_padded = camera_to_shared_world(padded, prediction.extrinsics)
    world = np.concatenate([world_padded[i,:n] for i,n in enumerate(counts) if n], axis=0) * scale
    plane = np.asarray(floor_plane, dtype=float); normal = plane[:3] / np.linalg.norm(plane[:3]); offset = plane[3] / np.linalg.norm(plane[:3])
    heights = world[:,0]*normal[0] + world[:,1]*normal[1] + world[:,2]*normal[2] + offset
    axis_x = np.array([1.,0.,0.]); axis_x -= normal * float(axis_x @ normal)
    if np.linalg.norm(axis_x) < 1e-6:
        axis_x = np.array([0.,0.,1.]); axis_x -= normal * float(axis_x @ normal)
    axis_x /= np.linalg.norm(axis_x); axis_z = np.cross(axis_x, normal); axis_z /= np.linalg.norm(axis_z)
    origin = -offset * normal; relative = world-origin
    coords = np.stack((relative[:,0]*axis_x[0]+relative[:,1]*axis_x[1]+relative[:,2]*axis_x[2], heights,
                       relative[:,0]*axis_z[0]+relative[:,1]*axis_z[1]+relative[:,2]*axis_z[2]), axis=1)
    bounds = np.percentile(coords, [5,95], axis=0); dims = bounds[1]-bounds[0]
    support = float(np.mean(np.abs(heights) <= max(.10, 1.5*voxel_size)))
    if not np.isfinite(dims).all() or np.any(dims < .06) or np.any(dims > 5):
        return {'shape':'axis_aligned_box_proxy','status':'immovable','movable':False,
                'mobility_reason':'implausible_or_unsupported_metric_bounds','depth_samples':total_kept,
                'debug_dims_m':np.round(dims,5).tolist()}
    center = (bounds[0]+bounds[1])/2; center[1] = max(0.,bounds[1,1])/2
    center_world = origin+axis_x*center[0]+normal*center[1]+axis_z*center[2]
    fx = _positive_cells(bounds[0,0],bounds[1,0],voxel_size); fz = _positive_cells(bounds[0,2],bounds[1,2],voxel_size)
    fh = _positive_cells(0.,dims[1],voxel_size)
    overlaps = any((x,z,h) in static_voxels for x in fx for z in fz for h in fh)
    footprint = {(x,z) for x in fx for z in fz}; covered = footprint & floor_cells
    coverage = len(covered)/len(footprint) if footprint else 0.
    full_support = bool(footprint) and covered == footprint
    movable = bool(excludes_mask and support >= .12 and not overlaps and full_support and total_kept >= 24 and sum(c>=12 for c in frame_counts)>=2)
    reason = ('object_voxels_may_be_included_in_static_scene' if overlaps else
              'scene_does_not_prove_object_voxels_excluded' if not excludes_mask else
              'incomplete_observed_floor_coverage' if not full_support else
              'supported_clearance_and_explicit_static_exclusion' if movable else
              'uncertain_support_or_static_geometry_overlap')
    return {'shape':'axis_aligned_box_proxy','status':'movable' if movable else 'immovable',
        'dimensions_m':np.round(dims,5).tolist(),'center_world_m':np.round(center_world,5).tolist(),
        'floor_support_fraction':round(support,6),'footprint_floor_coverage':round(coverage,6),
        'footprint_floor_cells':len(footprint),'depth_samples':total_kept,
        'supporting_frames':sum(c>=12 for c in frame_counts),'per_frame_depth_samples':frame_counts,
        'movable':movable,'mobility_reason':reason,
        'mass_kg':8.0 if movable else None,'friction':0.6 if movable else None,
        'visual_mesh':{'type':'box','dimensions_m':np.round(dims,5).tolist(),'center_world_m':np.round(center_world,5).tolist()},
        'collision_mesh':{'type':'box','dimensions_m':np.round(dims,5).tolist(),'center_world_m':np.round(center_world,5).tolist()}}


def build(association_run, proposal_run, rgb_source, da3_run, scene_dir, output_json) -> dict:
    paths = [Path(p).resolve() for p in (association_run, proposal_run, rgb_source, da3_run, scene_dir)]
    assoc, proposals, rgb, observation_dir, scene_dir = paths
    output = Path(output_json)
    if output.exists() or output.is_symlink(): raise ValueError('proxy output already exists')
    observation = da3_observation.check(observation_dir)
    scene_run = da3_scene_builder.check(scene_dir)
    scene_path = scene_dir/'scene.json'; scene = json.loads(scene_path.read_text())
    if scene_run.get('association_run') != str(assoc) or Path(scene_run.get('proposal_run','')) != proposals or Path(scene_run.get('rgb_source','')) != rgb:
        raise ValueError('checked scene was not built with the supplied association, proposals, and RGB')
    mask, lineage = da3_scene_builder._association_mask_binding(assoc, proposals, rgb, observation_dir, observation)
    prediction = da3_geometry.load_prediction(observation_dir/'prediction.npz')
    static = scene['static_geometry']; floor = scene['floor']
    scale = float(scene['source']['eye_height_calibration']['depth_to_scene_scale'])
    excluded = static.get('excluded_object_mask_sha256') == lineage['combined_aligned_mask_sha256']
    proxy = _infer(mask, prediction, np.asarray(floor['plane']), {tuple(map(int,x)) for x in static['voxels_xzh']},
        float(static['voxel_size_m']), scale, {tuple(map(int,x)) for x in floor['cells_xz']}, excluded)
    result = {'schema':SCHEMA,'inputs':{'association_run':str(assoc),'proposal_run':str(proposals),'rgb_source':str(rgb),
        'da3_run':str(observation_dir),'scene_dir':str(scene_dir),'association_sha256':sha(assoc/'association.json'),
        'proposal_manifest_sha256':sha(proposals/'manifest.json'),'rgb_manifest_sha256':sha(rgb/'manifest.json'),
        'da3_run_sha256':sha(observation_dir/'run.json'),'da3_prediction_sha256':sha(observation_dir/'prediction.npz'),
        'scene_run_sha256':sha(scene_dir/'run.json'),'scene_sha256':sha(scene_path)},
        'mask_lineage':lineage,'alignment':{'method':'scene_builder._association_mask_binding',
        'depth_to_scene_scale_applied_once':scale,'static_scene_excludes_object_mask':excluded},'proxy':proxy}
    output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    return result


def check(artifact_json, association_run, proposal_run, rgb_source, da3_run, scene_dir) -> dict:
    artifact=Path(artifact_json); recorded=json.loads(artifact.read_text())
    with tempfile.TemporaryDirectory(prefix='.da3-multiview-object-check-',dir=artifact.resolve().parent) as tmp:
        expected=build(association_run,proposal_run,rgb_source,da3_run,scene_dir,Path(tmp)/'proxy.json')
    checks={'schema':recorded.get('schema')==SCHEMA,'recomputed':recorded==expected}
    return {'schema':CHECK_SCHEMA,'status':'complete' if all(checks.values()) else 'failed','checks':checks}


def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='command',required=True)
    r=s.add_parser('run'); r.add_argument('association_run',type=Path); r.add_argument('proposal_run',type=Path); r.add_argument('rgb_source',type=Path); r.add_argument('da3_run',type=Path); r.add_argument('scene_dir',type=Path); r.add_argument('output_json',type=Path)
    c=s.add_parser('check'); c.add_argument('artifact_json',type=Path); c.add_argument('association_run',type=Path); c.add_argument('proposal_run',type=Path); c.add_argument('rgb_source',type=Path); c.add_argument('da3_run',type=Path); c.add_argument('scene_dir',type=Path)
    a=p.parse_args()
    try:
        out=build(a.association_run,a.proposal_run,a.rgb_source,a.da3_run,a.scene_dir,a.output_json) if a.command=='run' else check(a.artifact_json,a.association_run,a.proposal_run,a.rgb_source,a.da3_run,a.scene_dir)
        print(json.dumps(out,sort_keys=True))
    except (ValueError,OSError,KeyError,TypeError) as e: p.exit(2,f'{e}\n')

if __name__=='__main__': main()
