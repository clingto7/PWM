"""Checked floor-relative collision box from an associated multiview DA3 mask."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

try:
    from ..indoor_static import da3_geometry, da3_observation, da3_scene_builder
    from . import da3_mask_proxy, object_physics
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'indoor_static'))
    import da3_geometry, da3_observation, da3_scene_builder
    import da3_mask_proxy, object_physics

SCHEMA = 'pwm.da3-multiview-object-proxy.v1'
CHECK_SCHEMA = 'pwm.da3-multiview-object-proxy-check.v1'


def _static_components(voxels: set[tuple[int, int, int]]) -> list[set[tuple[int, int, int]]]:
    """Return 6-connected components of the static voxel occupancy."""
    remaining = set(voxels)
    components = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        component = {seed}
        stack = [seed]
        while stack:
            x, z, h = stack.pop()
            for neighbor in ((x-1,z,h),(x+1,z,h),(x,z-1,h),(x,z+1,h),(x,z,h-1),(x,z,h+1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


def _project_static_voxel(voxel, prediction, scale, voxel_size, origin, axis_x, normal, axis_z, mask,
                          depth_tolerance):
    """Count selected-mask and depth-consistent observations of one voxel center."""
    x, z, h = voxel
    point_world = origin + axis_x*((x+.5)*voxel_size) + normal*((h+.5)*voxel_size) + axis_z*((z+.5)*voxel_size)
    point_shared = point_world / scale
    # Undo the shared-world y-up conversion, then use each exact DA3 w2c pose
    # expressed relative to frame zero (the same transform as camera_to_shared_world).
    point_anchor_cv = point_shared * np.array([1., -1., 1.])
    r0, t0 = prediction.extrinsics[0,:,:3], prediction.extrinsics[0,:,3]
    visible_frames = mask_frames = agreement_frames = 0
    details = []
    for i, (intrinsics, ext) in enumerate(zip(prediction.intrinsics, prediction.extrinsics)):
        rotation, translation = ext[:,:3], ext[:,3]
        relative_rotation = r0 @ rotation.T
        relative_translation = t0 - relative_rotation @ translation
        camera_point = relative_rotation.T @ (point_anchor_cv-relative_translation)
        if not np.isfinite(camera_point).all() or camera_point[2] <= 0:
            continue
        projected = intrinsics @ camera_point
        u, v = int(np.rint(projected[0]/projected[2])), int(np.rint(projected[1]/projected[2]))
        height, width = prediction.depth[i].shape
        if not (0 <= u < width and 0 <= v < height):
            continue
        visible_frames += 1
        observed_depth_m = float(prediction.depth[i,v,u]) * scale
        selected = bool(mask[i,v,u])
        depth_delta = abs(observed_depth_m-float(camera_point[2]*scale))
        agrees = depth_delta <= depth_tolerance
        if selected:
            mask_frames += 1
            if agrees:
                agreement_frames += 1
        details.append({'frame_index':i,'pixel_xy':[u,v],'selected_mask':selected,
                        'depth_delta_m':round(depth_delta,6),
                        'depth_agrees':bool(agrees)})
    return {'voxel_xzh':list(voxel),'visible_frames':visible_frames,'selected_mask_frames':mask_frames,
            'depth_agreement_frames':agreement_frames,'frame_evidence':details}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _positive_cells(low: float, high: float, size: float) -> tuple[int, ...]:
    return da3_mask_proxy._positive_volume_cells(low, high, size)


def _infer(mask: np.ndarray, prediction, floor_plane: np.ndarray, static_voxels: set,
           voxel_size: float, scale: float, floor_cells: set, excludes_mask: bool) -> dict:
    if mask.shape != prediction.depth.shape or mask.shape[0] < 2:
        raise ValueError('aligned multiview mask stack must match at least two DA3 frames')
    points_by_frame = []
    total_kept = 0
    frame_counts = []
    for i, (frame_mask, depth, intrinsics) in enumerate(zip(mask, prediction.depth, prediction.intrinsics)):
        ys, xs = np.nonzero(frame_mask)
        vals = depth[ys, xs]
        valid = np.isfinite(vals) & (vals > 0)
        ys, xs, vals = ys[valid], xs[valid], vals[valid]
        if len(vals) < 12:
            frame_counts.append(0); points_by_frame.append(np.empty((0,3))); continue
        med = float(np.median(vals)); mad = float(np.median(np.abs(vals-med)))
        keep = np.abs(vals-med) <= max(0.08, 3.5 * 1.4826 * mad)
        ys, xs, vals = ys[keep], xs[keep], vals[keep]
        if len(vals) < 12:
            frame_counts.append(0); points_by_frame.append(np.empty((0,3))); continue
        inv = np.linalg.inv(intrinsics)
        rays = np.stack((xs * inv[0, 0] + ys * inv[0, 1] + inv[0, 2],
                         xs * inv[1, 0] + ys * inv[1, 1] + inv[1, 2],
                         xs * inv[2, 0] + ys * inv[2, 1] + inv[2, 2]), axis=1).astype(float)
        points_by_frame.append(rays * vals[:, None])
        frame_counts.append(len(vals)); total_kept += len(vals)
    if sum(c >= 12 for c in frame_counts) < 2 or total_kept < 24:
        return {'shape':'axis_aligned_box_proxy','status':'immovable','movable':False,
                'mobility_reason':'insufficient_multiview_depth_support','depth_samples':total_kept}
    # Pad and transform all views together: frame 0 remains the common origin.
    counts = [len(p) for p in points_by_frame]; width = max(counts)
    padded = np.zeros((len(counts), width, 3), dtype=np.float64)
    for i, p in enumerate(points_by_frame): padded[i,:len(p)] = p
    world_padded = da3_geometry.camera_to_shared_world(padded, prediction.extrinsics)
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
    box_voxels = {(x,z,h) for x in fx for z in fz for h in fh}
    overlapping_voxels = static_voxels & box_voxels
    depth_tolerance = max(1.5 * voxel_size, .02 * float(np.linalg.norm(dims)))
    components = _static_components(static_voxels)
    component_by_voxel = {}
    for component_index, component in enumerate(components):
        for voxel in component:
            component_by_voxel[voxel] = (component_index, component)
    component_compact = {}
    for component_index, component in enumerate(components):
        spans = np.array([max(v[a] for v in component)-min(v[a] for v in component)+1
                          for a in range(3)], dtype=float)
        # A compact remnant may exceed the fitted box by one voxel at each
        # face. Larger components are treated as connected architecture.
        limits = np.array([len(fx), len(fz), len(fh)], dtype=float) + 2.0
        component_compact[component_index] = bool(np.all(spans <= limits))
    evidence_by_voxel = {}
    residual_voxels = set()
    ignored_records = []
    for voxel in sorted(overlapping_voxels):
        evidence = _project_static_voxel(voxel, prediction, scale, voxel_size, origin, axis_x, normal,
                                         axis_z, mask, depth_tolerance)
        evidence_by_voxel[voxel] = evidence
        component_index, _component = component_by_voxel[voxel]
        compact = component_compact[component_index]
        supported = (evidence['depth_agreement_frames'] >= 3 and evidence['visible_frames'] > 0 and
                     2 * evidence['depth_agreement_frames'] > evidence['visible_frames'])
        if compact and supported:
            residual_voxels.add(voxel)
        else:
            ignored_records.append({**evidence, 'component_index':component_index,
                'component_compact':compact,
                'ignored_reason':'architecture_connected_component' if not compact else
                    'insufficient_multiview_mask_depth_evidence'})
    remaining_static_voxels = static_voxels - residual_voxels
    overlaps = bool(remaining_static_voxels & box_voxels)
    footprint = {(x,z) for x in fx for z in fz}; covered = footprint & floor_cells
    coverage = len(covered)/len(footprint) if footprint else 0.
    full_support = bool(footprint) and covered == footprint
    # A resting object occludes its own underlying floor. Infer support for
    # this object only when the fitted floor is observed around its footprint
    # and its depth includes near-floor contact. Never add these cells to the
    # scene's player-traversable floor.
    outer_ring = ({(x,z) for x in range(min(fx)-1, max(fx)+2)
                   for z in range(min(fz)-1, max(fz)+2)} - footprint) if footprint else set()
    ring_coverage = len(outer_ring & floor_cells) / len(outer_ring) if outer_ring else 0.0
    sides = {
        'left': [(min(fx)-1,z) for z in fz] if footprint else [],
        'right': [(max(fx)+1,z) for z in fz] if footprint else [],
        'near': [(x,min(fz)-1) for x in fx] if footprint else [],
        'far': [(x,max(fz)+1) for x in fx] if footprint else [],
    }
    side_counts = {name: sum(cell in floor_cells for cell in cells) for name,cells in sides.items()}
    occlusion_support = bool(footprint and coverage >= .5 and ring_coverage >= .5
                             and all(count > 0 for count in side_counts.values())
                             and support >= .12)
    support_mode = ('observed_full_footprint' if full_support else
                    'inferred_object_only_from_floor_ring_and_contact' if occlusion_support else
                    'unsupported')
    movable = bool(excludes_mask and support >= .12 and not overlaps and
                   (full_support or occlusion_support) and total_kept >= 24 and
                   sum(c>=12 for c in frame_counts)>=2)
    reason = ('object_voxels_may_be_included_in_static_scene' if overlaps else
              'scene_does_not_prove_object_voxels_excluded' if not excludes_mask else
              'incomplete_observed_floor_coverage' if support_mode == 'unsupported' else
              'supported_clearance_and_explicit_static_exclusion' if movable else
              'uncertain_support_or_static_geometry_overlap')
    return {'shape':'axis_aligned_box_proxy','status':'movable' if movable else 'immovable',
        'dimensions_m':np.round(dims,5).tolist(),'center_world_m':np.round(center_world,5).tolist(),
        'floor_support_fraction':round(support,6),'footprint_floor_coverage':round(coverage,6),
        'footprint_floor_cells':len(footprint),'depth_samples':total_kept,
        'support_mode':support_mode,
        'inferred_object_support_cells_xz':[list(cell) for cell in sorted(footprint-floor_cells)]
            if support_mode == 'inferred_object_only_from_floor_ring_and_contact' else [],
        'support_evidence':{'observed_footprint_cells':len(covered),
            'outer_ring_observed_cells':len(outer_ring & floor_cells),
            'outer_ring_cells':len(outer_ring),'outer_ring_coverage':round(ring_coverage,6),
            'observed_side_cells':side_counts,
            'policy':{'minimum_observed_footprint_fraction':.5,
                      'minimum_outer_ring_fraction':.5,
                      'minimum_observed_cells_per_side':1,
                      'minimum_near_floor_depth_fraction':.12,
                      'inferred_cells_are_player_traversable':False}},
        'supporting_frames':sum(c>=12 for c in frame_counts),'per_frame_depth_samples':frame_counts,
        'movable':movable,'mobility_reason':reason,
        'ignored_static_voxels_xzh':[list(v) for v in sorted(overlapping_voxels-residual_voxels)],
        'residual_object_voxels_xzh':[list(v) for v in sorted(residual_voxels)],
        'static_overlap_evidence':{'policy':'compact_6_connected_component_and_multiview_mask_depth',
            'depth_tolerance_m':round(depth_tolerance,6),'minimum_depth_agreement_frames':3,
            'visible_frame_rule':'strict majority of frames with center projection inside DA3 image',
            'selected_mask_frames_required':True,
            'ignored_voxels':ignored_records,
            'reclassified_voxels':[evidence_by_voxel[v] for v in sorted(residual_voxels)]},
        'mass_kg':round(float(np.prod(dims)) * object_physics.MASS_DENSITY, 5) if movable else None,
        'friction':object_physics.FRICTION if movable else None,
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
