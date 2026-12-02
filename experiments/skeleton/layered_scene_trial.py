"""Offline outdoor-scene proxy trial from saved DA3 and SAM observations.

Produces an image-textured road surface, a separate non-road depth shell, and
simple grounded boxes for compact SAM instances. These are review artifacts,
not replacement scene/physics artifacts. No model inference is performed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from observation import align_sam_mask
from scene_support import select_support_plane


def choose_ground_masks(masks, subject, core):
    """Choose SAM surfaces that explain the subject-adjacent measured ground."""
    total = max(1, int(core.sum()))
    ranked = []
    for index, mask in masks.items():
        area = float(mask.mean())
        if not .03 <= area <= .65:
            continue
        overlap = int((mask & core).sum())
        precision = overlap / max(1, int(mask.sum()))
        subject_fraction = int((mask & subject).sum()) / max(1, int(subject.sum()))
        if overlap / total < .07 or precision < .55 or subject_fraction >= .1:
            continue
        ranked.append((overlap, index, mask))
    ranked.sort(reverse=True)
    result = np.zeros_like(core)
    chosen = []
    for _, index, mask in ranked:
        gained = int((mask & core & ~result).sum()) / total
        if gained < .07:
            continue
        result |= mask
        chosen.append(index)
    return result & ~subject, chosen


def bridge_visible_road(near, far, subject, max_gap_rows=12):
    """Join adjacent road proposals across a narrow segmentation seam."""
    near_rows = np.flatnonzero(near.any(axis=1))
    far_rows = np.flatnonzero(far.any(axis=1))
    if not len(near_rows) or not len(far_rows):
        return None
    near_top, far_bottom = int(near_rows[0]), int(far_rows[-1])
    gap = near_top - far_bottom - 1
    if not 0 <= gap <= max_gap_rows:
        return None
    near_cols = np.flatnonzero(near[near_top:min(near_top+4,len(near))].any(axis=0))
    far_cols = np.flatnonzero(far[max(0,far_bottom-3):far_bottom+1].any(axis=0))
    if not len(near_cols) or not len(far_cols):
        return None
    left = max(int(near_cols[0]), int(far_cols[0]))
    right = min(int(near_cols[-1]), int(far_cols[-1]))
    if right-left < 8:
        return None
    joined = near | far
    joined[far_bottom+1:near_top,left:right+1] = True
    return joined & ~subject


def extend_road_with_adjacent_proposal(near, masks, chosen, subject, depth):
    """Add a compact far road proposal if its footprint touches the near road."""
    near_rows = np.flatnonzero(near.any(axis=1))
    if not len(near_rows):
        return near, None
    near_top = int(near_rows[0])
    near_depth = float(np.median(depth[near & np.isfinite(depth)]))
    options = []
    for index, mask in masks.items():
        if index in chosen:
            continue
        area = float(mask.mean())
        rows, cols = np.nonzero(mask)
        if not len(rows) or not .003 <= area <= .08:
            continue
        width, height = int(cols.max()-cols.min()+1), int(rows.max()-rows.min()+1)
        if width < 24 or width / height < 2 or not 0 <= near_top-int(rows.max())-1 <= 12:
            continue
        if float(np.median(depth[mask & np.isfinite(depth)])) < near_depth*1.5:
            continue
        joined = bridge_visible_road(near, mask, subject)
        if joined is not None:
            options.append((int(mask.sum()), index, joined))
    if not options:
        return near, None
    _, index, joined = max(options)
    return joined, index


def camera_basis(coeff):
    a, b, _ = coeff
    normal = np.array([-a, -b, 1.0], dtype=float)
    normal /= np.linalg.norm(normal)
    forward = np.array([0.0, 1.0, 0.0])
    forward -= np.dot(forward, normal) * normal
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, normal)
    return right, forward, normal


def projected_points(depth, intrinsics, coeff):
    row, col = np.indices(depth.shape)
    rx = (col - intrinsics[0,2]) / intrinsics[0,0]
    rz = -(row - intrinsics[1,2]) / intrinsics[1,1]
    a, b, c = coeff
    denominator = rz - a * rx - b
    ground_depth = np.divide(c, denominator, out=np.full_like(rx, np.nan),
                             where=np.abs(denominator) > 1e-8)
    right, forward, normal = camera_basis(coeff)

    def transform(distance):
        xyz = np.stack((rx * distance, distance, rz * distance), axis=-1)
        return xyz @ np.stack((right, forward, normal), axis=1)

    return transform(depth), transform(ground_depth), ground_depth


def sampled_mesh(points, valid, step, *, depth=None, max_neighbor_ratio=None):
    """Triangulate an image lattice; invalid depth edges remain open."""
    height, width = valid.shape
    rows = np.unique(np.r_[np.arange(0, height, step), height-1])
    cols = np.unique(np.r_[np.arange(0, width, step), width-1])
    vertices = points[np.ix_(rows, cols)].reshape(-1, 3)
    accepted = valid[np.ix_(rows, cols)] & np.isfinite(vertices.reshape(len(rows), len(cols), 3)).all(axis=-1)
    if depth is not None and max_neighbor_ratio is not None:
        sampled_depth = depth[np.ix_(rows, cols)]
    faces = []
    span = len(cols)
    for row in range(len(rows)-1):
        for col in range(len(cols)-1):
            a = row*span+col
            b, c, d = a+1, a+span, a+span+1
            # Image row increases downward. Reverse screen-space winding so
            # the world-facing side is visible to one-sided rasterizers.
            for triangle in ((a,c,b), (b,c,d)):
                ij = [(index//span,index%span) for index in triangle]
                if not all(accepted[r,c] for r,c in ij):
                    continue
                if depth is not None and max_neighbor_ratio is not None:
                    values = [sampled_depth[r,c] for r,c in ij]
                    if max(values) / max(min(values), 1e-6) > max_neighbor_ratio:
                        continue
                faces.append(triangle)
    uv = np.stack(np.meshgrid(cols/(width-1), 1-rows/(height-1)), axis=-1).reshape(-1, 2)
    faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if not len(faces):
        return vertices[:0], uv[:0], faces
    used, remapped = np.unique(faces, return_inverse=True)
    return vertices[used], uv[used], remapped.reshape(-1, 3)


def write_textured_obj(path, vertices, uv, faces, material):
    with path.open('w') as out:
        out.write('mtllib layers.mtl\nusemtl '+material+'\n')
        for x, y, z in vertices:
            out.write(f'v {x:.6f} {y:.6f} {z:.6f}\n')
        for u, v in uv:
            out.write(f'vt {u:.6f} {v:.6f}\n')
        for a, b, c in faces+1:
            out.write(f'f {a}/{a} {b}/{b} {c}/{c}\n')


def write_boxes_obj(path, boxes):
    with path.open('w') as out:
        out.write('mtllib layers.mtl\nusemtl proxy\n')
        for box_index, box in enumerate(boxes):
            cx,cy,cz = box['center_xyz_m']
            sx,sy,sz = box['size_xyz_m']
            base = 8 * box_index
            for dz in (-sz/2,sz/2):
                for dy in (-sy/2,sy/2):
                    for dx in (-sx/2,sx/2):
                        out.write(f'v {cx+dx:.6f} {cy+dy:.6f} {cz+dz:.6f}\n')
            for a,b,c in ((1,3,2),(2,3,4),(5,6,7),(6,8,7),
                          (1,2,5),(2,6,5),(3,7,4),(4,7,8),
                          (1,5,3),(3,5,7),(2,4,6),(4,8,6)):
                out.write(f'f {base+a} {base+b} {base+c}\n')


def padded_backdrop(image, subject, padding_fraction=.25):
    """Fill the removed subject and repeat view edges for a visual-only shell."""
    result = image.copy()
    height, width = subject.shape
    for row in range(height):
        missing = np.flatnonzero(subject[row])
        if not len(missing):
            continue
        left = max(0, int(missing[0])-1)
        right = min(width-1, int(missing[-1])+1)
        if left == right:
            result[row,missing] = result[row,left]
        else:
            weight = ((missing-left)/(right-left))[:,None]
            result[row,missing] = ((1-weight)*result[row,left] +
                                   weight*result[row,right]).astype(np.uint8)
    padding = int(round(width*padding_fraction))
    return np.pad(result,((0,0),(padding,padding),(0,0)),mode='edge'),padding


def fill_subject_road_occlusion(road, subject):
    """Visual-only road behind the removed controlled body."""
    filled=road.copy()
    for row in np.flatnonzero(subject.any(axis=1) & road.any(axis=1)):
        car_x=np.flatnonzero(subject[row])
        road_x=np.flatnonzero(road[row])
        if road_x[0]<car_x[0] and road_x[-1]>car_x[-1]:
            filled[row,car_x[0]:car_x[-1]+1]=True
    return filled


def choose_collision_limit(depth_bands):
    """Keep a far road band only while DA3 and the projected surface agree."""
    limit = depth_bands[0]['ray_depth_m'][1]
    for band in depth_bands[1:]:
        if (band['pixels'] < 100 or band['plane_residual_p90_m'] is None
                or band['plane_residual_p90_m'] > .45
                or band['depth_ratio_error_p90'] > .25):
            break
        limit = band['ray_depth_m'][1]
    return limit


def connected_road_mesh(vertices, faces, subject_xy):
    """Area and reach of the face component nearest the subject."""
    if not len(faces):
        return {'area_m2':0.0,'forward_from_subject_m':None,'faces':0}
    parent = np.arange(len(faces))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    edges = {}
    for face_index, triangle in enumerate(faces):
        for a,b in ((triangle[0],triangle[1]),(triangle[1],triangle[2]),
                    (triangle[2],triangle[0])):
            edge = (min(a,b),max(a,b))
            if edge in edges:
                parent[find(face_index)] = find(edges[edge])
            else:
                edges[edge] = face_index
    centers = vertices[faces].mean(axis=1)
    distance = np.linalg.norm(centers[:,:2]-subject_xy,axis=1)
    roots = np.array([find(index) for index in range(len(faces))])
    counts = np.bincount(roots,minlength=len(faces))
    closest = np.full(len(faces),np.inf)
    np.minimum.at(closest,roots,distance)
    nearby = np.flatnonzero((counts>0)&(closest<=5))
    root = int(nearby[np.argmax(counts[nearby])]) if len(nearby) else int(roots[np.argmin(distance)])
    selected = roots==root
    triangles = vertices[faces[selected]]
    edges_a = triangles[:,1,:2]-triangles[:,0,:2]
    edges_b = triangles[:,2,:2]-triangles[:,0,:2]
    area = .5*np.abs(edges_a[:,0]*edges_b[:,1]-edges_a[:,1]*edges_b[:,0]).sum()
    return {'area_m2':round(float(area),1),
            'forward_from_subject_m':round(float(triangles[:,:,1].max()-subject_xy[1]),1),
            'faces':int(selected.sum())}


def proxy_boxes(candidates, masks, ground_mask, subject, intrinsics, coeff, basis):
    """Approximate grounded compact instances without a generative 3D model."""
    boxes = []
    for candidate in candidates:
        index = candidate['index']
        if index not in masks or not candidate.get('contact', {}).get('supported'):
            continue
        mask = masks[index]
        area = float(mask.mean())
        if not .001 <= area <= .05 or candidate['contour'] < .6:
            continue
        if (mask & subject).sum() / max(1, mask.sum()) > .05:
            continue
        if (mask & ground_mask).sum() / max(1, mask.sum()) > .25:
            continue
        x0, y0, x1, y1 = candidate['bbox_xyxy_depth']
        if min(x1-x0, y1-y0) < 8 or (x1-x0) / max(y1-y0,1) > 5:
            continue
        depth = candidate['median_depth']
        u = (x0+x1)/2
        rx = (u-intrinsics[0,2])/intrinsics[0,0]
        rz = -(y1-intrinsics[1,2])/intrinsics[1,1]
        a, b, c = coeff
        bottom_depth = c / (rz-a*rx-b)
        if not np.isfinite(bottom_depth) or bottom_depth <= 0 or bottom_depth > 80:
            continue
        camera_position = np.array([rx*bottom_depth,bottom_depth,rz*bottom_depth])
        right, forward, normal = basis
        center = np.array([camera_position@right,camera_position@forward,camera_position@normal])
        width = max(.4, (x1-x0)/intrinsics[0,0]*depth)
        height = max(.35, (y1-y0)/intrinsics[1,1]*depth)
        length = max(.5, width)
        center[2] += height/2
        corners = np.array([[center[0]+dx*width/2,
                             center[1]+dy*length/2,
                             center[2]+dz*height/2]
                            for dx in (-1,1) for dy in (-1,1) for dz in (-1,1)])
        camera_corners = corners @ np.stack(basis,axis=1).T
        projected_x = intrinsics[0,0]*camera_corners[:,0]/camera_corners[:,1]+intrinsics[0,2]
        projected_y = -intrinsics[1,1]*camera_corners[:,2]/camera_corners[:,1]+intrinsics[1,2]
        projected_bbox = [float(projected_x.min()),float(projected_y.min()),
                          float(projected_x.max()),float(projected_y.max())]
        projection_iou = _bbox_iou(projected_bbox,candidate['bbox_xyxy_depth'])
        box = {'sam_index':int(index), 'center_xyz_m':center.round(3).tolist(),
               'size_xyz_m':[round(float(width),3),round(float(length),3),round(float(height),3)],
               'median_depth_m':round(float(depth),3),
               'ground_contact_depth_m':round(float(bottom_depth),3),
               'projected_bbox_iou':round(float(projection_iou),3),
               'collision_candidate':bool(width>=.8 and height>=.6 and projection_iou>=.4)}
        if any(_bbox_iou(candidate['bbox_xyxy_depth'], other['_bbox']) > .5 for other in boxes):
            continue
        box['_bbox'] = candidate['bbox_xyxy_depth']
        boxes.append(box)
    for box in boxes:
        del box['_bbox']
    return boxes


def _bbox_iou(a, b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    return overlap/max(1,area_a+area_b-overlap)


def run(case, output, max_road_m=80, max_collision_m=60,
        inferred_collision_limit_m=0):
    source = case/'automatic'
    scene = json.loads((source/'run/scene.json').read_text())
    selection = json.loads((source/'observation/selection.json').read_text())
    prediction = np.load(source/'observation/inputs/prediction.npz')
    depth = prediction['depth'][0]
    intrinsics = prediction['intrinsics'][0]
    height, width = depth.shape
    subject = np.asarray(Image.open(source/'observation/inputs/car_mask.png').convert('L').resize(
        (width,height),Image.Resampling.NEAREST)) > 127
    with np.load(source/'observation/sam2_masks.npz') as proposals:
        masks = {int(index):align_sam_mask(proposals['masks_256'][index],
                                           (width,height),proposals['image_transform'])
                 for index in proposals['selected']}
    row, col = np.indices(depth.shape)
    xx = (col-intrinsics[0,2])/intrinsics[0,0]*depth
    yy = depth
    zz = -(row-intrinsics[1,2])/intrinsics[1,1]*depth
    cap = scene['sector']['extent_evidence']['resource_radius_limit_m']
    valid = ~subject & np.isfinite(depth) & (depth>0) & (depth<cap)
    coeff, support, _ = select_support_plane(
        xx,yy,zz,valid,subject,scene['ground']['heightmap_method']['ground_inlier_m'])
    if not np.allclose(coeff, scene['ground']['plane_z_ax_by_c'], atol=1e-4):
        raise ValueError('saved support fit was not reproduced')
    core = support & (depth<=scene['ground']['heightmap_method']['near_depth_m'])
    road_mask, selected = choose_ground_masks(masks,subject,core)
    road_mask, far_index = extend_road_with_adjacent_proposal(
        road_mask,masks,selected,subject,depth)
    if far_index is not None:
        selected.append(far_index)
    world_depth, world_ground, ground_depth = projected_points(depth,intrinsics,coeff)
    visible_road = (road_mask & np.isfinite(ground_depth) & (ground_depth>0) &
                    (ground_depth<=max_road_m))
    visual_road = fill_subject_road_occlusion(visible_road,subject)
    road_vertices, road_uv, road_faces = sampled_mesh(world_ground,visual_road,2)
    road_deltas = np.abs(zz - (coeff[0]*xx+coeff[1]*yy+coeff[2]))
    potential = visible_road & (ground_depth<=max_collision_m) & np.isfinite(road_deltas)
    depth_bands = []
    bounds = [0, min(20,max_collision_m)]
    if max_collision_m > 20:
        bounds.append(min(40,max_collision_m))
    if max_collision_m > 40:
        bounds.append(max_collision_m)
    for lower, upper in zip(bounds[:-1],bounds[1:]):
        band = potential & (ground_depth>=lower) & (ground_depth<upper)
        depth_bands.append({'ray_depth_m':[lower,upper],
                            'pixels':int(band.sum()),
                            'plane_residual_p90_m':round(float(np.quantile(road_deltas[band],.9)),3) if band.any() else None,
                            'depth_ratio_error_p90':round(float(np.quantile(np.abs(depth[band]-ground_depth[band])/ground_depth[band],.9)),3) if band.any() else None})
    # A far road mask is useful as visual evidence even when DA3 disagrees with
    # the plane. Advance the collision candidate only through supported bands.
    evidence_limit = choose_collision_limit(depth_bands)
    collision_limit = evidence_limit
    if far_index is not None and inferred_collision_limit_m:
        collision_limit = min(max_collision_m,
                              max(evidence_limit,inferred_collision_limit_m))
    collision_mask = visible_road & (ground_depth<=collision_limit)
    collision_vertices, collision_uv, collision_faces = sampled_mesh(
        world_ground,collision_mask,2)
    corridor = None
    if collision_limit > evidence_limit:
        subject_y = float(scene['car']['initial_position_m'][1])
        half_width = max(2.,float(scene['car']['size_m'][0])/2+.75)
        ground_z = float(np.median(world_ground[core,2]))
        start_y, end_y = subject_y-2.,collision_limit
        corridor_vertices=np.array([
            [-half_width,start_y,ground_z],[half_width,start_y,ground_z],
            [-half_width,end_y,ground_z],[half_width,end_y,ground_z]])
        corridor_uv=np.zeros((4,2))
        corridor_faces=np.array([[0,1,2],[1,3,2]],dtype=np.int32)
        offset=len(collision_vertices)
        collision_vertices=np.concatenate((collision_vertices,corridor_vertices))
        collision_uv=np.concatenate((collision_uv,corridor_uv))
        collision_faces=np.concatenate((collision_faces,corridor_faces+offset))
        corridor={'width_m':round(half_width*2,2),
                  'start_forward_m':round(start_y-subject_y,2),
                  'end_forward_m':round(end_y-subject_y,2),
                  'basis':'global near-road plane; unverified beyond DA3 agreement'}
    # All observed non-road pixels become a visual depth shell. A wide visual
    # backdrop covers sky, disocclusion holes, and a small camera-yaw margin.
    environment = ~road_mask & ~subject & np.isfinite(depth) & (depth>0) & (depth<=80)
    env_vertices, env_uv, env_faces = sampled_mesh(
        world_depth,environment,3,depth=depth,max_neighbor_ratio=1.2)
    backdrop_image,padding = padded_backdrop(prediction['processed_images'][0],subject)
    backdrop_depth = np.full(backdrop_image.shape[:2],120.0)
    backdrop_intrinsics = intrinsics.copy()
    backdrop_intrinsics[0,2] += padding
    backdrop_points, _, _ = projected_points(backdrop_depth,backdrop_intrinsics,coeff)
    back_vertices, back_uv, back_faces = sampled_mesh(
        backdrop_points,np.ones(backdrop_depth.shape,bool),4)
    boxes = proxy_boxes(selection['candidates'],masks,road_mask,subject,
                        intrinsics,coeff,camera_basis(coeff))
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('output directory is not empty')
    Image.fromarray(backdrop_image[:,padding:padding+width]).save(output/'texture.png')
    Image.fromarray(backdrop_image).save(output/'backdrop_texture.png')
    (output/'layers.mtl').write_text(
        'newmtl image\nKd 1 1 1\nmap_Kd texture.png\n'
        'newmtl backdrop\nKd 1 1 1\nmap_Kd backdrop_texture.png\n'
        'newmtl proxy\nKd 0.2 0.7 0.2\n')
    write_textured_obj(output/'road_visual.obj',road_vertices,road_uv,road_faces,'image')
    write_textured_obj(output/'road_collision_candidate.obj',collision_vertices,
                       collision_uv,collision_faces,'image')
    write_textured_obj(output/'environment_visual.obj',env_vertices,env_uv,env_faces,'image')
    write_textured_obj(output/'backdrop_visual.obj',back_vertices,back_uv,back_faces,'backdrop')
    write_boxes_obj(output/'object_proxy_boxes.obj',boxes)
    compared = collision_mask & np.isfinite(road_deltas)
    connected = connected_road_mesh(collision_vertices[:len(collision_vertices)-(4 if corridor else 0)],
                                     collision_faces[:len(collision_faces)-(2 if corridor else 0)],
                                     np.asarray(scene['car']['initial_position_m'][:2]))
    result = {'image':case.name,'road_sam_indices':selected,
              'road_visible_pixels':int(visible_road.sum()),
              'road_triangles':len(road_faces),
              'environment_triangles':len(env_faces),
              'backdrop_triangles':len(back_faces),
              'backdrop_horizontal_padding_fraction':.25,
              'road_proxy_max_forward_m':round(float(road_vertices[np.unique(road_faces),1].max()),1) if len(road_faces) else None,
              'road_max_ray_depth_m':max_road_m,
              'collision_candidate_max_ray_depth_m':collision_limit,
              'collision_evidence_limit_m':evidence_limit,
              'inferred_collision':bool(collision_limit>evidence_limit),
              'inferred_corridor':corridor,
              'collision_resource_cap_m':max_collision_m,
              'adjacent_far_road_sam_index':far_index,
              'collision_candidate_connected':connected,
              'road_depth_plane_residual_p90_m':round(float(np.quantile(road_deltas[compared],.9)),3) if compared.any() else None,
              'road_depth_plane_residual_gt_50cm_fraction':round(float((road_deltas[compared]>.5).mean()),3) if compared.any() else None,
              'road_depth_bands':depth_bands,
              'static_proxy_boxes':boxes,
              'status':'offline visual and collision candidates; physics and novel-view checks pending'}
    (output/'trial.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved_case',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--max-road-m',type=float,default=80)
    parser.add_argument('--max-collision-m',type=float,default=60)
    parser.add_argument('--inferred-collision-limit-m',type=float,default=0,
                        help='trial-only road continuation beyond DA3 agreement')
    args=parser.parse_args()
    if not 0<args.max_road_m<=100:
        parser.error('--max-road-m must be within (0,100]')
    if not 0<args.max_collision_m<=args.max_road_m:
        parser.error('--max-collision-m must be within (0, max-road-m]')
    if not 0<=args.inferred_collision_limit_m<=args.max_collision_m:
        parser.error('--inferred-collision-limit-m must be within [0, max-collision-m]')
    print(json.dumps(run(args.saved_case,args.output,args.max_road_m,
                         args.max_collision_m,args.inferred_collision_limit_m),indent=2))


if __name__=='__main__':
    main()
