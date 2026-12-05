"""Conservative RGB-only movable-object proposal and deterministic push replay.

This module extends the saved #32 indoor scene without changing its static
geometry. A candidate is accepted only when a compact, high-contrast region is
visible in the lower image and can be separated from the scene's floor/wall
colors. Metric size and depth use the #32 eye-height/FOV prior and are marked
approximate. No game-engine state or per-scene object annotations are read.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'first_person'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skeleton'))
import controller as first_person

SCHEMA = 'pwm.indoor-object-physics.v1'
CHECK_SCHEMA = 'pwm.indoor-object-check.v1'
COLLISION_SCHEMA = 'pwm.indoor-object-collision-layer.v1'
MASS_DENSITY = 180.0  # uniform nominal kg/m^3 for all inferred box proxies
FRICTION = 0.55       # uniform Coulomb coefficient
PLAYER_RADIUS = 0.18


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def validate_anchor(scene, rgb_path, scene_path=None):
    """Require the selected pixels to be the exact RGB scene anchor."""
    anchor_name=Path(scene.get('evidence',{}).get('anchor_view','')).name
    if not anchor_name or rgb_path.name != anchor_name:
        raise ValueError(f'object RGB must be the scene anchor {anchor_name or "(missing)"}; no verified transform supplied')
    anchor_path=rgb_path.parent/anchor_name
    if not anchor_path.is_file() or sha(rgb_path)!=sha(anchor_path):
        raise ValueError('object RGB hash does not match the scene anchor image')
    expected_hash=scene.get('evidence',{}).get('anchor_sha256')
    if not expected_hash and scene_path is not None:
        scene_path=Path(scene_path).resolve()
        chain_candidates=[scene_path.parent/'chain.json',scene_path.parent.parent/'chain.json']
        for chain_path in chain_candidates:
            if chain_path.is_file():
                chain=json.loads(chain_path.read_text())
                expected_hash=chain.get('inputs',{}).get('files_sha256',{}).get(anchor_name)
                if expected_hash: break
    if not expected_hash:
        raise ValueError('scene has no verifiable anchor RGB hash lineage; object inference abstained')
    if sha(rgb_path)!=expected_hash:
        raise ValueError('selected object RGB hash differs from the scene anchor hash')
    manifest_path=rgb_path.parent/'manifest.json'
    if manifest_path.is_file():
        manifest=json.loads(manifest_path.read_text())
        frame=next((x for x in manifest.get('frames',[]) if x.get('file')==anchor_name),None)
        if manifest.get('schema')!='pwm.rgb-observation.v1' or frame is None or frame.get('sha256')!=sha(anchor_path):
            raise ValueError('anchor frame does not match the RGB observation manifest')


def load_mask_proposals(mask_path, shape):
    """Load uniform SAM proposals or a fixture NPZ, normalized to source pixels."""
    with np.load(mask_path) as data:
        masks = np.asarray(data['masks'], dtype=bool)
        scores = np.asarray(data['scores'], dtype=float) if 'scores' in data else np.ones(len(masks))
        points = np.asarray(data['points_xy'], dtype=float) if 'points_xy' in data else np.zeros((len(masks), 2))
    if masks.ndim != 3 or len(masks) != len(scores) or len(masks) != len(points):
        raise ValueError('mask proposal arrays have inconsistent dimensions')
    if masks.shape[1:] != shape:
        masks = np.stack([np.asarray(Image.fromarray(m.astype('uint8')*255).resize((shape[1],shape[0]),Image.Resampling.NEAREST))>127 for m in masks])
    return masks, scores, points


def sam2_proposals(rgb_path, weights, output):
    """Generate class agnostic proposals from a uniform point grid (A800 CLI)."""
    if not weights or not (Path(weights)/'model.safetensors').is_file():
        raise ValueError('SAM 2.1 Large local weights required; no model download is permitted')
    import torch
    from transformers import Sam2Model
    image=Image.open(rgb_path).convert('RGB'); w,h=image.size
    from observation import letterbox, align_sam_mask
    canvas,transform=letterbox(image); pixels=np.asarray(canvas,dtype=np.float32)/255
    pixels=(pixels-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    points=np.array([(x*w,y*h) for y in np.linspace(.04,.96,9) for x in np.linspace(.04,.96,16)],dtype=np.float32)
    _,_,rw,rh,left,top=transform; prompt=points*np.array([rw/w,rh/h],dtype=np.float32)+[left,top]
    model=Sam2Model.from_pretrained(str(weights),local_files_only=True).cuda().eval()
    with torch.inference_mode():
        result=model(pixel_values=torch.from_numpy(pixels.transpose(2,0,1).copy()).float()[None].cuda(),input_points=torch.from_numpy(prompt).cuda()[None,:,None],multimask_output=True)
    scores_all=result.iou_scores[0].float().cpu().numpy(); best=scores_all.argmax(axis=1)
    logits=result.pred_masks[0,torch.arange(len(points)),torch.from_numpy(best).cuda()]
    masks=logits.gt(0).cpu().numpy()
    masks=np.stack([align_sam_mask(mask,(w,h),transform) for mask in masks])
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,masks=masks,points_xy=points,scores=scores_all[np.arange(len(points)),best])
    return out


def infer_object(scene, rgb_path, scene_path=None, mask_path=None):
    """Find one conservative chromatic foreground component in an RGB frame."""
    rgb_path=Path(rgb_path).resolve()
    validate_anchor(scene,rgb_path,scene_path)
    with Image.open(rgb_path) as im:
        rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
    h, w, _ = rgb.shape
    floor = np.asarray(scene['visual_geometry']['floor_rgb'], dtype=float)
    wall = np.asarray(scene['visual_geometry']['wall_rgb'], dtype=float)
    # A pixel is a candidate only if it differs clearly from both broad static
    # appearance classes. Require a coherent component, not isolated texture.
    colors = rgb.astype(float)
    contrast = np.minimum(np.linalg.norm(colors-floor, axis=2), np.linalg.norm(colors-wall, axis=2))
    mask = (contrast > 70) & (np.indices((h, w))[0] > int(h * .42))
    proposals = None
    if mask_path is not None:
        proposals, proposal_scores, prompt_points = load_mask_proposals(mask_path,(h,w))
    seen = np.zeros((h, w), bool)
    components = []
    for y, x in zip(*np.where(mask)):
        if seen[y, x]:
            continue
        stack, seen[y, x] = [(y, x)], True
        points = []
        while stack:
            cy, cx = stack.pop(); points.append((cy, cx))
            for ny, nx in ((cy-1,cx),(cy+1,cx),(cy,cx-1),(cy,cx+1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx] = True; stack.append((ny,nx))
        if len(points) >= max(24, int(w*h*.002)):
            ys, xs = np.asarray(points).T
            box = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
            bw, bh = box[2]-box[0], box[3]-box[1]
            x0,y0,x1,y1=box
            fill = len(points) / max(1, bw*bh)
            # Reject wall-sized and threadlike regions; ambiguity is a hard fail.
            margin_x=max(2,int(w*.01)); margin_y=max(2,int(h*.01))
            aspect=bw/max(bh,1)
            touches_or_near_edge=(x0<margin_x or y0<margin_y or x1>w-margin_x or y1>h-margin_y)
            if (not touches_or_near_edge and .28 <= fill <= 1 and bw >= 5 and bh >= 5
                    and .18 <= aspect <= 5.0 and bw < .55*w and bh < .48*h):
                components.append((len(points), box, fill))
    if not components:
        if proposals is None: raise ValueError('no complete, compact, separable RGB component; edge-truncated and ambiguous candidates were rejected')
    if proposals is not None:
        components=[]
        for i, proposal in enumerate(proposals):
            ys,xs=np.where(proposal)
            if len(xs)<max(24,int(w*h*.002)): continue
            x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1); bw,bh=x1-x0,y1-y0
            fill=len(xs)/max(1,bw*bh); aspect=bw/max(1,bh)
            if (x0>=max(2,int(w*.01)) and y0>=max(2,int(h*.01)) and x1<=w-max(2,int(w*.01)) and y1<=h-max(2,int(h*.01)) and .28<=fill<=1 and bw>=5 and bh>=5 and .18<=aspect<=5 and bw<.55*w and bh<.48*h and y1>=h*.58):
                # Contrast is measured against a thin outer ring, not an object
                # color/category template. Compactness, frame grounding,
                # appearance separation and model quality are all recorded.
                pmask=proposal.astype(bool)
                dilated=np.asarray(Image.fromarray(pmask.astype('uint8')*255).filter(__import__('PIL.ImageFilter',fromlist=['MaxFilter']).MaxFilter(7)))>0
                ring=dilated & ~pmask
                inside_mean=colors[pmask].mean(axis=0)
                ring_mean=colors[ring].mean(axis=0) if ring.any() else colors[~pmask].mean(axis=0)
                contrast_score=float(np.clip(np.linalg.norm(inside_mean-ring_mean)/80.0,0,1))
                compactness=float(np.clip(4*math.pi*len(xs)/max(1, (2*(bw+bh))**2/4),0,1))
                center=float(max(0,1-abs((x0+x1)/(2*w)-.5)*2))
                quality=float(np.clip(proposal_scores[i],0,1))
                rank=.32*compactness+.25*contrast_score+.18*center+.15*quality+.10*fill
                components.append((rank,len(xs),(x0,y0,x1,y1),fill,int(i),contrast_score))
        if not components: raise ValueError('SAM proposals contain no complete compact grounded candidate')
    components.sort(reverse=True)
    if proposals is None:
        normalized=[(float(v[0]),v[0],v[1],v[2],None,None) for v in components]
        components=normalized
    if len(components) > 1 and components[1][0] >= components[0][0]*.94:
        raise ValueError('multiple similarly supported RGB components; inference abstained')
    rank,area, (x0,y0,x1,y1), fill, proposal_index, proposal_contrast = components[0]
    if y1 < h*.58:
        raise ValueError('candidate is not grounded in the lower image; inference abstained')

    # Pinhole scale from the #32 eye-height prior. Object bottom is assumed to
    # touch the floor; box aspect/shape is deliberately only a proxy.
    fov = math.radians(float(scene['camera']['fov_degrees']))
    fx = w/(2*math.tan(fov/2))
    fy = fx
    eye = float(scene['scale_prior']['player_eye_height_m'])
    height_px = y1-y0
    horizon = h/2.0 + (float(scene['camera'].get('pitch_deg', 0.0))*math.pi/180.0)*fy
    bottom_offset = max(2.0, y1-horizon)
    depth = eye*fy/bottom_offset
    width_m = (x1-x0)*depth/fx
    height_m = min(1.5, max(.18, height_px*depth/fy))
    width_m = min(1.8, max(.18, width_m))
    depth_m = min(1.8, max(.18, width_m*.85))
    center_x = ((x0+x1)/2-w/2)*depth/fx
    z = depth
    floor_y = float(scene['static_collision']['floor_y_m'])
    volume = width_m*height_m*depth_m
    return {'id':'rgb-object-000', 'shape':'box_proxy',
            'pose':{'position_m':[round(center_x,5), round(floor_y+height_m/2,5), round(z,5)],
                    'yaw_deg':0.0},
            'dimensions_m':[round(width_m,5),round(height_m,5),round(depth_m,5)],
            'collision_proxy':{'shape':'axis_aligned_box','dimensions_m':[round(width_m,5),round(height_m,5),round(depth_m,5)]},
            'mass_kg':round(volume*MASS_DENSITY,5),'friction':FRICTION,
            'physics_rules':{'density_kg_m3':MASS_DENSITY,'friction_uniform':FRICTION,
                             'source':'uniform_proxy_rules_not_object_material'},
            'visual':{'mesh':'object.obj','source':'RGB_component_box_proxy'},
            'inference':{'source_rgb_sha256':sha(rgb_path),'bbox_xyxy_px':[x0,y0,x1,y1],
                         'component_pixels':area,'bbox_fill_fraction':round(fill,5),
                         'confidence':'conservative_candidate','metric_scale':'approximate_eye_height_and_FOV_prior',
                         'mask_backend':'sam2_uniform_points' if proposals is not None else 'rgb_component',
                         'mask_proposal_index':proposal_index,
                         'mask_proposal_score':float(proposal_scores[proposal_index]) if proposals is not None else None,
                         'mask_prompt_xy':prompt_points[proposal_index].tolist() if proposals is not None else None,
                         'mask_contrast_score':round(proposal_contrast,6) if proposal_contrast is not None else None,
                         'selection_score':round(float(rank),6),
                         'selected_mask_pixels_sha256':hashlib.sha256(np.packbits(proposals[proposal_index]).tobytes()).hexdigest() if proposals is not None else None,
                         'mask_sha256':sha(Path(mask_path)) if mask_path is not None else None,
                         'limitations':['single RGB view cannot prove movability','box proxy omits hidden shape','static lookalikes may abstain or remain ambiguous']}}


def write_obj(path, obj):
    x,y,z = obj['dimensions_m']; x/=2; y/=2; z/=2
    verts=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    faces=[(1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(4,8,5,1)]
    path.write_text('# RGB-derived visible box proxy; local object coordinates\n'+''.join(f'v {a:.6f} {b:.6f} {c:.6f}\n' for a,b,c in verts)+''.join('f '+' '.join(map(str,f))+'\n' for f in faces))


def box2d(obj):
    x,_,z=obj['pose']['position_m']; sx,_,sz=obj['dimensions_m']
    return (x-sx/2,z-sz/2,x+sx/2,z+sz/2)


class ObjectGeometry:
    """#33 geometry adapter with one independently colliding object proxy."""
    def __init__(self, scene, obj, collision_layer=None):
        self.base=first_person.SceneGeometry.from_scene(scene)
        self.obj=obj
        self.floor_y=self.base.floor_y
        self.radius=self.base.radius
        self.floor=self.base.floor
        self.walls=(collision_layer or {}).get('wall_segments_m',self.base.walls)
        self.base.walls=self.walls
        self.trusted=self.base.trusted
        self.wall_segment_source_indices=(collision_layer or {}).get(
            'wall_segment_source_indices',list(range(len(self.walls))))
        if len(self.wall_segment_source_indices)!=len(self.walls):
            raise ValueError('derived wall source-index map does not match collision segments')
    def contact(self,x,y,z):
        result=self.base.contact(x,y,z)
        # #33 contact IDs are externally meaningful scene-segment IDs. The
        # collision adapter may split/remove segments, but reports map back to
        # the immutable #32 source indices.
        result['wall_segment_indices']=[self.wall_segment_source_indices[i]
                                        for i in result['wall_segment_indices']]
        return result
    def can_occupy(self,x,z):
        x0,z0,x1,z1=box2d(self.obj)
        r=self.radius
        return self.base.can_occupy(x,z) and not (x+r>=x0 and x-r<=x1 and z+r>=z0 and z-r<=z1)


def replay(scene, obj, actions_doc, collision_layer=None):
    actions=actions_doc.get('actions') if isinstance(actions_doc,dict) else None
    if not isinstance(actions,list) or not actions: raise ValueError('nonempty #33 actions list required')
    geometry=ObjectGeometry(scene,obj,collision_layer)
    start=actions_doc.get('initial_position_m')
    if start is None:
        start=next(([0.0,geometry.floor_y,z] for z in np.arange(.35,1.001,.05)
                    if geometry.can_occupy(0,z)),None)
    if (start is None or len(start)!=3 or not all(math.isfinite(float(v)) for v in start)
            or abs(float(start[1])-geometry.floor_y)>first_person.CONTACT_EPS
            or not geometry.can_occupy(float(start[0]),float(start[2]))):
        raise ValueError('no supported initial player position in inferred static and object geometry')
    state={'position_m':list(map(float,start)),'velocity_y_m_s':0.0,'yaw_deg':float(scene['camera'].get('yaw_deg',0)),
           'pitch_deg':float(scene['camera'].get('pitch_deg',0)),'grounded':True,'upright':True,
           'eye_height_m':float(scene['scale_prior']['player_eye_height_m'])}
    # Explicit initialization is valid only on the saved trusted floor extent.
    floor=scene['trusted_extent']['polygon_xz_m']
    if not _inside(floor,state['position_m'][0],state['position_m'][2]):
        raise ValueError('stable player start is outside trusted floor; provide a suitable RGB scene')
    bounds=box2d(obj); original_static=json.dumps(scene['static_collision'],sort_keys=True)
    frames=[]
    for i,a in enumerate(actions):
        dt=float(a.get('dt_s',0))
        if not math.isfinite(dt) or dt<=0 or dt>.25: raise ValueError('dt_s must be in (0, .25]')
        old=list(state['position_m']); yaw=math.radians(state['yaw_deg']+float(a.get('look_delta_deg',[0,0])[0]))
        mv=a.get('move',{}); dx=(float(mv.get('right',0))*math.cos(yaw)+float(mv.get('forward',0))*math.sin(yaw))*3*dt
        dz=(float(mv.get('forward',0))*math.cos(yaw)-float(mv.get('right',0))*math.sin(yaw))*3*dt
        px,pz=old[0],old[2]; ox,oz=(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2
        half_x=obj['dimensions_m'][0]/2; half_z=obj['dimensions_m'][2]/2
        radius=PLAYER_RADIUS
        current_gap=math.hypot(max(abs(px-ox)-half_x,0),max(abs(pz-oz)-half_z,0))
        target_gap=math.hypot(max(abs(px+dx-ox)-half_x,0),max(abs(pz+dz-oz)-half_z,0))
        contact=current_gap<=radius+1e-8
        contact = contact or target_gap <= radius
        if (contact or target_gap<=radius) and (abs(dx)+abs(dz)>0):
            # Push only away from player center; clamp step to prevent tunnelling.
            norm=max(math.hypot(dx,dz),1e-9); push=min(.5*dt*3, math.hypot(dx,dz))
            nx=ox+dx/norm*push; nz=oz+dz/norm*push
            # Object cannot move beyond the saved trusted floor. Collision with
            # static walls remains conservative: candidate move accepted only
            # when the entire AABB stays inside the trusted polygon.
            walls=geometry.walls
            wall_block=any(_segment_distance(nx,nz,seg[0],seg[1]) < math.hypot(obj['dimensions_m'][0],obj['dimensions_m'][2])/2 for seg in walls)
            if (not wall_block and all(_inside(floor,nx+sx,nz+sz) for sx in (-obj['dimensions_m'][0]/2,obj['dimensions_m'][0]/2) for sz in (-obj['dimensions_m'][2]/2,obj['dimensions_m'][2]/2))):
                obj['pose']['position_m'][0]=round(nx,7); obj['pose']['position_m'][2]=round(nz,7)
                bounds=box2d(obj)
                push_event={'type':'object_push','object_id':obj['id'],'from_m':[ox,oz],'to_m':[nx,nz]}
            else:
                push_event={'type':'object_push_blocked','object_id':obj['id'],'attempted_to_m':[nx,nz]}
        else:
            push_event=None
        # Delegate player motion, grounding, gravity, jumping, look and static
        # wall/trusted-boundary contacts to the exact #33 semantic controller.
        state=first_person.step(geometry,state,a,dt,{'radius_m':geometry.radius,
            'gravity_m_s2':scene.get('player_prior',{}).get('gravity_m_s2',first_person.PLAYER['gravity_m_s2']),
            'eye_height_m':scene['scale_prior']['player_eye_height_m']})
        tx,tz=state['position_m'][0],state['position_m'][2]
        # Stable no-contact state: no overlap, no phantom impulse, zero vertical drift.
        if math.hypot(max(abs(tx-(bounds[0]+bounds[2])/2)-half_x,0),max(abs(tz-(bounds[1]+bounds[3])/2)-half_z,0))<radius:
            contact=True; tx,tz=px,pz
        state['position_m'][0]=round(tx,7); state['position_m'][2]=round(tz,7)
        step_contacts=list(state.get('contacts',[]))
        if push_event is not None: step_contacts.append(push_event)
        object_contact={'type':'player_object_contact' if contact else 'no_contact','object_id':obj['id'] if contact else None}
        step_contacts.append(object_contact)
        if json.dumps(scene['static_collision'],sort_keys=True)!=original_static: raise AssertionError('static geometry mutated')
        frames.append({'index':i,'action':a,'player':dict(state),'object':json.loads(json.dumps(obj)),
                       'contacts':step_contacts,'contact':object_contact})
    return frames


def _inside(poly,x,z):
    inside=False
    for (x1,z1),(x2,z2) in zip(poly,poly[1:]+poly[:1]):
        if (z1>z)!=(z2>z) and x<(x2-x1)*(z-z1)/(z2-z1)+x1: inside=not inside
    return inside


def _segment_distance(x,z,a,b):
    dx,dz=b[0]-a[0],b[1]-a[1]
    t=max(0.0,min(1.0,((x-a[0])*dx+(z-a[1])*dz)/max(dx*dx+dz*dz,1e-12)))
    return math.hypot(x-a[0]-t*dx,z-a[1]-t*dz)


def derive_collision_layer(scene,obj):
    """Produce a provenance-bound collision view without mutating #32 geometry."""
    bounds=box2d(obj); original=scene['static_collision']['wall_segments_m']
    def subtract(seg):
        # Liang-Barsky clip in x/z: remove only the portion inside the
        # mask-derived footprint, preserving both unsupported outer portions.
        (x0,z0),(x1,z1)=seg; dx,dz=x1-x0,z1-z0; lo,hi=0.0,1.0
        for p,q in ((-dx,x0-bounds[0]),(dx,bounds[2]-x0),(-dz,z0-bounds[1]),(dz,bounds[3]-z0)):
            if abs(p)<1e-12:
                if q<0: return [seg],[]
                continue
            t=q/p
            if p<0: lo=max(lo,t)
            else: hi=min(hi,t)
            if lo>hi: return [seg],[]
        if hi-lo<1e-9: return [seg],[]
        cut=((x0+lo*dx,z0+lo*dz),(x0+hi*dx,z0+hi*dz))
        remain=[]
        if lo>1e-9: remain.append(((x0,z0),cut[0]))
        if hi<1-1e-9: remain.append((cut[1],(x1,z1)))
        return remain,[cut]
    kept=[]; kept_sources=[]; removed=[]
    for source_index,seg in enumerate(original):
        remain,cuts=subtract(seg); kept.extend(remain); kept_sources.extend([source_index]*len(remain)); removed.extend(cuts)
    return {'schema':COLLISION_SCHEMA,
            'source_static_collision_sha256':hashlib.sha256(json.dumps(scene['static_collision'],sort_keys=True).encode()).hexdigest(),
            'object_mask_sha256':obj['inference'].get('mask_sha256'),
            'selected_mask_pixels_sha256':obj['inference'].get('selected_mask_pixels_sha256'),
            'object_bbox_xyxy_px':obj['inference']['bbox_xyxy_px'],
            'object_footprint_xz_m':[round(v,7) for v in bounds],
            'wall_segments_m':kept,'wall_segment_source_indices':kept_sources,
            'removed_wall_segments_m':removed,
            'rule':'subtract only the segment portion inside the grounded mask-derived footprint; preserve unsupported portions',
            'provenance':'derived from immutable #32 static collision and selected object mask'}


def render(scene,obj,state,size=(160,120)):
    # Reuse the #33 scene proxy for the static background and exact camera pose.
    image=first_person._render(scene,state,size)
    d=ImageDraw.Draw(image); width,height=size
    fx=width/(2*math.tan(math.radians(scene['camera']['fov_degrees'])/2))
    px,py,pz=state['position_m']; yaw,pitch=math.radians(state['yaw_deg']),math.radians(state['pitch_deg'])
    camera_y=py+state['eye_height_m']
    ox,oy,oz=obj['pose']['position_m']; sx,sy,sz=obj['dimensions_m']
    object_yaw=math.radians(obj['pose'].get('yaw_deg',0.0))
    local=[(-sx/2,-sy/2,-sz/2),(sx/2,-sy/2,-sz/2),(sx/2,sy/2,-sz/2),(-sx/2,sy/2,-sz/2),
           (-sx/2,-sy/2,sz/2),(sx/2,-sy/2,sz/2),(sx/2,sy/2,sz/2),(-sx/2,sy/2,sz/2)]
    points=[]; depths=[]
    for lx,ly,lz in local:
        wx=ox+lx*math.cos(object_yaw)+lz*math.sin(object_yaw)
        wz=oz-lx*math.sin(object_yaw)+lz*math.cos(object_yaw)
        dx,dz=wx-px,wz-pz
        forward=dx*math.sin(yaw)+dz*math.cos(yaw)
        side=dx*math.cos(yaw)-dz*math.sin(yaw)
        depth=forward*math.cos(pitch)+(oy+ly-camera_y)*math.sin(pitch)
        vertical=(oy+ly-camera_y)*math.cos(pitch)-forward*math.sin(pitch)
        depths.append(depth)
        points.append(None if depth<=.04 else (width/2+fx*side/depth,height/2-fx*vertical/depth))
    # A nearer measured static wall occludes the object. This conservative
    # center-ray test avoids drawing a fully hidden proxy through architecture.
    blocked=False
    ray_dx,ray_dz=ox-px,oz-pz
    for a,b in scene['static_collision']['wall_segments_m']:
        sxw,szw=b[0]-a[0],b[1]-a[1]
        denom=ray_dx*szw-ray_dz*sxw
        if abs(denom)<1e-10: continue
        qx,qz=a[0]-px,a[1]-pz
        t=(qx*szw-qz*sxw)/denom; u=(qx*ray_dz-qz*ray_dx)/denom
        if 0<t<1 and 0<=u<=1: blocked=True; break
    if not blocked:
        faces=[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
        color=tuple(int(c) for c in obj.get('rgb_color',[210,65,45]))
        faces=sorted(faces,key=lambda face:sum(depths[i] for i in face)/len(face),reverse=True)
        for fi,face in enumerate(faces):
            if any(points[i] is None for i in face): continue
            shade=max(.55,1.0-fi*.055)
            face_rgb=tuple(int(c*shade) for c in color)
            d.polygon([points[i] for i in face],fill=face_rgb)
    return image


def run(scene_path,rgb_path,actions_path,out,mask_path=None):
    scene_path,rgb_path,actions_path,out=map(lambda p:Path(p).resolve(),(scene_path,rgb_path,actions_path,out))
    scene=json.loads(scene_path.read_text()); actions_doc=json.loads(actions_path.read_text()); obj=infer_object(scene,rgb_path,scene_path,mask_path)
    with Image.open(rgb_path) as im:
        crop=im.convert('RGB').crop(tuple(obj['inference']['bbox_xyxy_px'])); obj['rgb_color']=list(crop.resize((1,1)).getpixel((0,0)))
    collision_layer=derive_collision_layer(scene,obj)
    frames=replay(scene,json.loads(json.dumps(obj)),actions_doc,collision_layer); artifact={'schema':SCHEMA,'scene_path':str(scene_path),'scene_sha256':sha(scene_path),'rgb_path':str(rgb_path),'rgb_sha256':sha(rgb_path),'actions_path':str(actions_path),'actions_sha256':sha(actions_path),'mask_path':str(Path(mask_path).resolve()) if mask_path else None,'mask_sha256':sha(Path(mask_path)) if mask_path else None,'static_collision_sha256':hashlib.sha256(json.dumps(scene['static_collision'],sort_keys=True).encode()).hexdigest(),'object':obj,'collision_layer':collision_layer,'actions':actions_doc,'steps':frames,'object_replay':'deterministic_box_proxy_with_push_contact_using_first_person_controller'}
    if out.exists() and any(out.iterdir()): raise ValueError('output directory must be empty')
    out.mkdir(parents=True,exist_ok=True); (out/'proxy').mkdir(); (out/'scene').mkdir()
    write_obj(out/'scene'/'object.obj',artifact['object'])
    for f in frames: render(scene,f['object'],f['player']).save(out/'proxy'/f"{f['index']:05d}.png")
    save(out/'collision_layer.json',collision_layer); save(out/'replay.json',artifact); hashes={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save(out/'manifest.json',{'schema':SCHEMA,'outputs_sha256':hashes}); return artifact


def check(out):
    out=Path(out).resolve(); m=json.loads((out/'manifest.json').read_text()); a=json.loads((out/'replay.json').read_text())
    checks={'schema':a.get('schema')==SCHEMA==m.get('schema'),'outputs':False,'inputs':False,'object_recomputed':False,'deterministic_replay':False,'static_immutable':False,'collision_layer_recomputed':False,'rgb_proxy':False}
    expected={'replay.json','collision_layer.json','scene/object.obj'}|{f"proxy/{i:05d}.png" for i in range(len(a.get('steps',[])))}; hashes=m.get('outputs_sha256',{})
    actual={str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
    checks['outputs']=actual==expected==set(hashes) and all(sha(out/n)==v for n,v in hashes.items())
    paths=[Path(a.get(k,'')) for k in ('scene_path','rgb_path','actions_path')]
    checks['inputs']=all(p.is_file() for p in paths) and [sha(p) for p in paths]==[a.get(k) for k in ('scene_sha256','rgb_sha256','actions_sha256')]
    inference=a.get('object',{}).get('inference',{})
    mask_name=a.get('mask_path'); mask_hash=a.get('mask_sha256')
    if inference.get('mask_backend')=='sam2_uniform_points':
        mask_path=Path(mask_name) if isinstance(mask_name,str) and mask_name else None
        checks['inputs']=(checks['inputs'] and mask_path is not None and mask_path.is_file()
                          and isinstance(mask_hash,str) and sha(mask_path)==mask_hash
                          and inference.get('mask_sha256')==mask_hash)
    else:
        checks['inputs']=(checks['inputs'] and mask_name is None and mask_hash is None
                          and inference.get('mask_backend')=='rgb_component')
    if checks['inputs']:
        try:
            scene=json.loads(paths[0].read_text()); mask_path=Path(mask_name) if mask_name else None
            rgb_obj=infer_object(scene,paths[1],paths[0],mask_path); actions_doc=json.loads(paths[2].read_text())
            with Image.open(paths[1]) as im: rgb_obj['rgb_color']=list(im.convert('RGB').crop(tuple(rgb_obj['inference']['bbox_xyxy_px'])).resize((1,1)).getpixel((0,0)))
            checks['object_recomputed']=a.get('object')==rgb_obj
            layer=derive_collision_layer(scene,rgb_obj); checks['collision_layer_recomputed']=a.get('collision_layer')==layer and json.loads((out/'collision_layer.json').read_text())==layer
            expected_frames=replay(scene,json.loads(json.dumps(rgb_obj)),actions_doc=actions_doc,collision_layer=layer)
            checks['deterministic_replay']=a.get('steps')==expected_frames and a.get('actions')==actions_doc
            checks['static_immutable']=a.get('static_collision_sha256')==hashlib.sha256(json.dumps(scene['static_collision'],sort_keys=True).encode()).hexdigest()
            checks['rgb_proxy']=True
            for i,f in enumerate(a.get('steps',[])):
                p=out/'proxy'/f'{i:05d}.png'
                with Image.open(p) as im:
                    expected_image=render(scene,f['object'],f['player'])
                    checks['rgb_proxy'] &= np.array_equal(np.asarray(im),np.asarray(expected_image))
        except Exception as exc:
            checks['recomputation_error']=f'{type(exc).__name__}: {exc}'
    return {'schema':CHECK_SCHEMA,'checks':checks,'passed':all(checks.values()),
            'limitation':'RGB box dimensions and movability remain hypotheses; real paired RGB evidence was inspected but the current component inference abstains, and static #32 geometry may still contain the object footprint.'}


def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='command',required=True)
    r=s.add_parser('run'); r.add_argument('scene',type=Path); r.add_argument('rgb',type=Path); r.add_argument('actions',type=Path); r.add_argument('output',type=Path); r.add_argument('--mask-proposals',type=Path); r.add_argument('--sam2-weights',type=Path); r.add_argument('--generate-sam2-proposals',type=Path)
    c=s.add_parser('check'); c.add_argument('output',type=Path); a=p.parse_args()
    if a.command=='run':
        mask_path=a.mask_proposals
        if a.generate_sam2_proposals:
            if not a.sam2_weights: p.error('--sam2-weights is required with --generate-sam2-proposals')
            mask_path=sam2_proposals(a.rgb,a.sam2_weights,a.generate_sam2_proposals)
        if a.sam2_weights and not a.generate_sam2_proposals: p.error('--sam2-weights is only used with --generate-sam2-proposals')
        print(json.dumps({'status':'complete','steps':len(run(a.scene,a.rgb,a.actions,a.output,mask_path)['steps'])}))
    else:
        result=check(a.output); print(json.dumps(result,sort_keys=True)); raise SystemExit(0 if result['passed'] else 1)

if __name__=='__main__': main()
