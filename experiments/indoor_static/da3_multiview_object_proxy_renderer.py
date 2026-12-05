"""Deterministic RGB proxy frames for checked multiview object replays.

Static surfaces come from the checked DA3 scene with only checked residual
object voxels removed. The checked moving box is ray-tested against those
surfaces, so walls and other nearer static voxels occlude it naturally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from . import da3_proxy_renderer as base, da3_multiview_object_replay as replay_mod
except ImportError:
    import da3_proxy_renderer as base
    import da3_multiview_object_replay as replay_mod

SCHEMA = 'pwm.da3-multiview-object-rgb-proxy.v1'
CHECK_SCHEMA = 'pwm.da3-multiview-object-rgb-proxy-check.v1'
OBJECT_RGB = (210, 135, 62)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ObjectGridRenderer(base.GridRenderer):
    """GridRenderer with per-pixel ray depth for checked axis-aligned boxes."""
    def __init__(self, scene, size=base.DEFAULT_SIZE,
                 hfov_degrees=base.DEFAULT_HFOV_DEGREES):
        super().__init__(scene, size, hfov_degrees)

    def render_object(self, player, obj):
        # Keep the canonical camera-ray construction in the base renderer;
        # retain its hit depth for an exact object/static visibility comparison.
        width, height = self.width, self.height
        yaw, pitch = np.radians([float(player['yaw_deg']), float(player['pitch_deg'])])
        u, foot, v = map(float, player['grid_position_m'])
        eye_h = foot + float(player['eye_height_m'])
        right, forward, up = self.geometry.axis_u, self.geometry.axis_v, self.geometry.normal
        c, s = np.cos(yaw), np.sin(yaw)
        yaw_right = tuple(right[k]*c-forward[k]*s for k in range(3))
        yaw_forward = tuple(forward[k]*c+right[k]*s for k in range(3))
        cp, sp = np.cos(pitch), np.sin(pitch)
        pitched_forward = tuple(yaw_forward[k]*cp+up[k]*sp for k in range(3))
        pitched_up = tuple(up[k]*cp-yaw_forward[k]*sp for k in range(3))
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        for py in range(height):
            ny = (height/2-(py+.5))/self.fx
            for px in range(width):
                nx = ((px+.5)-width/2)/self.fx
                ray = tuple(pitched_forward[k]+nx*yaw_right[k]+ny*pitched_up[k] for k in range(3))
                length = np.linalg.norm(ray)
                ray = tuple(x/length for x in ray)
                local = (sum(ray[k]*self.geometry.axis_u[k] for k in range(3)),
                         sum(ray[k]*self.geometry.axis_v[k] for k in range(3)),
                         sum(ray[k]*self.geometry.normal[k] for k in range(3)))
                color, depth = self._cast_depth(u, v, eye_h, *local)
                object_depth = self._box_depth(u, v, eye_h, *local, obj)
                pixels[py, px] = OBJECT_RGB if object_depth < depth else color
        return Image.fromarray(pixels)

    def _cast_depth(self, u, v, eye_h, du, dv, dh):
        # Preserve the base renderer's exact color and compute its hit distance
        # with the same DDA traversal for depth-correct object occlusion.
        color = super()._cast(u, v, eye_h, du, dv, dh)
        cell=self.cell; i,j=int(np.floor(u/cell)),int(np.floor(v/cell))
        sx=1 if du>1e-12 else (-1 if du< -1e-12 else 0)
        sz=1 if dv>1e-12 else (-1 if dv< -1e-12 else 0)
        inf=float('inf'); ax=abs(cell/du) if sx else inf; az=abs(cell/dv) if sz else inf
        tx=((i+(1 if sx>0 else 0))*cell-u)/du if sx else inf
        tz=((j+(1 if sz>0 else 0))*cell-v)/dv if sz else inf
        t=0.0; depth=inf
        while t<=base.FAR_M:
            end=min(tx,tz,base.FAR_M); candidates=[]
            for h in self.obstacle_index.get((i,j),()):
                low,high=h*cell,(h+1)*cell
                if abs(dh)<=1e-12:
                    hit=t if low<=eye_h<=high else inf
                else:
                    a,b=(low-eye_h)/dh,(high-eye_h)/dh
                    hit=max(t,min(a,b))
                    if hit>min(end,max(a,b))+1e-10: hit=inf
                if t-1e-10<=hit<=end+1e-10 and hit>1e-5: candidates.append(hit)
            if (i,j) in self.floor and dh< -1e-12:
                hit=-eye_h/dh
                if t-1e-10<=hit<=end+1e-10 and hit>1e-5: candidates.append(hit)
            if candidates: depth=min(candidates); break
            if end>=base.FAR_M: break
            oldx,oldz=tx,tz
            if oldx<=end+1e-12 and sx: i+=sx; tx+=ax
            if oldz<=end+1e-12 and sz: j+=sz; tz+=az
            t=end
        return color,depth

    @staticmethod
    def _box_depth(u,v,h,du,dv,dh,obj):
        center=obj['position_grid_m']; sx,sy,sz=obj['dimensions_m']
        origins=(u,v,h); dirs=(du,dv,dh)
        lows=(center[0]-sx/2,center[2]-sz/2,center[1])
        highs=(center[0]+sx/2,center[2]+sz/2,center[1]+sy)
        enter,leave=0.0,float('inf')
        for o,d,a,b in zip(origins,dirs,lows,highs):
            if abs(d)<=1e-12:
                if o<a or o>b: return float('inf')
                continue
            t0,t1=(a-o)/d,(b-o)/d
            enter=max(enter,min(t0,t1)); leave=min(leave,max(t0,t1))
        return enter if 1e-5 < enter <= min(leave, base.FAR_M) else float('inf')


def _verified(scene_path, replay_run):
    scene_path, replay_run=Path(scene_path).resolve(),Path(replay_run).resolve()
    audit=replay_mod.check(replay_run)
    if not audit.get('passed'): raise ValueError('checked multiview object replay failed')
    record=json.loads((replay_run/'replay.json').read_text())
    if Path(record['scene_path']).resolve()!=scene_path or record['scene_sha256']!=sha(scene_path):
        raise ValueError('replay references a different scene')
    scene=json.loads(scene_path.read_text())
    residual={tuple(map(int,row)) for row in json.loads(Path(record['proxy_path']).read_text())['proxy']['residual_object_voxels_xzh']}
    if not residual<= {tuple(row) for row in scene['static_geometry']['voxels_xzh']}:
        raise ValueError('checked residual object voxels are not in scene')
    runtime=json.loads(json.dumps(scene))
    runtime['static_geometry']['voxels_xzh']=[row for row in scene['static_geometry']['voxels_xzh'] if tuple(row) not in residual]
    return scene_path,replay_run,scene,runtime,record


def _frames(record, renderer):
    rows=[]; elapsed=0.0
    for step in record['steps']:
        elapsed+=float(step['action']['dt_s'])
        player,obj=step['player'],step['object']
        rows.append((step['index'],round(elapsed,9),player,obj,renderer.render_object(player,obj)))
    return rows


def run(scene_path,replay_run,output,*,size=base.DEFAULT_SIZE,hfov_degrees=base.DEFAULT_HFOV_DEGREES):
    scene_path,replay_run,scene,runtime,record=_verified(scene_path,replay_run)
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('output directory must be empty')
    renderer=ObjectGridRenderer(runtime,size,hfov_degrees); rows=_frames(record,renderer)
    output.mkdir(parents=True,exist_ok=True); frames=[]
    for index,timestamp,player,obj,image in rows:
        name=f'{index:05d}.png'; image.save(output/name,format='PNG',optimize=False)
        frames.append({'index':index,'time_seconds':timestamp,'player':player,'object':obj,
                       'contacts':record['steps'][index]['contacts'],'file':name,'sha256':sha(output/name)})
    result={'schema':SCHEMA,'status':'complete','scene_path':str(scene_path),'scene_sha256':sha(scene_path),
            'replay_run_dir':str(replay_run),'replay_sha256':sha(replay_run/'replay.json'),
            'proxy_path':record['proxy_path'],'proxy_sha256':record['proxy_sha256'],
            'camera':{'width':renderer.width,'height':renderer.height,'horizontal_fov_degrees':renderer.hfov,
                      'far_m':base.FAR_M,'unknown_rgb':list(base.UNKNOWN_RGB),'object_rgb':list(OBJECT_RGB)},
            'frames':frames,'limitations':['neutral colors do not reconstruct RGB texture or appearance',
            'only observed floor cells and checked runtime static voxels are rendered',
            'the checked object is rendered as an axis-aligned box proxy']}
    (output/'render.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    inventory={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'manifest.json').write_text(json.dumps({'schema':SCHEMA,'outputs_sha256':inventory},sort_keys=True,indent=2)+'\n')
    return result


def check(output):
    output=Path(output).resolve()
    checks={}
    try:
        result=json.loads((output/'render.json').read_text()); manifest=json.loads((output/'manifest.json').read_text())
        files={str(p.relative_to(output)) for p in output.rglob('*') if p.is_file()}
        expected={'render.json','manifest.json'}|{f"{f['index']:05d}.png" for f in result['frames']}
        checks={'schema':result.get('schema')==SCHEMA==manifest.get('schema'),
                'output_inventory':files==expected and not any(p.is_dir() or p.is_symlink() for p in output.rglob('*')),
                'output_hashes':set(manifest.get('outputs_sha256',{}))==expected-{'manifest.json'} and
                    all(sha(output/n)==h for n,h in manifest['outputs_sha256'].items()),
                'deterministic_frames':False,'verified_replay':False}
        scene_path,replay_run,scene,runtime,replay=_verified(result['scene_path'],result['replay_run_dir'])
        checks['verified_replay']=(result['scene_sha256']==sha(scene_path)
            and result['replay_sha256']==sha(replay_run/'replay.json')
            and result['proxy_path']==replay['proxy_path']
            and result['proxy_sha256']==replay['proxy_sha256'])
        camera=result['camera']; renderer=ObjectGridRenderer(runtime,(camera['width'],camera['height']),camera['horizontal_fov_degrees'])
        checks['camera_metadata']=(camera.get('far_m')==base.FAR_M
            and camera.get('unknown_rgb')==list(base.UNKNOWN_RGB)
            and camera.get('object_rgb')==list(OBJECT_RGB))
        rows=_frames(replay,renderer); ok=len(rows)==len(result['frames'])
        for row,expected_row in zip(result['frames'],rows):
            idx,t,p,o,img=expected_row; name=f'{idx:05d}.png'
            with Image.open(output/name) as saved: ok &= np.array_equal(np.asarray(saved.convert('RGB')),np.asarray(img))
            ok &= row=={'index':idx,'time_seconds':t,'player':p,'object':o,
                        'contacts':replay['steps'][idx]['contacts'],'file':name,'sha256':sha(output/name)}
        checks['deterministic_frames']=bool(ok)
        return {'schema':CHECK_SCHEMA,'passed':all(checks.values()),'checks':checks}
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError):
        if not checks: checks={'artifact_valid':False}
        return {'schema':CHECK_SCHEMA,'passed':False,'checks':checks}


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    run_cmd=sub.add_parser('run'); run_cmd.add_argument('scene',type=Path); run_cmd.add_argument('replay',type=Path); run_cmd.add_argument('output',type=Path)
    run_cmd.add_argument('--width',type=int,default=base.DEFAULT_SIZE[0]); run_cmd.add_argument('--height',type=int,default=base.DEFAULT_SIZE[1]); run_cmd.add_argument('--hfov-degrees',type=float,default=base.DEFAULT_HFOV_DEGREES)
    check_cmd=sub.add_parser('check'); check_cmd.add_argument('output',type=Path); args=parser.parse_args()
    out=run(args.scene,args.replay,args.output,size=(args.width,args.height),hfov_degrees=args.hfov_degrees) if args.command=='run' else check(args.output)
    print(json.dumps(out,sort_keys=True))
    if args.command=='check' and not out['passed']: raise SystemExit(1)


if __name__=='__main__': main()
