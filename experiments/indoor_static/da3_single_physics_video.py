"""Walk forward, push reconstructed Hunyuan objects, and render an RGB proxy.

PyBullet uses checked DA3 static geometry and inferred support as fixed
surfaces. Each movable body uses the checked Hunyuan low-poly visual and its
convex-hull collision candidate. The proxy colors are diagnostic, not source
RGB reconstruction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import da3_single_completion, da3_single_lowpoly

SCHEMA = "pwm.da3-single-physics-proxy.v1"
DT = 1 / 120
FPS = 12
SECONDS = 6.5
WALK_SPEED = 0.8
PLAYER_RADIUS = 0.25
PUSH_REACH_M = 1.4
PUSH_HALF_WIDTH_M = 0.32
PUSH_HALF_HEIGHT_M = 0.35
PUSH_CENTER_HEIGHT_FROM_BODY_M = 0.15
PLAYER_MASS = 80.0
OBJECT_MASS = 15.0
FRAME_SIZE = (320, 240)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def floor_y(plane, x, z):
    a,b,c,d = map(float, plane)
    return -(a*x+c*z+d)/b


def floor_spans(cells):
    rows = defaultdict(list)
    for x,z in cells:
        rows[int(z)].append(int(x))
    for z in sorted(rows):
        xs = sorted(set(rows[z]))
        start = last = xs[0]
        for x in xs[1:]:
            if x != last+1:
                yield start,last,z
                start = x
            last = x
        yield start,last,z


def _mesh_shape(client, path: Path, *, color, concave=False):
    import pybullet as p
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(vertices) < 3 or len(faces) < 1:
        raise ValueError(f"mesh has no triangles: {path}")
    kwargs = {"vertices":vertices.tolist(), "indices":faces.ravel().tolist(),
              "physicsClientId":client}
    if concave:
        kwargs["flags"] = p.GEOM_FORCE_CONCAVE_TRIMESH
    collision = p.createCollisionShape(p.GEOM_MESH, **kwargs)
    visual = p.createVisualShape(p.GEOM_MESH, vertices=vertices.tolist(),
        indices=faces.ravel().tolist(), rgbaColor=color, physicsClientId=client)
    if collision < 0 or visual < 0:
        raise ValueError(f"PyBullet could not load mesh: {path}")
    return collision,visual


def _body_mesh(client, visual_path: Path, hull_path: Path, center, color):
    import pybullet as p
    import trimesh

    visual = trimesh.load(visual_path, force="mesh", process=False)
    hull = trimesh.load(hull_path, force="mesh", process=False)
    center = np.asarray(center, dtype=np.float64)
    visual_vertices = np.asarray(visual.vertices) - center
    hull_vertices = np.asarray(hull.vertices) - center
    collision_shape = p.createCollisionShape(p.GEOM_MESH,
        vertices=hull_vertices.tolist(), physicsClientId=client)
    visual_shape = p.createVisualShape(p.GEOM_MESH,
        vertices=visual_vertices.tolist(), indices=np.asarray(visual.faces).ravel().tolist(),
        rgbaColor=color, physicsClientId=client)
    body = p.createMultiBody(baseMass=OBJECT_MASS, baseCollisionShapeIndex=collision_shape,
        baseVisualShapeIndex=visual_shape, basePosition=center.tolist(), physicsClientId=client)
    p.changeDynamics(body,-1,lateralFriction=.75,rollingFriction=.03,
        restitution=0,linearDamping=.25,angularDamping=.35,physicsClientId=client)
    return body


def _render(client, camera, size=FRAME_SIZE, pitch_deg=0.0):
    import pybullet as p

    width,height = size
    x,y,z = camera
    view = p.computeViewMatrix([x,y,z],[x,y-math.tan(math.radians(pitch_deg)),z+1],[0,1,0])
    vfov = math.degrees(2*math.atan(math.tan(math.pi/4)*height/width))
    projection = p.computeProjectionMatrixFOV(vfov,width/height,.05,30)
    _,_,rgba,_,_ = p.getCameraImage(width,height,viewMatrix=view,
        projectionMatrix=projection,renderer=p.ER_TINY_RENDERER,physicsClientId=client)
    pixels = np.asarray(rgba,dtype=np.uint8).reshape(height,width,4)[:,:,:3].copy()
    pixels[np.all(pixels == 255,axis=2)] = (48,52,58)
    return Image.fromarray(pixels)


def _hull2d(points):
    points = sorted(set((float(x),float(z)) for x,z in points))
    if len(points) < 3:
        return points
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower,upper = [],[]
    for point in points:
        while len(lower)>1 and cross(lower[-2],lower[-1],point)<=0:
            lower.pop()
        lower.append(point)
    for point in reversed(points):
        while len(upper)>1 and cross(upper[-2],upper[-1],point)<=0:
            upper.pop()
        upper.append(point)
    return lower[:-1]+upper[:-1]


def _render_plan(scene, row, hull_vertices, initial_centers, size=FRAME_SIZE):
    import pybullet as p

    width,height = size
    image = Image.new("RGB",size,(35,40,47))
    draw = ImageDraw.Draw(image)
    xlo,xhi,zlo,zhi = -3.4,3.4,0,6.8
    def pixel(x,z):
        return ((x-xlo)/(xhi-xlo)*width,(zhi-z)/(zhi-zlo)*height)
    cell = float(scene["floor"]["cell_size_m"])
    for key,color in (("observed_cells_xz",(83,111,132)),
                      ("inferred_cells_xz",(88,121,89))):
        for x,z in scene["floor"][key]:
            a,b = pixel(x*cell,z*cell)
            c,d = pixel((x+1)*cell,(z+1)*cell)
            draw.rectangle((a,d,c,b),fill=color)
    for x,z,h in scene["static_geometry"]["voxels_xzh"]:
        if h < 3 or h > 18:
            continue
        a,b = pixel((x+.5)*cell,(z+.5)*cell)
        if 0<=a<width and 0<=b<height:
            draw.point((a,b),fill=(160,164,168))
    for object_id,state in row["objects"].items():
        start = np.asarray(initial_centers[object_id])
        center = np.asarray(state["position_m"])
        rotation = np.asarray(p.getMatrixFromQuaternion(state["orientation_xyzw"])).reshape(3,3)
        vertices = (np.asarray(hull_vertices[object_id])-start)@rotation.T+center
        hull = _hull2d(vertices[:,(0,2)])
        polygon = [pixel(x,z) for x,z in hull]
        if len(polygon)>=3:
            draw.polygon(polygon,fill=(178,55,43),outline=(245,153,119),width=2)
    px,_,pz = row["player_position_m"]
    x,y = pixel(px,pz)
    radius = PLAYER_RADIUS/(xhi-xlo)*width
    draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=(61,166,224),outline=(216,240,255),width=2)
    contact = any(count>0 for count in row["player_object_contact_points"].values())
    draw.rectangle((4,4,169,22),fill=(25,29,34))
    draw.text((8,7),f"t={row['time_s']:.2f}s  contact={'YES' if contact else 'no'}",
              fill=(255,190,126) if contact else (230,234,236))
    return image


def run(reconstruction: Path, lowpoly: Path, output: Path,
        *, seconds=SECONDS, fps=FPS, speed=WALK_SPEED, size=FRAME_SIZE):
    import pybullet as p

    reconstruction,lowpoly,output = (Path(v).resolve() for v in (reconstruction,lowpoly,output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("physics output directory must be empty")
    da3_single_completion.check(reconstruction)
    da3_single_lowpoly.check_all(lowpoly)
    scene = json.loads((reconstruction/"scene.json").read_text())
    models = json.loads((lowpoly/"lowpoly_scene.json").read_text())["objects"]
    object_entries = json.loads((reconstruction/"objects.json").read_text())["objects"]
    if {m["object_id"] for m in models} != {e["object_id"] for e in object_entries}:
        raise ValueError("low-poly models do not cover the reconstructed objects")
    if not (0 < seconds <= 15 and 1 <= fps <= 30 and 0 < speed <= 1.5):
        raise ValueError("invalid bounded walking experiment")
    if abs(round(1/DT/fps)-1/DT/fps)>1e-9:
        raise ValueError("frame rate must divide the simulation rate")
    plane = scene["floor"]["plane"]
    if abs(plane[0]) > .05 or abs(plane[2]) > .05 or plane[1] < .95:
        raise ValueError("this physics trial requires a nearly horizontal floor")
    output.mkdir(parents=True,exist_ok=True)
    frames_dir = output/"frames"
    frames_dir.mkdir()
    plan_dir = output/"plan_frames"
    plan_dir.mkdir()
    client = p.connect(p.DIRECT)
    try:
        p.setGravity(0,-9.81,0,physicsClientId=client)
        p.setTimeStep(DT,physicsClientId=client)
        p.setPhysicsEngineParameter(numSolverIterations=80,physicsClientId=client)
        # Observed wall voxels and observed floor are one immutable static mesh.
        static_collision,static_visual = _mesh_shape(client,reconstruction/"visual.obj",
            color=[.55,.59,.63,1],concave=True)
        p.createMultiBody(0,static_collision,static_visual,physicsClientId=client)
        # Inferred support is a separately labeled planar prior. Short row
        # spans make solid, stable floor patches for rigid-body contact.
        cell = float(scene["floor"]["cell_size_m"])
        inferred_bodies = 0
        for left,right,z in floor_spans(scene["floor"]["inferred_cells_xz"]):
            x = (left+right+1)*cell/2
            zz = (z+.5)*cell
            half = [(right-left+1)*cell/2, .025, cell/2]
            collision = p.createCollisionShape(p.GEOM_BOX,halfExtents=half,physicsClientId=client)
            visual = p.createVisualShape(p.GEOM_BOX,halfExtents=half,
                rgbaColor=[.48,.53,.49,1],physicsClientId=client)
            p.createMultiBody(0,collision,visual,basePosition=[x,floor_y(plane,x,zz)-.025,zz],
                physicsClientId=client)
            inferred_bodies += 1
        body_by_id = {}
        starts = {}
        hull_vertices = {}
        for i,entry in enumerate(models):
            import trimesh
            object_id = entry["object_id"]
            record = json.loads((reconstruction/"objects"/f"{object_id}.json").read_text())
            cx,_,cz = record["proxy"]["center_world_m"]
            sy = record["proxy"]["dimensions_m"][1]
            center = [cx,floor_y(plane,cx,cz)+sy/2,cz]
            body = _body_mesh(client,lowpoly/entry["visual"],lowpoly/entry["collision_hull"],
                              center,[.72,.13,.09,1] if i==0 else [.23,.43,.75,1])
            body_by_id[object_id] = body
            starts[object_id] = center
            hull_vertices[object_id] = np.asarray(trimesh.load(
                lowpoly/entry["collision_hull"],force="mesh",process=False).vertices)
        # A torso-sized sphere supports the subject on the floor. A narrow
        # forward collision envelope represents its reaching/pushing volume,
        # so contact occurs while the object remains in the source camera FOV.
        player_shape = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_SPHERE,p.GEOM_BOX],
            radii=[PLAYER_RADIUS,0],
            halfExtents=[[0,0,0],[PUSH_HALF_WIDTH_M,PUSH_HALF_HEIGHT_M,PUSH_REACH_M/2]],
            collisionFramePositions=[[0,0,0],[0,PUSH_CENTER_HEIGHT_FROM_BODY_M,PUSH_REACH_M/2]],
            physicsClientId=client)
        invisible_player = p.createVisualShape(p.GEOM_SPHERE,radius=.001,
            rgbaColor=[0,0,0,0],physicsClientId=client)
        player = p.createMultiBody(baseMass=PLAYER_MASS,baseCollisionShapeIndex=player_shape,
            baseVisualShapeIndex=invisible_player,basePosition=[0,floor_y(plane,0,0)+PLAYER_RADIUS,0],
            physicsClientId=client)
        p.changeDynamics(player,-1,lateralFriction=.8,rollingFriction=.02,
            restitution=0,linearDamping=.1,angularDamping=.5,physicsClientId=client)
        total_steps = int(round(seconds/DT))
        every = round(1/DT/fps)
        rows = []
        contact_count = 0
        first_contact = None
        frame_index = 0
        for step in range(total_steps+1):
            if step:
                velocity,_ = p.getBaseVelocity(player,physicsClientId=client)
                # The player's forward envelope follows its controlled camera
                # heading; free rigid-body spin would rotate the reach away.
                prior,_ = p.getBasePositionAndOrientation(player,physicsClientId=client)
                p.resetBasePositionAndOrientation(player,prior,[0,0,0,1],
                    physicsClientId=client)
                p.resetBaseVelocity(player,linearVelocity=[0,velocity[1],speed],
                                    angularVelocity=[0,0,0],
                                    physicsClientId=client)
                p.stepSimulation(physicsClientId=client)
            player_pos,_ = p.getBasePositionAndOrientation(player,physicsClientId=client)
            contacts = {}
            states = {}
            for object_id,body in body_by_id.items():
                points = p.getContactPoints(bodyA=player,bodyB=body,physicsClientId=client)
                contacts[object_id] = len(points)
                if points:
                    contact_count += 1
                    if first_contact is None:
                        first_contact = round(step*DT,4)
                pos,orientation = p.getBasePositionAndOrientation(body,physicsClientId=client)
                states[object_id] = {"position_m":[round(x,6) for x in pos],
                    "orientation_xyzw":[round(x,6) for x in orientation]}
            if step % every == 0:
                camera = [player_pos[0],player_pos[1]+1.6-PLAYER_RADIUS,player_pos[2]]
                time_s = step*DT
                pitch_deg = min(20.0,max(0.0,(time_s-1.0)/.8*20.0))
                name = f"{frame_index:04d}.png"
                _render(client,camera,size,pitch_deg=pitch_deg).save(frames_dir/name)
                rows.append({"frame":frame_index,"time_s":round(step*DT,4),
                    "player_position_m":[round(x,6) for x in player_pos],
                    "camera_position_m":[round(x,6) for x in camera],
                    "camera_pitch_down_deg":round(pitch_deg,4),
                    "objects":states,"player_object_contact_points":contacts,
                    "file":f"frames/{name}"})
                _render_plan(scene,rows[-1],hull_vertices,starts,size).save(plan_dir/name)
                frame_index += 1
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required to encode proxy video")
        subprocess.run(["ffmpeg","-loglevel","error","-y","-framerate",str(fps),
            "-i",str(frames_dir/"%04d.png"),"-c:v","libx264","-crf","18",
            "-pix_fmt","yuv420p",str(output/"proxy.mp4")],check=True)
        subprocess.run(["ffmpeg","-loglevel","error","-y","-framerate",str(fps),
            "-i",str(plan_dir/"%04d.png"),"-c:v","libx264","-crf","18",
            "-pix_fmt","yuv420p",str(output/"contact-plan.mp4")],check=True)
        last = rows[-1]
        displacement = {key:round(math.dist(last["objects"][key]["position_m"],start),6)
                        for key,start in starts.items()}
        result = {"schema":SCHEMA,"status":"complete",
            "inputs":{"reconstruction_run_sha256":sha(reconstruction/"run.json"),
                      "lowpoly_scene_sha256":sha(lowpoly/"lowpoly_scene.json")},
            "parameters":{"seconds":seconds,"fps":fps,"speed_m_s":speed,"dt_s":DT,
                          "player_radius_m":PLAYER_RADIUS,"player_mass_kg":PLAYER_MASS,
                          "player_forward_reach_m":PUSH_REACH_M,
                          "player_forward_half_width_m":PUSH_HALF_WIDTH_M,
                          "player_forward_height_m":2*PUSH_HALF_HEIGHT_M,
                          "camera_pitch_down_deg_final":20.0,
                          "object_mass_kg":OBJECT_MASS,"camera_size":list(size)},
            "environment":{"inferred_floor_static_bodies":inferred_bodies,
                           "static_mesh":"reconstruction/visual.obj",
                           "inferred_floor":"reconstruction/scene.json floor.inferred_cells_xz"},
            "measurements":{"contact_step_count":contact_count,"first_contact_s":first_contact,
                            "object_displacement_m":displacement,
                            "player_forward_m":round(last["player_position_m"][2],6)},
            "frames":rows,"video":"proxy.mp4","contact_video":"contact-plan.mp4",
            "limitations":["single-view inferred floor may hide obstacles or holes",
                "Hunyuan shape, world fit, and convex hull are not physical ground truth",
                "neutral proxy colors do not reproduce the source RGB texture"]}
        (output/"run.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        manifest = {p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob("*"))
                    if p.is_file() and p.name != "manifest.json"}
        (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
        return result
    finally:
        p.disconnect(physicsClientId=client)


def check(output: Path):
    output = Path(output)
    result = json.loads((output/"run.json").read_text())
    manifest = json.loads((output/"manifest.json").read_text())
    files = {p.relative_to(output).as_posix():sha(p) for p in output.rglob("*")
             if p.is_file() and p.name != "manifest.json"}
    if result.get("schema") != SCHEMA or result.get("status") != "complete" or files != manifest:
        raise ValueError("physics proxy artifact inventory or hashes differ")
    rows = result["frames"]
    if not rows or len(rows) != len([p for p in files if p.startswith("frames/")]):
        raise ValueError("physics proxy frames incomplete")
    if len(rows) != len([p for p in files if p.startswith("plan_frames/")]):
        raise ValueError("contact plan frames incomplete")
    if result["measurements"]["first_contact_s"] is None:
        raise ValueError("player never contacted an object")
    if max(result["measurements"]["object_displacement_m"].values(),default=0) < .05:
        raise ValueError("object did not move at least 5 cm")
    return {"passed":True,"frames":len(rows),"measurements":result["measurements"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    r = sub.add_parser("run")
    for name in ("reconstruction","lowpoly","output"):
        r.add_argument(name,type=Path)
    r.add_argument("--seconds",type=float,default=SECONDS)
    r.add_argument("--fps",type=int,default=FPS)
    r.add_argument("--speed",type=float,default=WALK_SPEED)
    c = sub.add_parser("check")
    c.add_argument("output",type=Path)
    args = parser.parse_args()
    result = (run(args.reconstruction,args.lowpoly,args.output,
                  seconds=args.seconds,fps=args.fps,speed=args.speed)
              if args.command=="run" else check(args.output))
    print(json.dumps(result,sort_keys=True))


if __name__ == "__main__":
    main()
