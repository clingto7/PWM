"""Render and physically probe one saved layered-scene experiment.

Run with the already installed PWM environment. Reads a saved attempt12 case
and local layered OBJ assets; writes only PNG previews and JSON diagnostics.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as p
import trimesh


def load_ground_collision(heightmap_path, scene):
    with np.load(heightmap_path) as data:
        z = data['ground_z_exact_m']
        valid = data['traversable'].astype(bool)
    cell = float(scene['ground']['cell_m'])
    rows, cols = z.shape
    origin = -(cols-1)*cell/2
    vertices = [[origin+i*cell, j*cell, float(z[j,i])]
                for j in range(rows) for i in range(cols)]
    faces = []
    for j in range(rows-1):
        for i in range(cols-1):
            if valid[j:j+2,i:i+2].all():
                q = j*cols+i
                faces.extend((q,q+1,q+cols,q+1,q+cols+1,q+cols))
    shape = p.createCollisionShape(p.GEOM_MESH,vertices=vertices,indices=faces,
                                   flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
    return p.createMultiBody(0,shape,-1)


def load_visual_mesh(path, texture=None):
    visual = p.createVisualShape(p.GEOM_MESH,fileName=str(path),
                                 rgbaColor=[1,1,1,1])
    body = p.createMultiBody(0,-1,visual)
    if texture is not None:
        texture_id = p.loadTexture(str(texture))
        p.changeVisualShape(body,-1,textureUniqueId=texture_id)
    return body


def camera_matrices(scene, yaw_deg, advance_m):
    forward = np.asarray(scene['camera']['forward'],dtype=float)
    up = np.asarray(scene['camera']['up'],dtype=float)
    angle = math.radians(yaw_deg)
    rotation = np.array([[math.cos(angle),-math.sin(angle),0],
                         [math.sin(angle), math.cos(angle),0],
                         [0,0,1]])
    direction = rotation@forward
    eye = np.array([0.,advance_m,0.])
    view = p.computeViewMatrix(eye.tolist(),(eye+direction).tolist(),
                               (rotation@up).tolist())
    width,height = scene['camera']['image_size_wh']
    k = np.asarray(scene['camera']['intrinsics'])
    near,far = .1,200.
    projection = p.computeProjectionMatrix(
        -k[0,2]/k[0,0]*near,(width-k[0,2])/k[0,0]*near,
        -(height-k[1,2])/k[1,1]*near,k[1,2]/k[1,1]*near,
        near,far)
    return view,projection


def render(scene, output, label, yaw_deg=0, advance_m=0):
    width,height = scene['camera']['image_size_wh']
    view,projection = camera_matrices(scene,yaw_deg,advance_m)
    _,_,rgba,depth,segmentation = p.getCameraImage(
        width,height,viewMatrix=view,projectionMatrix=projection,
        renderer=p.ER_TINY_RENDERER,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX)
    rgb = np.asarray(rgba,dtype=np.uint8).reshape(height,width,4)[:,:,:3]
    Image.fromarray(rgb).save(output/f'{label}.png')
    return {'rgb_file':f'{label}.png','non_background_fraction':round(float(
        (np.asarray(segmentation).reshape(height,width)>=0).mean()),3)}


def create_world(saved, layers, scene):
    layer_record = json.loads((layers/'trial.json').read_text())
    old_ground = load_ground_collision(saved/'heightmap.npz',scene)
    road_collision = p.createCollisionShape(
        p.GEOM_MESH,fileName=str(layers/'road_collision_candidate.obj'),
        flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
    road = p.createMultiBody(0,road_collision,-1)
    p.changeDynamics(old_ground,-1,lateralFriction=.6)
    p.changeDynamics(road,-1,lateralFriction=.6)
    image_texture = layers/'texture.png'
    load_visual_mesh(layers/'road_visual.obj',image_texture)
    load_visual_mesh(layers/'environment_visual.obj',image_texture)
    load_visual_mesh(layers/'backdrop_visual.obj',layers/'backdrop_texture.png')
    if layer_record['static_proxy_boxes']:
        load_visual_mesh(layers/'object_proxy_boxes.obj')
    proxy_bodies = []
    for proxy in layer_record['static_proxy_boxes']:
        if not proxy['collision_candidate']:
            continue
        size = proxy['size_xyz_m']
        shape = p.createCollisionShape(p.GEOM_BOX,halfExtents=[v/2 for v in size])
        body = p.createMultiBody(0,shape,-1,proxy['center_xyz_m'])
        proxy_bodies.append((body,proxy['sam_index']))
    hull = trimesh.load(saved/'car_collision_hull.obj',force='mesh',process=False)
    car_collision = p.createCollisionShape(p.GEOM_MESH,vertices=hull.vertices.tolist())
    car_visual = p.createVisualShape(p.GEOM_MESH,fileName=str(saved/'fitted_car.obj'),
                                     rgbaColor=[1,.15,.15,1])
    car = scene['car']
    subject = p.createMultiBody(car['mass_kg'],car_collision,car_visual,
                                car['initial_position_m'],
                                car['initial_orientation_xyzw'])
    p.changeDynamics(subject,-1,lateralFriction=1.0)
    return old_ground,road,subject,proxy_bodies


def physical_probe(scene, old_ground, road, subject, proxy_bodies, seconds):
    start = np.asarray(p.getBasePositionAndOrientation(subject)[0])
    initial = p.getClosestPoints(subject,old_ground,2)+p.getClosestPoints(subject,road,2)
    initial_gap = min((float(point[8]) for point in initial),default=float('inf'))
    p.setGravity(0,0,-9.81)
    p.setTimeStep(1/240)
    contact_counts = {'old_ground':0,'road_candidate':0,'proxy':0}
    max_penetration = 0.0
    lowest_z = float(start[2])
    samples = []
    for step in range(240*seconds):
        if step >= 240 and step % 8 == 0:
            vertical_speed = p.getBaseVelocity(subject)[0][2]
            p.resetBaseVelocity(subject,linearVelocity=[0,4,vertical_speed])
        p.stepSimulation()
        contacts = p.getContactPoints(bodyA=subject)
        contact_counts['old_ground'] += int(any(q[2]==old_ground for q in contacts))
        contact_counts['road_candidate'] += int(any(q[2]==road for q in contacts))
        contact_counts['proxy'] += int(any(q[2] in {body for body,_ in proxy_bodies}
                                           for q in contacts))
        max_penetration = max(max_penetration,max((max(0,-float(q[8]))
                                                  for q in contacts),default=0))
        position = p.getBasePositionAndOrientation(subject)[0]
        lowest_z = min(lowest_z,float(position[2]))
        if step % 240 == 0:
            samples.append([round(float(x),3) for x in position])
    final = np.asarray(p.getBasePositionAndOrientation(subject)[0])
    return {'initial_support_gap_m':round(initial_gap,4),
            'max_contact_penetration_m':round(max_penetration,4),
            'passive_first_second_drift_m':round(float(np.linalg.norm(
                np.asarray(samples[1])-start)),3),
            'lowest_z_m':round(lowest_z,3),
            'forward_m':round(float(final[1]-start[1]),3),
            'contact_steps':contact_counts,'positions_each_second':samples}


def run(saved, layers, output, probe_seconds=8):
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory is not empty')
    output.mkdir(parents=True,exist_ok=True)
    scene = json.loads((saved/'scene.json').read_text())
    p.connect(p.DIRECT)
    try:
        old_ground,road,subject,proxy_bodies = create_world(saved,layers,scene)
        previews = {label:render(scene,output,label,yaw,advance)
                    for label,yaw,advance in (('source',0,0),('yaw_left',-5,0),
                                              ('yaw_right',5,0),('forward_2m',0,2))}
        proxy_rays = {}
        for body,index in proxy_bodies:
            proxy = next(item for item in json.loads((layers/'trial.json').read_text())['static_proxy_boxes']
                         if item['sam_index']==index)
            x,y,z = proxy['center_xyz_m']
            hit = p.rayTest([x,y-3,z],[x,y+3,z])[0]
            proxy_rays[str(index)] = bool(hit[0]==body)
        physics = physical_probe(scene,old_ground,road,subject,proxy_bodies,
                                 probe_seconds)
        result = {'scene':str(saved),'layers':str(layers),'previews':previews,
                  'physics':physics,'proxy_collision_ids':[index for _,index in proxy_bodies],
                  'proxy_ray_hits':proxy_rays}
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        p.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved',type=Path)
    parser.add_argument('layers',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--probe-seconds',type=int,default=8)
    args = parser.parse_args()
    if not 2<=args.probe_seconds<=20:
        parser.error('--probe-seconds must be within [2,20]')
    print(json.dumps(run(args.saved,args.layers,args.output,args.probe_seconds),indent=2))


if __name__=='__main__':
    main()
