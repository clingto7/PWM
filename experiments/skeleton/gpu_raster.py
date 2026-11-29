"""CUDA triangle renderer for saved trajectories and current physics states.

Saved PNGs match raster_replay: uint16 instance IDs and optical depth in
millimetres. The in-memory frame contains CUDA ID and metric-depth tensors.
Geometry is uploaded once and the controlled mesh alone moves each frame.
"""

import math
import time
from pathlib import Path


def geometry_arrays(root, geometry):
    import numpy as np
    import trimesh

    vertex_parts = [np.asarray(geometry.vertices, dtype=np.float32)]
    triangle_parts = [np.asarray(geometry.indices, dtype=np.int32).reshape(-1, 3)]
    entity_parts = [np.full(len(triangle_parts[0]), 1, dtype=np.int32)]
    offset = len(vertex_parts[0])
    for component, (vertices, indices) in zip(geometry.components, geometry.obstacle_meshes):
        if not indices:
            continue
        part = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        vertex_parts.append(part)
        triangle_parts.append(faces + offset)
        entity_parts.append(np.full(len(faces), component['instance_id'], dtype=np.int32))
        offset += len(part)
    visual = trimesh.load(Path(root)/'fitted_car.obj', force='mesh', process=False)
    car_vertices = np.asarray(visual.vertices, dtype=np.float32)
    car_faces = np.asarray(visual.faces, dtype=np.int32)
    if not len(car_vertices) or not len(car_faces):
        raise ValueError('empty controlled-body visual mesh')
    triangle_parts.append(car_faces + offset)
    entity_parts.append(np.full(len(car_faces), 2, dtype=np.int32))
    return (np.concatenate(vertex_parts), car_vertices,
            np.concatenate(triangle_parts), np.concatenate(entity_parts))


class CudaRasterScene:
    """Keep scene geometry on CUDA and render one engine-neutral state at a time."""

    def __init__(self, root, radius_m, yaw_deg=0):
        import numpy as np
        import torch
        import nvdiffrast.torch as dr
        from scipy.spatial.transform import Rotation
        from artifacts import SceneArtifacts, camera_size

        if not torch.cuda.is_available():
            raise RuntimeError('gpu_raster requires CUDA')
        root = Path(root).resolve()
        geometry = SceneArtifacts(root).load()
        static, car, triangles, entities = geometry_arrays(root, geometry)
        self.width, self.height = camera_size(geometry.scene)
        self.near, self.far = .1, max(100.0, float(radius_m)*4)
        camera = geometry.scene['camera']
        forward = np.asarray(camera['forward'], dtype=np.float32)
        up = np.asarray(camera['up'], dtype=np.float32)
        if yaw_deg:
            forward = Rotation.from_rotvec(up.astype(float)*math.radians(yaw_deg)).apply(forward).astype(np.float32)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.basis = torch.as_tensor(np.stack((right, up, forward)), device='cuda')
        self.camera_position = torch.as_tensor(camera.get('position_m', [0, 0, 0]),
                                               dtype=torch.float32, device='cuda')
        intrinsic = camera['intrinsics']
        self.fx, self.fy, self.cx, self.cy = (
            float(intrinsic[0][0]), float(intrinsic[1][1]),
            float(intrinsic[0][2]), float(intrinsic[1][2]))
        self.static = torch.as_tensor(static, device='cuda')
        self.car = torch.as_tensor(car, device='cuda')
        self.faces = torch.as_tensor(triangles, device='cuda')
        self.lookup = torch.as_tensor(np.r_[0, entities], device='cuda')
        self.context = dr.RasterizeCudaContext()
        self.triangles = len(triangles)
        self.gpu = torch.cuda.get_device_name()

    def clip_positions(self, world):
        import torch
        view = (world - self.camera_position) @ self.basis.T
        x, y, z = view.unbind(-1)
        w, h, near, far = self.width, self.height, self.near, self.far
        return torch.stack((2*self.fx/w*x + (2*self.cx/w-1)*z,
                            2*self.fy/h*y + (1-2*self.cy/h)*z,
                            (far+near)/(far-near)*z - 2*far*near/(far-near), z), dim=-1)

    def set_camera_pose(self, pose):
        """Update the CUDA view without rebuilding or uploading scene geometry."""
        import numpy as np
        import torch
        forward = np.asarray(pose['forward'], dtype=np.float32)
        up = np.asarray(pose['up'], dtype=np.float32)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.basis.copy_(torch.from_numpy(np.stack((right, up, forward))))
        self.camera_position.copy_(torch.from_numpy(
            np.asarray(pose['position_m'], dtype=np.float32)))

    def frame(self, row):
        """Return metric depth and instance IDs as CUDA tensors."""
        import torch
        import nvdiffrast.torch as dr
        with torch.inference_mode():
            q = torch.as_tensor(row[3:7], dtype=torch.float32, device='cuda')
            qv = q[:3].expand_as(self.car)
            t = 2*torch.cross(qv, self.car, dim=-1)
            car_world = self.car + q[3]*t + torch.cross(qv, t, dim=-1)
            car_world += torch.as_tensor(row[:3], dtype=torch.float32, device='cuda')
            clip = self.clip_positions(torch.cat((self.static, car_world)))[None]
            raster, _ = dr.rasterize(self.context, clip, self.faces,
                                     [self.height, self.width], grad_db=False)
            raster = raster[0].flip(0)
            triangle = raster[..., 3].to(torch.long)
            ids = self.lookup[triangle]
            z_ndc = raster[..., 2]
            depth = torch.where(triangle > 0,
                2*self.far*self.near/(self.far+self.near-z_ndc*(self.far-self.near)), 0.0)
            return depth, ids


def render_saved(root, output, params, yaw_deg=0):
    import json
    import numpy as np
    import torch
    from PIL import Image

    root, output = Path(root).resolve(), Path(output).resolve()
    if (output/'instance_id').exists() or (output/'depth').exists():
        raise ValueError(f'gpu raster output channels already exist: {output}')
    rows = json.loads((root/'trajectory.json').read_text())
    frames = int(float(params['seconds']) * int(params['video_fps']))
    renderer = CudaRasterScene(root, params['radius_m'], yaw_deg)
    output.mkdir(parents=True, exist_ok=True)
    ids_dir, depth_dir = output/'instance_id', output/'depth'
    ids_dir.mkdir(); depth_dir.mkdir()
    frame_times, readback_times, png_times = [], [], []
    with torch.inference_mode():
        for frame in range(frames):
            row = rows[frame*8]
            torch.cuda.synchronize(); started = time.perf_counter()
            depth, ids = renderer.frame(row)
            torch.cuda.synchronize(); frame_times.append(time.perf_counter()-started)
            started = time.perf_counter()
            ids_cpu = ids.cpu().numpy().astype(np.uint16)
            depth_cpu = (depth.cpu().numpy()*1000).clip(0, 65535).astype(np.uint16)
            readback_times.append(time.perf_counter()-started)
            started = time.perf_counter()
            name = f'{frame:04d}.png'
            Image.fromarray(ids_cpu).save(ids_dir/name)
            Image.fromarray(depth_cpu).save(depth_dir/name)
            png_times.append(time.perf_counter()-started)
    return {'frame_times_s': frame_times, 'readback_times_s': readback_times,
            'png_write_times_s': png_times, 'triangles': renderer.triangles,
            'gpu': renderer.gpu,
            'depth_method': 'nvdiffrast optical z depth; zero on uncovered pixels',
            'entity_id_method': 'triangle-to-entity lookup; zero on uncovered pixels'}
