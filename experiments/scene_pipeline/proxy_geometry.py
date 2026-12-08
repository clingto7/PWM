"""Category-color scene package rasterizers with stable instance IDs.

CPU rendering supplies a small deterministic reference. CUDA rendering keeps
geometry on device and returns live RGB, metric depth and instance tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import load_scene_package

FALLBACK_COLORS = {"floor": (75, 135, 80), "wall": (165, 105, 75),
                   "ceiling": (105, 125, 165)}


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = [], []
    with Path(path).open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                if len(fields) != 4:
                    raise ValueError(f"invalid OBJ vertex: {path}")
                vertex = [float(value) for value in fields[1:]]
                if not all(math.isfinite(value) for value in vertex):
                    raise ValueError(f"nonfinite OBJ vertex: {path}")
                vertices.append(vertex)
            elif fields[0] == "f":
                if len(fields) < 4:
                    raise ValueError(f"invalid OBJ face: {path}")
                indices = []
                for field in fields[1:]:
                    first = field.split("/")[0]
                    index = int(first)
                    resolved = index - 1 if index > 0 else len(vertices) + index
                    if index == 0 or resolved < 0 or resolved >= len(vertices):
                        raise ValueError(f"OBJ face index outside vertices: {path}")
                    indices.append(resolved)
                faces.extend((indices[0], indices[i], indices[i + 1])
                             for i in range(1, len(indices) - 1))
    if not vertices or not faces:
        raise ValueError(f"OBJ mesh has no triangles: {path}")
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _quat_vertices(vertices: np.ndarray, xyzw: list[float]) -> np.ndarray:
    x, y, z, w = xyzw
    q = np.array([x, y, z], dtype=np.float64)
    t = 2 * np.cross(np.broadcast_to(q, vertices.shape), vertices)
    return vertices + w * t + np.cross(np.broadcast_to(q, vertices.shape), t)


def _near_clipped(triangle: np.ndarray, near: float) -> list[np.ndarray]:
    """Clip a view-space triangle to z >= near, preserving the visible polygon."""
    polygon = []
    previous = triangle[-1]
    for current in triangle:
        previous_inside, current_inside = previous[2] >= near, current[2] >= near
        if previous_inside != current_inside:
            ratio = (near - previous[2]) / (current[2] - previous[2])
            polygon.append(previous + ratio * (current - previous))
        if current_inside:
            polygon.append(current)
        previous = current
    return [np.asarray((polygon[0], polygon[i], polygon[i + 1]))
            for i in range(1, len(polygon) - 1)] if len(polygon) >= 3 else []


@dataclass(frozen=True)
class Part:
    entity_id: str
    instance_id: int
    category: str
    color: tuple[int, int, int]
    vertices: np.ndarray
    faces: np.ndarray
    entity_local: bool
    position_m: list[float] | None = None
    orientation_xyzw: list[float] | None = None
    dynamic: bool = False

    def world_vertices(self, state: dict) -> np.ndarray:
        if not self.entity_local:
            return self.vertices
        pose = state["objects"][self.entity_id] if self.dynamic else {
            "position_m": self.position_m, "orientation_xyzw": self.orientation_xyzw}
        return _quat_vertices(self.vertices, pose["orientation_xyzw"]) + pose["position_m"]


class ProxyScene:
    def __init__(self, package_root: Path, *, width: int = 640):
        package_root = Path(package_root)
        self.scene = load_scene_package(package_root)
        self.package_root = package_root.resolve()
        if type(width) is not int or width <= 0 or width > 4096:
            raise ValueError("invalid proxy width")
        original_width, original_height = self.scene["camera"]["image_size_wh"]
        self.width = width
        self.height = max(1, round(width * original_height / original_width))
        fx, fy, cx, cy = self.scene["camera"]["intrinsics_fx_fy_cx_cy"]
        self.fx = fx * self.width / original_width
        self.fy = fy * self.height / original_height
        self.cx = cx * self.width / original_width
        self.cy = cy * self.height / original_height
        self.unknown = tuple(self.scene["interaction"]["unknown_color_rgb"])
        parts = []
        entities = []
        for surface in self.scene["surfaces"]:
            entities.append((surface, surface["class"], False, False))
        for candidate in self.scene.get("surface_candidates", []):
            entities.append((candidate, candidate["class_guess"], False, False))
        for obj in self.scene["objects"]:
            if obj.get("visual_mesh") is not None:
                entities.append((obj, "object", True, obj["state"] == "verified_movable"))
        if len(entities) > 65535:
            raise ValueError("proxy instance IDs exceed uint16 capacity")
        category_colors = {surface["class"]: tuple(surface["category_color_rgb"])
                           for surface in self.scene["surfaces"]}
        category_colors.update({candidate["class_guess"]: tuple(candidate["category_color_rgb"])
                                for candidate in self.scene.get("surface_candidates", [])
                                if candidate.get("category_color_rgb") is not None})
        occupied_colors = {self.unknown, *category_colors.values(), *(
            tuple(obj["category_color_rgb"]) for obj in self.scene["objects"])}
        for instance_id, (entity, category, local, dynamic) in enumerate(entities, 1):
            color = entity.get("category_color_rgb")
            if color is None:
                color = category_colors.get(category)
            if color is None:
                preferred = FALLBACK_COLORS[category]
                if preferred in occupied_colors:
                    preferred = next((tuple((number >> shift) & 255 for shift in (16, 8, 0))
                                      for number in range(1, 1 << 24)
                                      if tuple((number >> shift) & 255 for shift in (16, 8, 0))
                                      not in occupied_colors), None)
                color = preferred
                category_colors[category] = color
                occupied_colors.add(color)
            if color is None:
                raise ValueError(f"missing proxy category color: {entity['id']}")
            vertices, faces = read_obj(self.package_root / entity["visual_mesh"])
            parts.append(Part(entity["id"], instance_id, category, tuple(color),
                              vertices, faces, local,
                              entity.get("position_m"), entity.get("orientation_xyzw"),
                              dynamic))
        self.parts = tuple(parts)
        self.palette = np.asarray([self.unknown, *[part.color for part in parts]],
                                  dtype=np.uint8)
        self.entities = [{"instance_id": part.instance_id, "entity_id": part.entity_id,
                          "category": part.category, "color_rgb": list(part.color)}
                         for part in parts]

    def camera(self, state: dict) -> tuple[np.ndarray, np.ndarray]:
        player = np.asarray(state["player_position_m"], dtype=np.float64)
        eye_offset = self.scene["initial_player"].get(
            "eye_offset_m", self.scene["camera"]["position_m"][1] -
            self.scene["initial_player"]["position_m"][1])
        position = player + [0, eye_offset, 0]
        yaw = math.radians(state["player_yaw_deg"])
        right = [math.cos(yaw), 0, -math.sin(yaw)]
        forward = [math.sin(yaw), 0, math.cos(yaw)]
        basis = np.asarray([right, [0, 1, 0], forward], dtype=np.float64)
        return position, basis


class CpuProxyScene:
    def __init__(self, package_root: Path, *, width: int = 640):
        self.geometry = ProxyScene(package_root, width=width)

    def frame(self, state: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scene = self.geometry
        height, width = scene.height, scene.width
        depth = np.full((height, width), np.inf, dtype=np.float64)
        ids = np.zeros((height, width), dtype=np.uint16)
        camera, basis = scene.camera(state)
        for part in scene.parts:
            view = (part.world_vertices(state) - camera) @ basis.T
            for triangle in part.faces:
              for clipped in _near_clipped(view[triangle], .05):
                triangle_z = clipped[:, 2]
                corners = np.column_stack((scene.fx * clipped[:, 0] / triangle_z + scene.cx,
                                           scene.cy - scene.fy * clipped[:, 1] / triangle_z))
                if not np.isfinite(corners).all():
                    continue
                x0 = max(0, math.floor(corners[:, 0].min()))
                x1 = min(width - 1, math.ceil(corners[:, 0].max()))
                y0 = max(0, math.floor(corners[:, 1].min()))
                y1 = min(height - 1, math.ceil(corners[:, 1].max()))
                if x1 < x0 or y1 < y0:
                    continue
                determinant = ((corners[1, 1] - corners[2, 1]) * (corners[0, 0] - corners[2, 0]) +
                               (corners[2, 0] - corners[1, 0]) * (corners[0, 1] - corners[2, 1]))
                if abs(determinant) < 1e-10:
                    continue
                ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
                bary0 = ((corners[1, 1] - corners[2, 1]) * (xs - corners[2, 0]) +
                         (corners[2, 0] - corners[1, 0]) * (ys - corners[2, 1])) / determinant
                bary1 = ((corners[2, 1] - corners[0, 1]) * (xs - corners[2, 0]) +
                         (corners[0, 0] - corners[2, 0]) * (ys - corners[2, 1])) / determinant
                bary2 = 1 - bary0 - bary1
                inside = (bary0 >= -1e-8) & (bary1 >= -1e-8) & (bary2 >= -1e-8)
                inverse_z = (bary0 / triangle_z[0] + bary1 / triangle_z[1] +
                             bary2 / triangle_z[2])
                optical = np.where(inside, 1 / np.maximum(inverse_z, 1e-12), np.inf)
                target = depth[y0:y1 + 1, x0:x1 + 1]
                update = optical < target - 1e-8
                target[update] = optical[update]
                ids[y0:y1 + 1, x0:x1 + 1][update] = part.instance_id
        rgb = scene.palette[ids]
        depth[~np.isfinite(depth)] = 0
        return rgb, depth.astype(np.float32), ids


class CudaProxyScene:
    """nvdiffrast backend returning live CUDA HWC RGB, depth and ID tensors."""

    def __init__(self, package_root: Path, *, width: int = 640):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA proxy rendering requires a CUDA device")
        import nvdiffrast.torch as dr
        self.geometry = ProxyScene(package_root, width=width)
        parts = self.geometry.parts
        self.slices = []
        vertices, faces, ids = [], [], []
        offset = 0
        for part in parts:
            vertices.append(part.vertices.astype(np.float32))
            faces.append(part.faces + offset)
            ids.append(np.full(len(part.faces), part.instance_id, dtype=np.int64))
            self.slices.append((offset, offset + len(part.vertices), part))
            offset += len(part.vertices)
        if not vertices:
            raise ValueError("scene package has no proxy geometry")
        self.vertices = torch.as_tensor(np.concatenate(vertices), device="cuda")
        self.faces = torch.as_tensor(np.concatenate(faces).astype(np.int32), device="cuda")
        self.lookup = torch.as_tensor(np.r_[0, np.concatenate(ids)], device="cuda")
        self.palette = torch.as_tensor(self.geometry.palette, device="cuda")
        self.context = dr.RasterizeCudaContext()
        self.torch, self.dr = torch, dr
        self.near, self.far = .05, 100.0
        self.gpu = torch.cuda.get_device_name()

    def frame(self, state: dict):
        torch, dr, geometry = self.torch, self.dr, self.geometry
        with torch.inference_mode():
            world = self.vertices.clone()
            for first, last, part in self.slices:
                if not part.entity_local:
                    continue
                pose = state["objects"][part.entity_id] if part.dynamic else {
                    "position_m": part.position_m,
                    "orientation_xyzw": part.orientation_xyzw}
                q = torch.as_tensor(pose["orientation_xyzw"], device="cuda", dtype=torch.float32)
                v = self.vertices[first:last]
                qv = q[:3].expand_as(v)
                cross = 2 * torch.cross(qv, v, dim=-1)
                world[first:last] = (v + q[3] * cross + torch.cross(qv, cross, dim=-1) +
                                     torch.as_tensor(pose["position_m"], device="cuda", dtype=torch.float32))
            camera, basis = geometry.camera(state)
            view = ((world - torch.as_tensor(camera, device="cuda", dtype=torch.float32)) @
                    torch.as_tensor(basis.T, device="cuda", dtype=torch.float32))
            x, y, z = view.unbind(-1)
            width, height = geometry.width, geometry.height
            near, far = self.near, self.far
            clip = torch.stack((2 * geometry.fx / width * x + (2 * geometry.cx / width - 1) * z,
                                2 * geometry.fy / height * y + (1 - 2 * geometry.cy / height) * z,
                                (far + near) / (far - near) * z - 2 * far * near / (far - near),
                                z), dim=-1)[None]
            raster, _ = dr.rasterize(self.context, clip, self.faces,
                                     [height, width], grad_db=False)
            raster = raster[0].flip(0)
            triangle = raster[..., 3].to(torch.long)
            ids = self.lookup[triangle]
            z_ndc = raster[..., 2]
            depth = torch.where(triangle > 0,
                2 * far * near / (far + near - z_ndc * (far - near)), 0.0)
            rgb = self.palette[ids]
            return rgb, depth, ids
