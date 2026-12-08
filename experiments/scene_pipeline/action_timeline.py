"""Portable first-person action semantics and trusted interaction queries.

The timeline is independent of PyBullet and video FPS. A controller or a saved
script emits the same versioned tick records; physics backends consume one
intent at a time and may reject movement beyond the trusted package extent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .contracts import load_scene_package

SCHEMA = "pwm.semantic-actions.v1"
DT_S = 1 / 120
MAX_TICKS = 30 * 120


def _control(forward: object, turn: object) -> tuple[float, float]:
    if (isinstance(forward, bool) or not isinstance(forward, (int, float)) or
            not math.isfinite(forward) or not -1 <= forward <= 1 or
            isinstance(turn, bool) or not isinstance(turn, (int, float)) or
            not math.isfinite(turn) or not -180 <= turn <= 180):
        raise ValueError("invalid forward or turn control")
    return float(forward), float(turn)


def validate_actions(document: dict) -> list[dict]:
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("unsupported semantic action script")
    actions = document.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError("semantic action script requires actions")
    total = 0
    normalized = []
    for index, row in enumerate(actions):
        if not isinstance(row, dict) or set(row) != {"ticks", "forward", "turn_deg_s"}:
            raise ValueError(f"action {index} needs ticks, forward and turn_deg_s")
        ticks, forward, turn = row["ticks"], row["forward"], row["turn_deg_s"]
        if type(ticks) is not int or ticks <= 0:
            raise ValueError(f"action {index} has invalid movement or duration")
        try:
            forward, turn = _control(forward, turn)
        except ValueError as exc:
            raise ValueError(f"action {index} has invalid movement or duration") from exc
        total += ticks
        if total > MAX_TICKS:
            raise ValueError("semantic action script exceeds thirty seconds")
        normalized.append({"ticks": ticks, "forward": float(forward),
                           "turn_deg_s": float(turn)})
    return normalized


class ActionClock:
    """Turn one live control sample or one script tick into the same intent."""

    def __init__(self, *, initial_yaw_deg: float = 0, walk_speed_m_s: float = 1.0):
        if (not math.isfinite(initial_yaw_deg) or
                not math.isfinite(walk_speed_m_s) or not 0 < walk_speed_m_s <= 1.5):
            raise ValueError("invalid initial heading or walking speed")
        self.yaw_deg = initial_yaw_deg % 360
        self.walk_speed_m_s = walk_speed_m_s
        self.step = 0

    def advance(self, forward: float, turn_deg_s: float, *, action_index: int | None = None) -> dict:
        forward, turn_deg_s = _control(forward, turn_deg_s)
        self.yaw_deg = (self.yaw_deg + turn_deg_s * DT_S) % 360
        speed = forward * self.walk_speed_m_s
        angle = math.radians(self.yaw_deg)
        result = {"step": self.step, "time_s": self.step * DT_S,
                  "action_index": self.step if action_index is None else action_index,
                  "yaw_deg": self.yaw_deg,
                  "velocity_xz_m_s": [speed * math.sin(angle),
                                       speed * math.cos(angle)],
                  "stopped": speed == 0 and turn_deg_s == 0}
        self.step += 1
        return result


def intents(actions: list[dict], *, initial_yaw_deg: float = 0,
            walk_speed_m_s: float = 1.0):
    """Yield one deterministic movement intent per physics tick."""
    clock = ActionClock(initial_yaw_deg=initial_yaw_deg,
                        walk_speed_m_s=walk_speed_m_s)
    for action_index, action in enumerate(actions):
        for _ in range(action["ticks"]):
            yield clock.advance(action["forward"], action["turn_deg_s"],
                                action_index=action_index)


def _obj_radius(path: Path) -> float:
    vertices = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("v "):
                fields = line.split()
                if len(fields) != 4:
                    raise ValueError("candidate OBJ contains invalid vertices")
                values = [float(value) for value in fields[1:]]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("candidate OBJ contains nonfinite vertices")
                vertices.append(values)
    if not vertices:
        raise ValueError("candidate OBJ contains no vertices")
    return max(math.hypot(vertex[0], vertex[2]) for vertex in vertices)


@dataclass(frozen=True)
class PackageInteraction:
    cells: frozenset[tuple[int, int]]
    cell_m: float
    player_radius_m: float
    candidate_blockers: tuple[tuple[float, float, float], ...]

    @classmethod
    def load(cls, package_root: Path) -> "PackageInteraction":
        package_root = Path(package_root)
        if package_root.is_symlink():
            raise ValueError("scene package root cannot be a symlink")
        package_root = package_root.resolve()
        scene = load_scene_package(package_root)
        interaction = scene["interaction"]
        cell_m = interaction["cell_size_m"]
        radius = scene["initial_player"]["radius_m"]
        rows = interaction["trusted_cells_xz"]
        if (isinstance(cell_m, bool) or not isinstance(cell_m, (int, float)) or
                not math.isfinite(cell_m) or cell_m <= 0 or
                isinstance(radius, bool) or not isinstance(radius, (int, float)) or
                not math.isfinite(radius) or radius <= 0 or
                not isinstance(rows, list) or not rows):
            raise ValueError("invalid trusted interaction extent")
        cells = set()
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2 or
                    any(type(value) is not int for value in row)):
                raise ValueError("invalid trusted floor cell")
            cells.add(tuple(row))
        if len(cells) != len(rows):
            raise ValueError("duplicate trusted floor cell")
        blockers = []
        for obj in scene["objects"]:
            if obj["state"] != "candidate" or obj["visual_mesh"] is None:
                continue
            center = obj["position_m"]
            extent = _obj_radius(package_root / obj["visual_mesh"])
            blockers.append((center[0], center[2], extent))
        return cls(frozenset(cells), float(cell_m), float(radius), tuple(blockers))

    def allows(self, x: float, z: float) -> bool:
        """Require every overlapped floor cell and candidate clearance."""
        if not math.isfinite(x) or not math.isfinite(z):
            raise ValueError("player position must be finite")
        radius, cell = self.player_radius_m, self.cell_m
        for i in range(math.floor((x - radius) / cell),
                       math.floor((x + radius) / cell) + 1):
            for j in range(math.floor((z - radius) / cell),
                           math.floor((z + radius) / cell) + 1):
                x0, z0 = i * cell, j * cell
                distance = math.hypot(max(x0 - x, 0, x - x0 - cell),
                                      max(z0 - z, 0, z - z0 - cell))
                if distance < radius - 1e-8 and (i, j) not in self.cells:
                    return False
        return all(math.hypot(x - bx, z - bz) >= radius + extent
                   for bx, bz, extent in self.candidate_blockers)
