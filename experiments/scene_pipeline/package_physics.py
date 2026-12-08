"""Run and replay scripted first-person physics from a portable scene package.

PyBullet is the first backend. The action clock and scene package are engine
neutral, and a backend can be injected for local contract tests. No rendering
or model weights are needed for this stage.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import time
from pathlib import Path

from .action_timeline import DT_S, PackageInteraction, _obj_radius, intents, validate_actions
from .contracts import check_stage, load_scene_package, record_stage, sha256

SCHEMA = "pwm.package-physics.v1"
PLAYER_MASS_KG = 80.0


def _initial_yaw(quaternion_xyzw: list[float]) -> float:
    x, y, z, w = quaternion_xyzw
    return math.degrees(math.atan2(2 * (w * y + x * z),
                                   1 - 2 * (y * y + z * z))) % 360


class KinematicWorld:
    """CPU interaction and replay without rigid-body pushes."""

    name = "bounded-kinematic-cpu-v1"
    runtime = {"python": platform.python_version()}

    def __init__(self, package_root: Path, scene: dict):
        self.position = list(scene["initial_player"]["position_m"])
        self.yaw_deg = _initial_yaw(scene["initial_player"]["orientation_xyzw"])
        self.objects = {obj["id"]: {
            "position_m": obj["position_m"],
            "orientation_xyzw": obj["orientation_xyzw"]}
            for obj in scene["objects"] if obj["state"] == "verified_movable"}
        self.object_blockers = tuple(
            (obj["position_m"][0], obj["position_m"][2],
             _obj_radius(package_root / obj["collision_mesh"]))
            for obj in scene["objects"] if obj["state"] == "verified_movable")

    def snapshot(self) -> dict:
        angle = math.radians(self.yaw_deg) / 2
        return {"player_position_m": [round(value, 7) for value in self.position],
                "player_orientation_xyzw": [0, round(math.sin(angle), 7),
                                             0, round(math.cos(angle), 7)],
                "player_yaw_deg": round(self.yaw_deg, 7),
                "objects": self.objects,
                "player_object_contact_points": {key: 0 for key in self.objects}}

    def step(self, intent: dict, interaction: PackageInteraction) -> dict:
        vx, vz = intent["velocity_xz_m_s"]
        x, z = self.position[0] + vx * DT_S, self.position[2] + vz * DT_S
        radius = interaction.player_radius_m
        unknown = not interaction.allows(x, z)
        object_collision = any(math.hypot(x - bx, z - bz) < radius + extent
                               for bx, bz, extent in self.object_blockers)
        blocked = unknown or object_collision
        if not blocked:
            self.position[0], self.position[2] = x, z
        self.yaw_deg = intent["yaw_deg"]
        return {**self.snapshot(), "blocked_by_unknown": unknown,
                "blocked_by_object": object_collision}

    def fixed_displacement_m(self) -> float:
        return 0.0

    def close(self) -> None:
        pass


class PyBulletWorld:
    name = "pybullet-direct-upright-capsule-v1"

    def __init__(self, package_root: Path, scene: dict):
        import pybullet as p

        self.p = p
        self.runtime = {"pybullet_api": p.getAPIVersion(),
                        "python": platform.python_version()}
        self.client = p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("PyBullet DIRECT connection failed")
        self.yaw_deg = _initial_yaw(scene["initial_player"]["orientation_xyzw"])
        self.fixed = []
        self.objects = {}
        try:
            p.setGravity(0, -9.81, 0, physicsClientId=self.client)
            p.setTimeStep(DT_S, physicsClientId=self.client)
            p.setPhysicsEngineParameter(numSolverIterations=80,
                                        deterministicOverlappingPairs=1,
                                        physicsClientId=self.client)
            for surface in scene["surfaces"]:
                self.fixed.append(self._static_mesh(package_root / surface["collision_mesh"]))
            self.fixed.append(self._static_mesh(package_root / scene["interaction"]["boundary_mesh"]))
            for obj in scene["objects"]:
                if obj["state"] != "verified_movable":
                    continue
                collision = p.createCollisionShape(
                    p.GEOM_MESH, fileName=str(package_root / obj["collision_mesh"]),
                    physicsClientId=self.client)
                if collision < 0:
                    raise ValueError(f"PyBullet rejected collision hull for {obj['id']}")
                body = p.createMultiBody(baseMass=obj["mass_kg"],
                    baseCollisionShapeIndex=collision, basePosition=obj["position_m"],
                    baseOrientation=obj["orientation_xyzw"], physicsClientId=self.client)
                if body < 0:
                    raise ValueError(f"PyBullet could not create movable body: {obj['id']}")
                p.changeDynamics(body, -1, lateralFriction=.75, rollingFriction=.03,
                                 restitution=0, linearDamping=.25, angularDamping=.35,
                                 physicsClientId=self.client)
                self.objects[obj["id"]] = body
            player = scene["initial_player"]
            radius, height = player["radius_m"], player["height_m"]
            if height <= 2 * radius:
                raise ValueError("player capsule height must exceed its diameter")
            capsule = p.createCollisionShape(
                p.GEOM_CAPSULE, radius=radius, height=height - 2 * radius,
                collisionFrameOrientation=p.getQuaternionFromEuler([math.pi / 2, 0, 0]),
                physicsClientId=self.client)
            if capsule < 0:
                raise ValueError("PyBullet could not create upright player capsule")
            self.player = p.createMultiBody(baseMass=PLAYER_MASS_KG,
                baseCollisionShapeIndex=capsule,
                basePosition=player["position_m"],
                baseOrientation=player["orientation_xyzw"], physicsClientId=self.client)
            if self.player < 0:
                raise ValueError("PyBullet could not create player body")
            p.changeDynamics(self.player, -1, lateralFriction=.8,
                             restitution=0, linearDamping=.1,
                             angularDamping=1.0, physicsClientId=self.client)
            self.fixed_starts = [p.getBasePositionAndOrientation(body, physicsClientId=self.client)
                                 for body in self.fixed]
        except Exception:
            self.close()
            raise

    def _static_mesh(self, path: Path) -> int:
        p = self.p
        collision = p.createCollisionShape(
            p.GEOM_MESH, fileName=str(path), flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
            physicsClientId=self.client)
        if collision < 0:
            raise ValueError(f"PyBullet rejected fixed collision mesh: {path.name}")
        body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision,
                                 physicsClientId=self.client)
        if body < 0:
            raise ValueError(f"PyBullet could not create fixed body: {path.name}")
        return body

    def snapshot(self) -> dict:
        p = self.p
        position, rotation = p.getBasePositionAndOrientation(self.player, physicsClientId=self.client)
        objects, contacts = {}, {}
        for object_id, body in self.objects.items():
            obj_pos, obj_rotation = p.getBasePositionAndOrientation(body, physicsClientId=self.client)
            objects[object_id] = {"position_m": [round(v, 7) for v in obj_pos],
                                  "orientation_xyzw": [round(v, 7) for v in obj_rotation]}
            contacts[object_id] = len(p.getContactPoints(bodyA=self.player, bodyB=body,
                                                        physicsClientId=self.client))
        return {"player_position_m": [round(v, 7) for v in position],
                "player_orientation_xyzw": [round(v, 7) for v in rotation],
                "player_yaw_deg": round(self.yaw_deg, 7),
                "objects": objects, "player_object_contact_points": contacts}

    def step(self, intent: dict, interaction: PackageInteraction) -> dict:
        p = self.p
        before, _ = p.getBasePositionAndOrientation(self.player, physicsClientId=self.client)
        vertical_velocity = p.getBaseVelocity(self.player, physicsClientId=self.client)[0][1]
        self.yaw_deg = intent["yaw_deg"]
        orientation = p.getQuaternionFromEuler([0, math.radians(self.yaw_deg), 0])
        p.resetBasePositionAndOrientation(self.player, before, orientation,
                                          physicsClientId=self.client)
        vx, vz = intent["velocity_xz_m_s"]
        preblocked = not interaction.allows(before[0] + vx * DT_S,
                                            before[2] + vz * DT_S)
        if preblocked:
            vx = vz = 0.0
        p.resetBaseVelocity(self.player, linearVelocity=[vx, vertical_velocity, vz],
                            angularVelocity=[0, 0, 0], physicsClientId=self.client)
        p.stepSimulation(physicsClientId=self.client)
        after, _ = p.getBasePositionAndOrientation(self.player, physicsClientId=self.client)
        postblocked = not interaction.allows(after[0], after[2])
        if postblocked:
            p.resetBasePositionAndOrientation(self.player, before, orientation,
                                              physicsClientId=self.client)
            p.resetBaseVelocity(self.player, linearVelocity=[0, 0, 0],
                                angularVelocity=[0, 0, 0], physicsClientId=self.client)
        else:
            p.resetBasePositionAndOrientation(self.player, after, orientation,
                                              physicsClientId=self.client)
            velocity, _ = p.getBaseVelocity(self.player, physicsClientId=self.client)
            p.resetBaseVelocity(self.player, linearVelocity=velocity,
                                angularVelocity=[0, 0, 0], physicsClientId=self.client)
        return {**self.snapshot(), "blocked_by_unknown": preblocked or postblocked}

    def fixed_displacement_m(self) -> float:
        p = self.p
        return max((math.dist(start[0], p.getBasePositionAndOrientation(
            body, physicsClientId=self.client)[0]) for body, start in
            zip(self.fixed, self.fixed_starts)), default=0.0)

    def close(self) -> None:
        if self.p.isConnected(self.client):
            self.p.disconnect(physicsClientId=self.client)


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _measure(initial: dict, rows: list[dict]) -> dict:
    last = rows[-1]["state"]
    contacts = [row for row in rows if any(
        value > 0 for value in row["state"]["player_object_contact_points"].values())]
    path = [initial["player_position_m"], *[
        row["state"]["player_position_m"] for row in rows]]
    return {"contact_step_count": len(contacts),
            "first_contact_s": contacts[0]["intent"]["time_s"] if contacts else None,
            "object_displacement_m": {object_id: math.dist(
                initial["objects"][object_id]["position_m"],
                last["objects"][object_id]["position_m"])
                for object_id in initial["objects"]},
            "player_path_m": sum(math.dist(a, b) for a, b in zip(path, path[1:])),
            "blocked_unknown_steps": sum(row["state"]["blocked_by_unknown"] for row in rows)}


def _source(package_root: Path, actions_path: Path) -> dict:
    return {"schema": SCHEMA,
            "package_manifest_sha256": sha256(package_root / "manifest.json")
                                       if (package_root / "manifest.json").is_file() else None,
            "actions_sha256": sha256(actions_path) if actions_path.is_file() else None,
            "package_root": str(package_root), "actions_path": str(actions_path)}


def _simulate(package_root: Path, scene: dict, actions: list[dict], backend_factory) -> dict:
    setup_started = time.perf_counter()
    interaction = PackageInteraction.load(package_root)
    world = backend_factory(package_root, scene)
    setup_s = time.perf_counter() - setup_started
    started = time.perf_counter()
    try:
        initial = world.snapshot()
        expected_objects = {obj["id"] for obj in scene["objects"]
                            if obj["state"] == "verified_movable"}
        _validate_state(initial, expected_objects, stepped=False)
        if not interaction.allows(initial["player_position_m"][0],
                                  initial["player_position_m"][2]):
            raise ValueError("player starts outside trusted interaction extent")
        rows = []
        for intent in intents(actions, initial_yaw_deg=_initial_yaw(
                scene["initial_player"]["orientation_xyzw"])):
            state = world.step(intent, interaction)
            _validate_state(state, expected_objects, stepped=True)
            if not interaction.allows(state["player_position_m"][0],
                                      state["player_position_m"][2]):
                raise ValueError("physics backend left trusted interaction extent")
            rows.append({"intent": intent, "state": state})
        return {"initial": initial, "steps": rows,
                "fixed_displacement_m": world.fixed_displacement_m(),
                "backend": world.name, "setup_s": setup_s,
                "runtime": getattr(world, "runtime", {"backend": world.name}),
                "physics_s": time.perf_counter() - started}
    finally:
        world.close()


def run(package_root: Path, actions_path: Path, output: Path, *,
        backend_factory=None) -> dict:
    package_root, actions_path, output = (Path(value).resolve()
                                          for value in (package_root, actions_path, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("physics run output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source = _source(package_root, actions_path)
    _write(output / "source.json", source)
    copied_actions = False
    try:
        scene = load_scene_package(package_root)
        document = json.loads(actions_path.read_text())
        actions = validate_actions(document)
        shutil.copyfile(actions_path, output / "actions.json")
        copied_actions = True
        simulation = _simulate(package_root, scene, actions,
                               backend_factory or PyBulletWorld)
        trajectory = {"schema": SCHEMA, "status": "complete",
                      "package_manifest_sha256": source["package_manifest_sha256"],
                      "actions_sha256": source["actions_sha256"],
                      "dt_s": DT_S, "backend": simulation["backend"],
                      "runtime": simulation["runtime"],
                      "initial": simulation["initial"],
                      "steps": simulation["steps"],
                      "measurements": _measure(simulation["initial"], simulation["steps"]),
                      "fixed_displacement_m": simulation["fixed_displacement_m"],
                      "timing_s": {"setup": simulation["setup_s"],
                                   "physics": simulation["physics_s"]}}
        write_started = time.perf_counter()
        _write(output / "trajectory.json", trajectory)
        write_s = time.perf_counter() - write_started
        record_stage(output, "actions_physics",
                     ["source.json", "actions.json"], ["trajectory.json"],
                     implementation=simulation["backend"], version="1",
                     parameters={"dt_s": DT_S},
                     timing_s={"setup": simulation["setup_s"],
                               "physics": simulation["physics_s"],
                               "trajectory_write": write_s,
                               "total": time.perf_counter() - started})
        return trajectory
    except Exception as exc:
        for stale in (output / "trajectory.json", output / "stages/actions_physics.json"):
            if stale.exists():
                stale.unlink()
        failure = {"schema": SCHEMA, "status": "failed", "reason": str(exc),
                   "type": type(exc).__name__, "elapsed_s": time.perf_counter() - started,
                   "source": source}
        _write(output / "failure.json", failure)
        record_stage(output, "actions_physics",
                     ["source.json", *(["actions.json"] if copied_actions else [])],
                     ["failure.json"], implementation="package_physics",
                     version="1", parameters={"dt_s": DT_S},
                     timing_s={"total": failure["elapsed_s"]},
                     status="failed", failure=str(exc))
        return failure


def _state_close(left: dict, right: dict, tolerance: float = 1e-5) -> bool:
    if left.keys() != right.keys():
        return False
    for key in ("player_position_m", "player_orientation_xyzw"):
        if len(left[key]) != len(right[key]) or not all(math.isclose(a, b, rel_tol=0, abs_tol=tolerance)
                   for a, b in zip(left[key], right[key])):
            return False
    if not math.isclose(left["player_yaw_deg"], right["player_yaw_deg"],
                        rel_tol=0, abs_tol=tolerance):
        return False
    if (left["player_object_contact_points"] != right["player_object_contact_points"] or
            left.get("blocked_by_unknown") != right.get("blocked_by_unknown") or
            left.get("blocked_by_object") != right.get("blocked_by_object") or
            left["objects"].keys() != right["objects"].keys()):
        return False
    for object_id in left["objects"]:
        for key in ("position_m", "orientation_xyzw"):
            if (len(left["objects"][object_id][key]) != len(right["objects"][object_id][key]) or
                    not all(math.isclose(a, b, rel_tol=0, abs_tol=tolerance)
                       for a, b in zip(left["objects"][object_id][key],
                                       right["objects"][object_id][key]))):
                return False
    return True


def _finite_vector(value: object, size: int) -> bool:
    return (isinstance(value, list) and len(value) == size and
            all(not isinstance(number, bool) and isinstance(number, (int, float)) and
                math.isfinite(number) for number in value))


def _validate_state(state: object, object_ids: set[str], *, stepped: bool) -> None:
    if not isinstance(state, dict) or not _finite_vector(state.get("player_position_m"), 3):
        raise ValueError("physics player position is invalid")
    orientation = state.get("player_orientation_xyzw")
    if (not _finite_vector(orientation, 4) or
            abs(sum(value * value for value in orientation) - 1) > 1e-3 or
            abs(orientation[0]) > 1e-4 or abs(orientation[2]) > 1e-4):
        raise ValueError("physics player is not upright")
    yaw = state.get("player_yaw_deg")
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        raise ValueError("physics player heading is invalid")
    objects, contacts = state.get("objects"), state.get("player_object_contact_points")
    if not isinstance(objects, dict) or not isinstance(contacts, dict) or set(objects) != object_ids or set(contacts) != object_ids:
        raise ValueError("physics object or contact inventory differs")
    for object_id in object_ids:
        obj = objects[object_id]
        if (not isinstance(obj, dict) or not _finite_vector(obj.get("position_m"), 3) or
                not _finite_vector(obj.get("orientation_xyzw"), 4) or
                type(contacts[object_id]) is not int or contacts[object_id] < 0):
            raise ValueError("physics object state or contact count is invalid")
    if stepped and type(state.get("blocked_by_unknown")) is not bool:
        raise ValueError("physics boundary status is invalid")
    if stepped and "blocked_by_object" in state and type(state["blocked_by_object"]) is not bool:
        raise ValueError("physics object boundary status is invalid")
    if not stepped and "blocked_by_unknown" in state:
        raise ValueError("initial physics state cannot report a step boundary")


def check(output: Path, package_root: Path | None = None, *,
          backend_factory=None, replay: bool = True) -> dict:
    """Verify sources and trajectory; replay uses the same backend without writes."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("physics output cannot be a symlink")
    output = output.resolve()
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("physics output contains a symlink")
    stage = check_stage(output, "actions_physics")
    source = json.loads((output / "source.json").read_text())
    root = Path(package_root or source["package_root"]).resolve()
    if source["package_manifest_sha256"] is not None and sha256(root / "manifest.json") != source["package_manifest_sha256"]:
        raise ValueError("physics source package changed")
    if (output / "actions.json").is_file() and sha256(output / "actions.json") != source["actions_sha256"]:
        raise ValueError("physics action input changed")
    if (not (output / "actions.json").is_file() and source["actions_sha256"] is not None and
            sha256(Path(source["actions_path"])) != source["actions_sha256"]):
        raise ValueError("failed physics action source changed")
    files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if stage["status"] == "failed":
        expected = {"source.json", "failure.json", "stages/actions_physics.json"}
        if (output / "actions.json").is_file():
            expected.add("actions.json")
        failure = json.loads((output / "failure.json").read_text())
        if files != expected or failure["status"] != "failed" or failure["source"] != source:
            raise ValueError("invalid failed physics stage")
        return failure
    if files != {"source.json", "actions.json", "trajectory.json", "stages/actions_physics.json"}:
        raise ValueError("unexpected physics stage files")
    scene = load_scene_package(root)
    actions = validate_actions(json.loads((output / "actions.json").read_text()))
    trajectory = json.loads((output / "trajectory.json").read_text())
    if (trajectory.get("schema") != SCHEMA or trajectory.get("status") != "complete" or
            trajectory.get("package_manifest_sha256") != source["package_manifest_sha256"] or
            trajectory.get("actions_sha256") != source["actions_sha256"] or
            trajectory.get("dt_s") != DT_S or len(trajectory.get("steps", [])) != sum(
                action["ticks"] for action in actions)):
        raise ValueError("invalid physics trajectory lineage or length")
    if stage["implementation"] != trajectory.get("backend"):
        raise ValueError("physics backend identity differs")
    if not isinstance(trajectory.get("runtime"), dict) or not trajectory["runtime"]:
        raise ValueError("physics runtime version is missing")
    timing = trajectory.get("timing_s")
    if (not isinstance(timing, dict) or set(timing) != {"setup", "physics"} or
            any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value < 0 for value in timing.values())):
        raise ValueError("invalid physics timing")
    displacement = trajectory.get("fixed_displacement_m")
    if (isinstance(displacement, bool) or not isinstance(displacement, (int, float)) or
            not math.isfinite(displacement) or displacement < 0):
        raise ValueError("invalid fixed environment displacement")
    if displacement > 1e-6:
        raise ValueError("fixed environment moved")
    object_ids = {obj["id"] for obj in scene["objects"] if obj["state"] == "verified_movable"}
    interaction = PackageInteraction.load(root)
    _validate_state(trajectory["initial"], object_ids, stepped=False)
    if not interaction.allows(trajectory["initial"]["player_position_m"][0],
                              trajectory["initial"]["player_position_m"][2]):
        raise ValueError("physics player starts outside trusted extent")
    expected_intents = intents(actions, initial_yaw_deg=_initial_yaw(
        scene["initial_player"]["orientation_xyzw"]))
    for row, expected_intent in zip(trajectory["steps"], expected_intents):
        if not isinstance(row, dict) or row.get("intent") != expected_intent:
            raise ValueError("physics intent or time axis differs from action script")
        _validate_state(row.get("state"), object_ids, stepped=True)
        position = row["state"]["player_position_m"]
        if not interaction.allows(position[0], position[2]):
            raise ValueError("physics player left trusted extent")
    measurements = _measure(trajectory["initial"], trajectory["steps"])
    recorded = trajectory.get("measurements")
    if not isinstance(recorded, dict) or set(recorded) != set(measurements):
        raise ValueError("physics measurements are missing")
    for key, expected in measurements.items():
        value = recorded[key]
        if isinstance(expected, dict):
            if (not isinstance(value, dict) or set(value) != set(expected) or
                    any(not math.isclose(value[name], expected[name], rel_tol=0, abs_tol=1e-6)
                        for name in expected)):
                raise ValueError("physics object displacement differs")
        elif isinstance(expected, float):
            if not isinstance(value, (int, float)) or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"physics measurement differs: {key}")
        elif value != expected:
            raise ValueError(f"physics measurement differs: {key}")
    if replay:
        selected_backend = (backend_factory or
                            (KinematicWorld if trajectory["backend"] == KinematicWorld.name
                             else PyBulletWorld))
        reproduced = _simulate(root, scene, actions, selected_backend)
        if (reproduced["backend"] != trajectory["backend"] or
                reproduced["runtime"] != trajectory["runtime"] or
                not _state_close(reproduced["initial"], trajectory["initial"]) or
                len(reproduced["steps"]) != len(trajectory["steps"]) or
                not math.isclose(reproduced["fixed_displacement_m"],
                                 trajectory["fixed_displacement_m"], rel_tol=0, abs_tol=1e-6)):
            raise ValueError("physics replay differs from saved trajectory")
        for expected, actual in zip(reproduced["steps"], trajectory["steps"]):
            if expected["intent"] != actual["intent"] or not _state_close(
                    expected["state"], actual["state"]):
                raise ValueError("physics replay step differs")
    return {"schema": SCHEMA, "status": "complete", "passed": True,
            "steps": len(trajectory["steps"]), "replay_checked": replay}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    for name in ("package", "actions", "output"):
        runner.add_argument(name, type=Path)
    runner.add_argument("--backend", choices=("pybullet", "kinematic"), default="pybullet")
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    checker.add_argument("--package", type=Path)
    checker.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args()
    result = (run(args.package, args.actions, args.output,
                  backend_factory=KinematicWorld if args.backend == "kinematic" else PyBulletWorld)
              if args.command == "run"
              else check(args.output, args.package, replay=not args.integrity_only))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["status"] == "failed":
        parser.exit(2, "package physics failed; see failure.json\n")


if __name__ == "__main__":
    main()
