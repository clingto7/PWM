"""Accept live first-person controls through the portable package action clock.

Each JSONL command has ``forward``, ``turn_deg_s`` and optional ``ticks``.
The session advances immediately, then saves the same actions/trajectory
contract consumed by scripted physics and its read-only replay checker.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

from .action_timeline import (
    ActionClock, DT_S, MAX_TICKS, PackageInteraction, intents, validate_actions,
)
from .contracts import load_scene_package, record_stage
from .package_physics import (
    KinematicWorld, PyBulletWorld, SCHEMA, _initial_yaw, _measure,
    _simulate, _source, _state_close, _validate_state, _write,
    check as check_physics,
)


class LivePackageSession:
    """One clock tick per control sample; commands may group identical ticks."""

    def __init__(self, package_root: Path, *, backend_factory=None):
        started = time.perf_counter()
        package_root = Path(package_root)
        if package_root.is_symlink():
            raise ValueError("scene package root cannot be a symlink")
        self.package_root = package_root.resolve()
        scene = load_scene_package(self.package_root)
        self.interaction = PackageInteraction.load(self.package_root)
        self.object_ids = {obj["id"] for obj in scene["objects"]
                           if obj["state"] == "verified_movable"}
        self.clock = ActionClock(initial_yaw_deg=_initial_yaw(
            scene["initial_player"]["orientation_xyzw"]))
        self.world = (backend_factory or PyBulletWorld)(self.package_root, scene)
        try:
            self.initial = self.world.snapshot()
            _validate_state(self.initial, self.object_ids, stepped=False)
            position = self.initial["player_position_m"]
            if not self.interaction.allows(position[0], position[2]):
                raise ValueError("player starts outside trusted interaction extent")
        except Exception:
            self.world.close()
            raise
        self.setup_s = time.perf_counter() - started
        self.physics_s = 0.0
        self.rows: list[dict] = []
        self.actions: list[dict] = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def advance(self, forward: float, turn_deg_s: float, *, ticks: int = 1,
                on_step: Callable[[dict], None] | None = None) -> dict:
        if self.closed:
            raise RuntimeError("live package session is closed")
        action = {"ticks": ticks, "forward": forward, "turn_deg_s": turn_deg_s}
        normalized = validate_actions({"schema": "pwm.semantic-actions.v1",
                                       "actions": [action]})[0]
        if len(self.rows) + ticks > MAX_TICKS:
            raise ValueError("live action stream exceeds thirty seconds")
        last = None
        for _ in range(ticks):
            intent = self.clock.advance(normalized["forward"],
                                        normalized["turn_deg_s"],
                                        action_index=len(self.actions))
            started = time.perf_counter()
            state = self.world.step(intent, self.interaction)
            self.physics_s += time.perf_counter() - started
            _validate_state(state, self.object_ids, stepped=True)
            position = state["player_position_m"]
            if not self.interaction.allows(position[0], position[2]):
                raise ValueError("live physics left trusted interaction extent")
            last = {"intent": intent, "state": state}
            self.rows.append(last)
            self.actions.append({"ticks": 1, "forward": normalized["forward"],
                                 "turn_deg_s": normalized["turn_deg_s"]})
            if on_step is not None:
                on_step(last)
        return last

    def trajectory(self, package_hash: str, actions_hash: str) -> dict:
        if self.closed or not self.actions:
            raise ValueError("live session needs controls before saving")
        fixed_displacement = self.world.fixed_displacement_m()
        return {"schema": SCHEMA, "status": "complete",
                "package_manifest_sha256": package_hash,
                "actions_sha256": actions_hash, "dt_s": DT_S,
                "backend": self.world.name,
                "runtime": getattr(self.world, "runtime", {"backend": self.world.name}),
                "initial": self.initial, "steps": self.rows,
                "measurements": _measure(self.initial, self.rows),
                "fixed_displacement_m": fixed_displacement,
                "timing_s": {"setup": self.setup_s, "physics": self.physics_s}}

    def close(self) -> None:
        if not self.closed:
            self.world.close()
            self.closed = True


def run(package_root: Path, controls: Iterable[dict], output: Path, *,
        backend_factory=None, on_step: Callable[[dict], None] | None = None) -> dict:
    package_root, output = Path(package_root), Path(output)
    if package_root.is_symlink() or output.is_symlink():
        raise ValueError("live package or output cannot be a symlink")
    package_root, output = package_root.resolve(), output.resolve()
    if output == package_root or package_root in output.parents:
        raise ValueError("live output must be outside the scene package")
    if output.exists() and any(output.iterdir()):
        raise ValueError("live physics output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    session = None
    actions_path = output / "actions.json"
    try:
        with LivePackageSession(package_root, backend_factory=backend_factory) as session:
            for command in controls:
                if not isinstance(command, dict) or set(command) not in (
                        {"forward", "turn_deg_s"}, {"forward", "turn_deg_s", "ticks"}):
                    raise ValueError("live control needs forward, turn_deg_s and optional ticks")
                session.advance(command["forward"], command["turn_deg_s"],
                                ticks=command.get("ticks", 1), on_step=on_step)
            if not session.actions:
                raise ValueError("live action stream is empty")
            _write(actions_path, {"schema": "pwm.semantic-actions.v1",
                                  "actions": session.actions})
            source = _source(package_root, actions_path)
            _write(output / "source.json", source)
            trajectory = session.trajectory(source["package_manifest_sha256"],
                                            source["actions_sha256"])
            _write(output / "trajectory.json", trajectory)
            record_stage(output, "actions_physics", ["source.json", "actions.json"],
                         ["trajectory.json"], implementation=session.world.name,
                         version="1", parameters={"dt_s": DT_S,
                                                   "source": "live-control-stream"},
                         timing_s={**trajectory["timing_s"],
                                   "total": time.perf_counter() - started})
            return trajectory
    except (Exception, KeyboardInterrupt) as exc:
        (output / "trajectory.json").unlink(missing_ok=True)
        (output / "stages/actions_physics.json").unlink(missing_ok=True)
        if session is not None and session.actions and not actions_path.exists():
            _write(actions_path, {"schema": "pwm.semantic-actions.v1",
                                  "actions": session.actions})
        source = _source(package_root, actions_path)
        _write(output / "source.json", source)
        reason = str(exc) or type(exc).__name__
        failure = {"schema": SCHEMA, "status": "failed", "reason": reason,
                   "type": type(exc).__name__, "elapsed_s": time.perf_counter() - started,
                   "source": source,
                   "accepted_steps": len(session.rows) if session else 0,
                   "initial": session.initial if session else None,
                   "accepted_rows": session.rows if session else [],
                   "backend": session.world.name if session else None}
        _write(output / "failure.json", failure)
        record_stage(output, "actions_physics",
                     ["source.json", *(["actions.json"] if actions_path.is_file() else [])],
                     ["failure.json"], implementation="package-live-control",
                     version="1", parameters={"dt_s": DT_S},
                     timing_s={"total": failure["elapsed_s"]},
                     status="failed", failure=reason)
        return failure


def check(output: Path, package_root: Path | None = None, *,
          backend_factory=None, replay: bool = True) -> dict:
    """Check a live session, including the accepted prefix of a failed stream."""
    output = Path(output)
    result = check_physics(output, package_root, backend_factory=backend_factory,
                           replay=replay)
    output = output.resolve()
    if result["status"] == "complete":
        return result
    failure = result
    source = failure["source"]
    root = Path(package_root or source["package_root"]).resolve()
    actions_path = output / "actions.json"
    actions = (validate_actions(json.loads(actions_path.read_text()))
               if actions_path.is_file() else [])
    rows = failure.get("accepted_rows")
    count = failure.get("accepted_steps")
    if (type(count) is not int or count < 0 or not isinstance(rows, list) or
            len(rows) != count or sum(action["ticks"] for action in actions) != count):
        raise ValueError("failed live action and accepted-step count differ")
    initial = failure.get("initial")
    if initial is None:
        if count or failure.get("backend") is not None:
            raise ValueError("failed live session lacks initial state")
        return failure
    scene = load_scene_package(root)
    object_ids = {obj["id"] for obj in scene["objects"]
                  if obj["state"] == "verified_movable"}
    _validate_state(initial, object_ids, stepped=False)
    interaction = PackageInteraction.load(root)
    expected = list(intents(actions, initial_yaw_deg=_initial_yaw(
        scene["initial_player"]["orientation_xyzw"]))) if actions else []
    for row, intent in zip(rows, expected):
        if row.get("intent") != intent:
            raise ValueError("failed live intent differs from accepted actions")
        state = row.get("state")
        _validate_state(state, object_ids, stepped=True)
        position = state["player_position_m"]
        if not interaction.allows(position[0], position[2]):
            raise ValueError("failed live prefix leaves trusted extent")
    if replay and actions:
        if (backend_factory is None and failure["backend"] not in
                (KinematicWorld.name, PyBulletWorld.name)):
            raise ValueError("custom live backend replay requires backend_factory")
        factory = (backend_factory or (KinematicWorld
            if failure["backend"] == KinematicWorld.name else PyBulletWorld))
        reproduced = _simulate(root, scene, actions, factory)
        if (reproduced["backend"] != failure["backend"] or
                not _state_close(reproduced["initial"], initial) or
                len(reproduced["steps"]) != count or any(
                    expected_row["intent"] != actual_row["intent"] or
                    not _state_close(expected_row["state"], actual_row["state"])
                    for expected_row, actual_row in zip(reproduced["steps"], rows))):
            raise ValueError("failed live prefix replay differs")
    return failure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("package", type=Path)
    runner.add_argument("output", type=Path)
    runner.add_argument("--backend", choices=("pybullet", "kinematic"), default="pybullet")
    checker = commands.add_parser("check")
    checker.add_argument("output", type=Path)
    checker.add_argument("--package", type=Path)
    checker.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args()

    def commands():
        for line in sys.stdin:
            if line.strip():
                yield json.loads(line)

    result = (run(args.package, commands(), args.output,
                  backend_factory=KinematicWorld if args.backend == "kinematic" else PyBulletWorld,
                  on_step=lambda row: print(json.dumps({
                      "time_s": row["intent"]["time_s"], "state": row["state"]},
                      sort_keys=True, allow_nan=False), flush=True))
              if args.command == "run" else check(
                  args.output, args.package, replay=not args.integrity_only))
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    if result["status"] == "failed":
        parser.exit(2, "live package physics failed; see failure.json\n")


if __name__ == "__main__":
    main()
