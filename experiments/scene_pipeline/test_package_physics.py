import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.scene_pipeline.action_timeline import DT_S
from experiments.scene_pipeline.contracts import create_scene_package, record_stage
from experiments.scene_pipeline.package_physics import KinematicWorld, check, run
from experiments.scene_pipeline.test_contracts import scene


class FakeWorld:
    name = "deterministic-fixture-backend"

    def __init__(self, package_root, scene_doc):
        self.position = list(scene_doc["initial_player"]["position_m"])
        self.yaw = 0.0
        self.closed = False

    def snapshot(self):
        half = math.radians(self.yaw) / 2
        return {"player_position_m": [round(x, 7) for x in self.position],
                "player_orientation_xyzw": [0, round(math.sin(half), 7),
                                             0, round(math.cos(half), 7)],
                "player_yaw_deg": round(self.yaw, 7), "objects": {},
                "player_object_contact_points": {}}

    def step(self, intent, interaction):
        vx, vz = intent["velocity_xz_m_s"]
        target_x = self.position[0] + vx * DT_S
        target_z = self.position[2] + vz * DT_S
        blocked = not interaction.allows(target_x, target_z)
        if not blocked:
            self.position[0], self.position[2] = target_x, target_z
        self.yaw = intent["yaw_deg"]
        return {**self.snapshot(), "blocked_by_unknown": blocked}

    def fixed_displacement_m(self):
        return 0.0

    def close(self):
        self.closed = True


class PackagePhysicsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        mesh = self.root / "mesh.obj"
        mesh.write_text("v -0.5 0 -0.5\nv 0.5 0 -0.5\nv 0 1 0.5\nf 1 2 3\n")
        sources = {f"meshes/{name}.obj": mesh for name in (
            "boundary", "unknown", "floor_visual", "floor_collision",
            "object_visual", "object_collision")}
        value = scene()
        value["initial_player"].update({"radius_m": .25, "height_m": 1.8})
        value["interaction"].update({
            "cell_size_m": .1,
            "trusted_cells_xz": [[x, z] for x in range(-20, 21)
                                 for z in range(-20, 21)],
        })
        self.package = self.root / "package"
        create_scene_package(self.package, value, sources)
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({
            "schema": "pwm.semantic-actions.v1",
            "actions": [{"ticks": 240, "forward": 1, "turn_deg_s": 0},
                        {"ticks": 30, "forward": 0, "turn_deg_s": 0}],
        }))

    def test_scripted_replay_stops_at_candidate_and_checks_without_writes(self):
        output = self.root / "physics"
        trajectory = run(self.package, self.actions, output, backend_factory=FakeWorld)
        self.assertEqual(trajectory["status"], "complete")
        self.assertEqual(len(trajectory["steps"]), 270)
        self.assertTrue(any(row["state"]["blocked_by_unknown"] for row in trajectory["steps"]))
        self.assertLess(trajectory["steps"][-1]["state"]["player_position_m"][2], 1.5)
        before = {path.relative_to(output).as_posix(): path.read_bytes()
                  for path in output.rglob("*") if path.is_file()}
        self.assertEqual(check(output, backend_factory=FakeWorld)["steps"], 270)
        after = {path.relative_to(output).as_posix(): path.read_bytes()
                 for path in output.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(check(output, replay=False)["replay_checked"])

    def test_cpu_kinematic_package_run_replays_without_pybullet(self):
        output = self.root / "cpu-physics"
        trajectory = run(self.package, self.actions, output, backend_factory=KinematicWorld)
        self.assertEqual(trajectory["backend"], KinematicWorld.name)
        self.assertEqual(trajectory["status"], "complete")
        self.assertEqual(check(output)["steps"], 270)
        moved = self.root / "moved-package"
        shutil.move(self.package, moved)
        self.assertEqual(check(output, moved)["steps"], 270)
        self.assertTrue(any(row["state"]["blocked_by_unknown"]
                            for row in trajectory["steps"]))
        self.assertEqual(trajectory["fixed_displacement_m"], 0)
        self.assertEqual(trajectory["measurements"]["contact_step_count"], 0)
        self.assertGreater(trajectory["measurements"]["blocked_unknown_steps"], 0)
        self.assertGreater(trajectory["measurements"]["player_path_m"], .5)

    def test_failed_action_is_recorded_and_source_mutation_is_detected(self):
        self.actions.write_text('{"schema":"pwm.semantic-actions.v1","actions":[]}')
        output = self.root / "failed"
        failure = run(self.package, self.actions, output, backend_factory=FakeWorld)
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(check(output)["status"], "failed")
        self.actions.write_text("changed")
        with self.assertRaisesRegex(ValueError, "action source changed"):
            check(output)

    def test_package_mutation_invalidates_replay(self):
        output = self.root / "physics"
        run(self.package, self.actions, output, backend_factory=FakeWorld)
        (self.package / "meshes/floor_visual.obj").write_text("changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            check(output, backend_factory=FakeWorld)

    def test_tilted_backend_is_kept_as_failed_physics(self):
        class TiltedWorld(FakeWorld):
            def snapshot(self):
                state = super().snapshot()
                state["player_orientation_xyzw"] = [.1, 0, 0, math.sqrt(.99)]
                return state

        output = self.root / "tilted"
        result = run(self.package, self.actions, output, backend_factory=TiltedWorld)
        self.assertEqual(result["status"], "failed")
        self.assertIn("not upright", result["reason"])
        self.assertEqual(check(output)["status"], "failed")

    def test_integrity_checker_rejects_rehashed_action_time_mismatch(self):
        output = self.root / "physics"
        run(self.package, self.actions, output, backend_factory=FakeWorld)
        trajectory_path = output / "trajectory.json"
        trajectory = json.loads(trajectory_path.read_text())
        trajectory["steps"][0]["intent"]["time_s"] = 3.0
        trajectory_path.write_text(json.dumps(trajectory))
        stage = json.loads((output / "stages/actions_physics.json").read_text())
        record_stage(output, "actions_physics", ["source.json", "actions.json"],
                     ["trajectory.json"], implementation=stage["implementation"],
                     version=stage["version"], parameters=stage["parameters"],
                     timing_s=stage["timing_s"])
        with self.assertRaisesRegex(ValueError, "intent or time axis"):
            check(output, replay=False)


if __name__ == "__main__":
    unittest.main()
