import json
import tempfile
import unittest
from pathlib import Path

from experiments.scene_pipeline.contracts import create_scene_package, record_stage
from experiments.scene_pipeline.package_live import LivePackageSession, check, run
from experiments.scene_pipeline.package_physics import (
    KinematicWorld, run as run_scripted,
)
from experiments.scene_pipeline.proxy_stage import check as check_proxy, run as run_proxy
from experiments.scene_pipeline.test_contracts import scene


class PackageLiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        floor = self.root / "floor.obj"
        floor.write_text("v -2 0 1\nv 2 0 1\nv 0 0 4\nf 1 2 3\n")
        obj = self.root / "object.obj"
        obj.write_text("v -.1 0 -.1\nv .1 0 -.1\nv 0 .1 .1\nf 1 2 3\n")
        sources = {f"meshes/{name}.obj": (
            obj if name.startswith("object") else floor) for name in (
            "boundary", "unknown", "floor_visual", "floor_collision",
            "object_visual", "object_collision")}
        value = scene()
        value["initial_player"].update({"eye_offset_m": .7, "radius_m": .25,
                                         "height_m": 1.8})
        value["interaction"].update({"cell_size_m": .1,
            "trusted_cells_xz": [[x, z] for x in range(-20, 21)
                                 for z in range(-20, 41)]})
        self.package = self.root / "package"
        create_scene_package(self.package, value, sources)

    def test_live_stream_and_script_share_intents_and_replay(self):
        controls = [
            {"ticks": 30, "forward": 1, "turn_deg_s": 0},
            {"ticks": 30, "forward": 0, "turn_deg_s": 90},
            {"ticks": 30, "forward": 0, "turn_deg_s": 0},
        ]
        output = self.root / "live"
        responses = []
        live = run(self.package, controls, output, backend_factory=KinematicWorld,
                   on_step=responses.append)
        self.assertEqual(live["status"], "complete")
        self.assertEqual(len(responses), 90)
        self.assertEqual(responses[-1], live["steps"][-1])
        self.assertEqual(len(live["steps"]), 90)
        self.assertTrue(all(row["intent"]["stopped"] for row in live["steps"][60:]))
        before = {p.relative_to(output).as_posix(): p.read_bytes()
                  for p in output.rglob("*") if p.is_file()}
        self.assertEqual(check(output)["steps"], 90)
        after = {p.relative_to(output).as_posix(): p.read_bytes()
                 for p in output.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        scripted = run_scripted(self.package, output / "actions.json",
                                self.root / "scripted", backend_factory=KinematicWorld)
        self.assertEqual(live["steps"], scripted["steps"])
        self.assertEqual(live["initial"], scripted["initial"])
        proxy = self.root / "live-proxy"
        self.assertEqual(run_proxy(self.package, output, proxy, fps=24, width=64,
                                   backend="cpu")["status"], "complete")
        self.assertEqual(check_proxy(proxy)["frames"], 19)

    def test_session_advances_immediately_and_rejects_closed_use(self):
        with LivePackageSession(self.package, backend_factory=KinematicWorld) as session:
            initial_z = session.initial["player_position_m"][2]
            last = session.advance(1, 0, ticks=10)
            self.assertGreater(last["state"]["player_position_m"][2], initial_z)
            self.assertEqual(last["intent"]["step"], 9)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            session.advance(0, 0)

    def test_invalid_control_keeps_checkable_failure(self):
        output = self.root / "invalid"
        result = run(self.package, [{"forward": 2, "turn_deg_s": 0}], output,
                     backend_factory=KinematicWorld)
        self.assertEqual(result["status"], "failed")
        self.assertIn("invalid movement", result["reason"])
        self.assertEqual(check(output)["status"], "failed")
        self.assertEqual(json.loads((output / "failure.json").read_text())[
            "accepted_steps"], 0)

    def test_mid_command_failure_keeps_replayable_accepted_prefix(self):
        class FailsAtFourth(KinematicWorld):
            name = "fixture-fails-at-fourth"

            def __init__(self, package_root, scene_doc):
                super().__init__(package_root, scene_doc)
                self.count = 0

            def step(self, intent, interaction):
                self.count += 1
                if self.count == 4:
                    raise RuntimeError("physics step failed")
                return super().step(intent, interaction)

        output = self.root / "partial"
        failure = run(self.package, [{"ticks": 10, "forward": 1,
                                      "turn_deg_s": 0}], output,
                      backend_factory=FailsAtFourth)
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["accepted_steps"], 3)
        actions = json.loads((output / "actions.json").read_text())["actions"]
        self.assertEqual(len(actions), 3)
        self.assertEqual(check(output, backend_factory=FailsAtFourth)[
            "accepted_steps"], 3)
        failure_path = output / "failure.json"
        document = json.loads(failure_path.read_text())
        document["accepted_rows"][0]["intent"]["step"] = 999
        failure_path.write_text(json.dumps(document))
        stage = json.loads((output / "stages/actions_physics.json").read_text())
        record_stage(output, "actions_physics", ["source.json", "actions.json"],
                     ["failure.json"], implementation=stage["implementation"],
                     version=stage["version"], parameters=stage["parameters"],
                     timing_s=stage["timing_s"], status="failed",
                     failure=stage["failure"])
        with self.assertRaisesRegex(ValueError, "intent differs"):
            check(output, backend_factory=FailsAtFourth)

    def test_keyboard_interrupt_saves_prefix_and_failure(self):
        output = self.root / "interrupted"

        def interrupt(row):
            if row["intent"]["step"] == 2:
                raise KeyboardInterrupt()

        failure = run(self.package, [{"ticks": 10, "forward": 1,
                                      "turn_deg_s": 0}], output,
                      backend_factory=KinematicWorld, on_step=interrupt)
        self.assertEqual(failure["type"], "KeyboardInterrupt")
        self.assertEqual(failure["accepted_steps"], 3)
        self.assertEqual(check(output)["accepted_steps"], 3)


if __name__ == "__main__":
    unittest.main()
