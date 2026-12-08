import tempfile
import unittest
from pathlib import Path

from experiments.scene_pipeline.action_timeline import (
    ActionClock, DT_S, PackageInteraction, intents, validate_actions,
)
from experiments.scene_pipeline.contracts import create_scene_package
from experiments.scene_pipeline.test_contracts import scene


class ActionTimelineTests(unittest.TestCase):
    def test_move_turn_and_stop_share_one_tick_clock(self):
        actions = validate_actions({"schema": "pwm.semantic-actions.v1", "actions": [
            {"ticks": 120, "forward": 1, "turn_deg_s": 90},
            {"ticks": 2, "forward": 0, "turn_deg_s": 0},
        ]})
        steps = list(intents(actions))
        self.assertEqual(len(steps), 122)
        self.assertAlmostEqual(steps[119]["yaw_deg"], 90)
        self.assertAlmostEqual(steps[119]["velocity_xz_m_s"][0], 1)
        self.assertAlmostEqual(steps[120]["time_s"], 1)
        self.assertTrue(steps[120]["stopped"])
        self.assertEqual(steps[120]["velocity_xz_m_s"], [0, 0])
        self.assertAlmostEqual(DT_S, 1 / 120)
        live = ActionClock()
        self.assertEqual(live.advance(1, 90, action_index=0), steps[0])
        for _ in range(119):
            live.advance(1, 90, action_index=0)
        self.assertEqual(live.advance(0, 0, action_index=1), steps[120])

    def test_invalid_action_fails_before_physics(self):
        for action in ({"ticks": 0, "forward": 1, "turn_deg_s": 0},
                       {"ticks": 1, "forward": float("nan"), "turn_deg_s": 0},
                       {"ticks": 3601, "forward": 1, "turn_deg_s": 0},
                       {"ticks": 1, "forward": 1, "turn_deg_s": 400}):
            with self.subTest(action=action), self.assertRaises(ValueError):
                validate_actions({"schema": "pwm.semantic-actions.v1", "actions": [action]})

    def test_package_boundary_and_candidate_blocker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "triangle.obj"
            source.write_text("v -0.5 0 -0.5\nv 0.5 0 -0.5\nv 0 1 0.5\nf 1 2 3\n")
            value = scene()
            value["initial_player"]["radius_m"] = .25
            value["interaction"]["cell_size_m"] = .1
            value["interaction"]["trusted_cells_xz"] = [
                [x, z] for x in range(-20, 21) for z in range(-20, 21)]
            sources = {name: source for name in (
                "meshes/boundary.obj", "meshes/unknown.obj",
                "meshes/floor_visual.obj", "meshes/floor_collision.obj",
                "meshes/object_visual.obj", "meshes/object_collision.obj")}
            create_scene_package(root / "package", value, sources)
            geometry = PackageInteraction.load(root / "package")
            self.assertTrue(geometry.allows(0, 0))
            self.assertFalse(geometry.allows(0, 1.1))
            self.assertFalse(geometry.allows(2.2, 0))
            (root / "package/meshes/object_visual.obj").write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                PackageInteraction.load(root / "package")


if __name__ == "__main__":
    unittest.main()
