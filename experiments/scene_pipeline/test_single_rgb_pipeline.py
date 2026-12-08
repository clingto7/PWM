import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from experiments.scene_pipeline.contracts import (
    create_scene_package, load_scene_package, sha256,
)
from experiments.scene_pipeline.package_physics import KinematicWorld
from experiments.scene_pipeline.single_rgb_pipeline import _inventory, check, run
from experiments.scene_pipeline.test_contracts import scene


class SingleRgbPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.da3 = self.root / "da3"
        self.sam = self.root / "sam"
        self.hunyuan = self.root / "hunyuan"
        for path in (self.da3, self.sam, self.hunyuan):
            path.mkdir()
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({"schema": "pwm.semantic-actions.v1",
            "actions": [{"ticks": 120, "forward": 0, "turn_deg_s": 0}]}))
        floor = self.root / "floor.obj"
        floor.write_text("v -2 0 1\nv 2 0 1\nv 2 0 5\nv -2 0 5\nf 1 2 3 4\n")
        obj = self.root / "object.obj"
        obj.write_text("v -.1 0 -.1\nv .1 0 -.1\nv 0 .1 .1\nf 1 2 3\n")
        self.sources = {f"meshes/{name}.obj": (
            obj if name.startswith("object") else floor) for name in (
            "boundary", "unknown", "floor_visual", "floor_collision",
            "object_visual", "object_collision")}

    def _rgb(self, name, color):
        root = self.root / name
        root.mkdir()
        image = root / "image.png"
        Image.new("RGB", (320, 240), color).save(image)
        (root / "manifest.json").write_text(json.dumps({
            "schema": "pwm.rgb-observation.v1",
            "camera": {"format": "RGB24", "width": 320, "height": 240,
                       "fov_degrees": 90, "pose": "unknown"},
            "frames": [{"file": "image.png", "sha256": sha256(image)}]}))
        return root, image

    def _fake_build(self, rgb_dir, _da3, _sam, _hunyuan, output, device, *,
                    profile_path=None):
        output.mkdir(parents=True)
        value = scene()
        observation_hash = sha256(rgb_dir / "image.png")
        value["observation_sha256"] = observation_hash
        for entity in (*value["surfaces"], *value["objects"]):
            for evidence in entity["evidence"]:
                evidence["observation_sha256"] = observation_hash
        value["initial_player"].update({"eye_offset_m": .7, "radius_m": .25,
                                         "height_m": 1.8})
        value["interaction"].update({"cell_size_m": .1,
            "trusted_cells_xz": [[x, z] for x in range(-20, 21)
                                 for z in range(-20, 51)]})
        (output / "scene_package").mkdir()
        create_scene_package(output / "scene_package/package", value, self.sources)
        (output / "chain.json").write_text(json.dumps({
            "status": "complete", "device": device}))
        return {"status": "complete"}

    @staticmethod
    def _fake_build_check(output):
        load_scene_package(output / "scene_package/package")
        if json.loads((output / "chain.json").read_text())["status"] != "complete":
            raise ValueError("bad fake build")
        return {"status": "complete"}

    def test_two_rgb_inputs_share_top_level_stage_contract_and_checker(self):
        observation_hashes = []
        for name, color in (("room-a", (20, 40, 60)),
                            ("room-b", (90, 30, 50))):
            rgb_dir, image = self._rgb(name, color)
            output = self.root / f"output-{name}"
            result = run(rgb_dir, self.da3, self.sam, self.hunyuan,
                self.actions, output, device="cpu", physics_backend="kinematic",
                proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
                build_check=self._fake_build_check)
            self.assertEqual(result["status"], "complete", result.get("failure"))
            self.assertEqual(list(result["stages"]),
                             ["build", "physics", "proxy24", "proxy30"])
            before = {p.relative_to(output).as_posix(): p.read_bytes()
                      for p in output.rglob("*") if p.is_file()}
            self.assertEqual(check(output, build_check=self._fake_build_check)[
                "completed_stages"], list(result["stages"]))
            after = {p.relative_to(output).as_posix(): p.read_bytes()
                     for p in output.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            package = load_scene_package(output / "build/scene_package/package")
            observation_hashes.append(package["observation_sha256"])
            self.assertEqual(package["observation_sha256"], sha256(image))
        self.assertNotEqual(*observation_hashes)

    def test_bad_action_is_a_checkable_input_failure(self):
        rgb_dir, _ = self._rgb("room", (10, 20, 30))
        self.actions.write_text("{}")
        output = self.root / "failed"
        result = run(rgb_dir, self.da3, self.sam, self.hunyuan,
            self.actions, output, device="cpu", physics_backend="kinematic",
            proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
            build_check=self._fake_build_check)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["current_stage"], "input")
        self.assertEqual(check(output, build_check=self._fake_build_check)["status"], "failed")

    def test_build_audit_failure_remains_a_failed_top_level_run(self):
        rgb_dir, _ = self._rgb("audit-room", (10, 20, 30))
        output = self.root / "audit-failed"

        def broken_check(_output):
            raise ValueError("build provenance missing")

        result = run(rgb_dir, self.da3, self.sam, self.hunyuan,
            self.actions, output, device="cpu", physics_backend="kinematic",
            proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
            build_check=broken_check)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["kind"], "audit")
        self.assertEqual(check(output, build_check=broken_check)["status"], "failed")
        with self.assertRaisesRegex(ValueError, "no longer reproduces"):
            check(output, build_check=self._fake_build_check)

    def test_checker_rejects_false_backend_and_swapped_proxy_rates(self):
        rgb_dir, _ = self._rgb("claim-room", (20, 50, 80))
        output = self.root / "claimed"
        self.assertEqual(run(rgb_dir, self.da3, self.sam, self.hunyuan,
            self.actions, output, device="cpu", physics_backend="kinematic",
            proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
            build_check=self._fake_build_check)["status"], "complete")
        path = output / "pipeline.json"
        document = json.loads(path.read_text())
        document["parameters"]["physics_backend"] = "pybullet"
        path.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "physics backend differs"):
            check(output, build_check=self._fake_build_check)
        document["parameters"]["physics_backend"] = "kinematic"
        (output / "proxy24").rename(output / "swap")
        (output / "proxy30").rename(output / "proxy24")
        (output / "swap").rename(output / "proxy30")
        document["inventory"] = _inventory(output)
        path.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "frame rate or backend differs"):
            check(output, build_check=self._fake_build_check)

    def test_replacement_physics_backend_uses_its_factory_for_replay(self):
        class CustomWorld(KinematicWorld):
            name = "fixture-custom-world"

        rgb_dir, _ = self._rgb("custom-room", (40, 50, 80))
        output = self.root / "custom"
        result = run(rgb_dir, self.da3, self.sam, self.hunyuan,
            self.actions, output, device="cpu", proxy_backend="cpu",
            proxy_width=64, also_30_fps=False, physics_factory=CustomWorld,
            build_runner=self._fake_build, build_check=self._fake_build_check)
        self.assertEqual(result["status"], "complete", result.get("failure"))
        self.assertEqual(check(output, build_check=self._fake_build_check,
                               physics_factory=CustomWorld)["status"], "complete")
        with self.assertRaisesRegex(ValueError, "requires its backend_factory"):
            check(output, build_check=self._fake_build_check)

    def test_build_failure_preserves_nested_reason(self):
        rgb_dir, _ = self._rgb("build-failed-room", (20, 40, 60))
        output = self.root / "build-failed"

        def failed_build(_rgb, _da3, _sam, _hunyuan, destination, _device, *,
                         profile_path=None):
            destination.mkdir(parents=True)
            return {"status": "failed", "failure": {"reason": "floor evidence absent"}}

        result = run(rgb_dir, self.da3, self.sam, self.hunyuan,
            self.actions, output, device="cpu", physics_backend="kinematic",
            proxy_backend="cpu", proxy_width=64, build_runner=failed_build,
            build_check=lambda _output: {"status": "failed"})
        self.assertEqual(result["failure"]["reason"], "floor evidence absent")
        self.assertEqual(result["failure"]["kind"], "stage_failed")
        self.assertEqual(check(output, build_check=lambda _output: {
            "status": "failed"})["status"], "failed")


if __name__ == "__main__":
    unittest.main()
