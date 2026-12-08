import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.indoor_static import da3_observation
from experiments.scene_pipeline.contracts import (
    create_scene_package, load_scene_package, sha256,
)
from experiments.scene_pipeline.case_audit import inspect as inspect_case
from experiments.scene_pipeline.cohort_audit import inspect as inspect_cohort
from experiments.scene_pipeline.package_physics import KinematicWorld
from experiments.scene_pipeline.single_rgb_pipeline import (
    _inventory, _prepare_rgb_input, _same_rgb_pixels, check, run,
)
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

    def _rgb(self, name, color, suffix=".png"):
        root = self.root / name
        root.mkdir()
        image = root / f"image{suffix}"
        Image.new("RGB", (320, 240), color).save(image)
        (root / "manifest.json").write_text(json.dumps({
            "schema": "pwm.rgb-observation.v1",
            "camera": {"format": "RGB24", "width": 320, "height": 240,
                       "fov_degrees": 90, "pose": "unknown"},
            "frames": [{"file": image.name, "sha256": sha256(image)}]}))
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
        for name, color, suffix in (("room-a", (20, 40, 60), ".jpg"),
                                    ("room-b", (90, 30, 50), ".png")):
            rgb_dir, image = self._rgb(name, color, suffix)
            output = self.root / f"output-{name}"
            result = run(image, self.da3, self.sam, self.hunyuan,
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
            self.assertEqual(package["observation_sha256"],
                             sha256(output / "input_rgb/image.png"))
            self.assertEqual(result["inputs"]["rgb_source_sha256"], sha256(image))
            original = image.read_bytes()
            image.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "original RGB source differs"):
                check(output, build_check=self._fake_build_check)
            image.write_bytes(original)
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
        audited = inspect_case(output, build_check=self._fake_build_check)
        self.assertEqual(audited["pipeline_status"], "failed")
        self.assertEqual(audited["evidence"], {})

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

    def test_original_vehicle_jpg_uses_the_same_rgb_observation_input(self):
        vehicle = Path(__file__).resolve().parents[1] / "first_image/input.jpg"
        output = self.root / "vehicle-adapter"
        output.mkdir()
        folder, source_hash = _prepare_rgb_input(vehicle, output, 90)
        manifest, frames, _ = da3_observation._read_inputs(folder)
        self.assertEqual(source_hash, sha256(vehicle))
        self.assertEqual(manifest["camera"]["fov_degrees"], 90)
        self.assertEqual(len(frames), 1)
        self.assertTrue(_same_rgb_pixels(vehicle, frames[0][1]))

    def test_bare_input_rejects_animation_and_transparency(self):
        animated = self.root / "animated.gif"
        Image.new("RGB", (40, 40), "red").save(animated, save_all=True,
            append_images=[Image.new("RGB", (40, 40), "blue")], duration=100)
        animation_output = self.root / "animation-output"
        animation_output.mkdir()
        with self.assertRaisesRegex(ValueError, "multiple frames"):
            _prepare_rgb_input(animated, animation_output, 90)
        transparent = self.root / "transparent.png"
        Image.new("RGBA", (40, 40), (10, 20, 30, 0)).save(transparent)
        transparent_output = self.root / "transparent-output"
        transparent_output.mkdir()
        with self.assertRaisesRegex(ValueError, "transparency"):
            _prepare_rgb_input(transparent, transparent_output, 90)

    def test_case_audit_reports_checked_evidence_and_unavailable_stages(self):
        rgb_dir, image = self._rgb("audit-evidence", (30, 40, 50))
        output = self.root / "case-evidence"
        result = run(image, self.da3, self.sam, self.hunyuan,
            self.actions, output, device="cpu", physics_backend="kinematic",
            proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
            build_check=self._fake_build_check)
        self.assertEqual(result["status"], "complete")
        before = _inventory(output)
        audited = inspect_case(output, build_check=self._fake_build_check)
        self.assertEqual(before, _inventory(output))
        self.assertEqual(audited["evidence"]["structure"]["status"], "unavailable")
        self.assertEqual(audited["evidence"]["physics"]["backend"],
                         KinematicWorld.name)
        self.assertEqual(audited["evidence"]["proxy24"]["fps"], 24)
        self.assertEqual(audited["evidence"]["proxy30"]["fps"], 30)
        self.assertTrue(audited["replay_checked"])
        self.assertIn("EdenLive output unavailable", audited["pending_review"])
        structure = output / "build/structure"
        structure.mkdir()
        (structure / "surfaces.json").write_text(json.dumps({
            "surfaces": {"floor": {"triangles": 2}, "wall": {"triangles": 1}}}))
        np.save(structure / "coverage.npy", np.array([[0, 1, 2], [1, 2, 0]], dtype=np.uint8))
        objects = output / "build/objects"
        (objects / "object-0").mkdir(parents=True)
        (objects / "stage.json").write_text(json.dumps({
            "model_implementation": "injected_provider_fixture",
            "source": {"profile_sha256": None},
            "objects": [{"object_id": "object-0", "report": "object-0/report.json"}]}))
        (objects / "object-0/report.json").write_text(json.dumps({
            "status": "candidate", "stage_status": "failed", "failure_phase": "image_fit",
            "failure_reason": "fit below limit", "tiers": [{"target_faces": 500,
                "actual_faces": 490, "status": "complete", "file": "tier_500.glb"}],
            "evaluation": {"fit": {"status": "candidate", "best": {
                "silhouette_iou": .4, "yaw_deg": 45}}}}))
        pipeline_path = output / "pipeline.json"
        pipeline = json.loads(pipeline_path.read_text())
        pipeline["inventory"] = _inventory(output)
        pipeline_path.write_text(json.dumps(pipeline))
        detailed = inspect_case(output, build_check=self._fake_build_check)
        self.assertEqual(detailed["evidence"]["structure"]["observed_pixel_bounds_xyxy"]["wall"],
                         [1, 0, 3, 2])
        self.assertIsNone(detailed["evidence"]["structure"]["observed_pixel_bounds_xyxy"]["ceiling"])
        self.assertEqual(detailed["evidence"]["object_mesh_stage"]["objects"][0]
                         ["decimation_tiers"][0]["actual_faces"], 490)
        self.assertEqual(detailed["evidence"]["object_mesh_stage"]["objects"][0]
                         ["failure_phase"], "image_fit")
        (output / "proxy24/ledger.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            inspect_case(output, build_check=self._fake_build_check)

    def test_cohort_counts_failed_inputs_and_distinct_completed_rgb(self):
        outputs = {}
        for name, color in (("one", (10, 20, 30)), ("two", (50, 60, 70))):
            _, image = self._rgb(name, color)
            output = self.root / f"cohort-{name}"
            result = run(image, self.da3, self.sam, self.hunyuan,
                self.actions, output, device="cpu", physics_backend="kinematic",
                proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
                build_check=self._fake_build_check)
            self.assertEqual(result["status"], "complete")
            outputs[name] = output
        failed = self.root / "cohort-failed"
        failed.mkdir()
        cohort = inspect_cohort({"one": outputs["one"], "failed": failed},
                                build_check=self._fake_build_check)
        self.assertEqual(cohort["indoor_failed_or_unverifiable_count"], 1)
        self.assertIn("integrity_error", cohort["cases"]["failed"])
        self.assertFalse(cohort["automatic_evidence"]["two_distinct_indoor_rgb_complete"])
        bad_actions = self.root / "bad-actions.json"
        bad_actions.write_text("{}")
        failed_pipeline = self.root / "cohort-stage-failed"
        result = run(outputs["one"].parent / "one/image.png", self.da3,
            self.sam, self.hunyuan, bad_actions, failed_pipeline, device="cpu",
            physics_backend="kinematic", proxy_backend="cpu", proxy_width=64,
            build_runner=self._fake_build, build_check=self._fake_build_check)
        self.assertEqual(result["status"], "failed")
        cohort = inspect_cohort({"one": outputs["one"], "failed": failed_pipeline},
                                build_check=self._fake_build_check)
        self.assertEqual(cohort["cases"]["failed"]["pipeline_status"], "failed")
        self.assertEqual(cohort["indoor_failed_or_unverifiable_count"], 1)
        cohort = inspect_cohort(outputs, build_check=self._fake_build_check)
        self.assertTrue(cohort["automatic_evidence"]["two_distinct_indoor_rgb_complete"])
        self.assertTrue(cohort["automatic_evidence"]["all_indoor_proxy24"])
        self.assertTrue(cohort["automatic_evidence"]["any_indoor_proxy30"])
        self.assertFalse(cohort["automatic_evidence"]["same_build_revision"])
        self.assertFalse(cohort["automatic_evidence"]["real_da3_sam_and_hunyuan_providers"])
        self.assertFalse(cohort["automatic_evidence"]["any_indoor_cuda_proxy_to_v2v"])
        vehicle_image = Path(__file__).resolve().parents[1] / "first_image/input.jpg"
        vehicle_output = self.root / "vehicle-cohort"
        result = run(vehicle_image, self.da3, self.sam, self.hunyuan,
            self.actions, vehicle_output, device="cpu", physics_backend="kinematic",
            proxy_backend="cpu", proxy_width=64, build_runner=self._fake_build,
            build_check=self._fake_build_check)
        self.assertEqual(result["status"], "complete")
        cohort = inspect_cohort(outputs, vehicle_output,
                                build_check=self._fake_build_check)
        self.assertFalse(cohort["automatic_evidence"]["vehicle_package_and_proxy"])


if __name__ == "__main__":
    unittest.main()
