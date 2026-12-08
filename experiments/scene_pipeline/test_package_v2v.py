import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.scene_pipeline.contracts import create_scene_package
from experiments.scene_pipeline.package_physics import KinematicWorld, run as run_physics
from experiments.scene_pipeline.package_v2v import check, run
from experiments.scene_pipeline.proxy_stage import run as run_proxy
from experiments.scene_pipeline.test_contracts import scene


class FakeCudaOps:
    @staticmethod
    def is_cuda(tensor):
        return torch.is_tensor(tensor)

    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def stack(tensors):
        return torch.stack(tensors, dim=1).unsqueeze(0)


class FakeRenderer:
    def __init__(self, _package, *, width):
        self.geometry = type("Geometry", (), {"width": width, "height": width * 3 // 4})()

    def frame(self, state):
        height, width = self.geometry.height, self.geometry.width
        rgb = torch.zeros((height, width, 3), dtype=torch.uint8)
        rgb[..., 0] = round(state["player_position_m"][2] * 10)
        return rgb, torch.ones((height, width)), torch.ones((height, width), dtype=torch.int64)


class FakeRunner:
    @staticmethod
    def run_with_feed(_first, output, _config, feed, *, frames, prompt):
        assert frames == 25 and prompt == "test"
        for start, count in ((0, 3), (3, 3), (6, 1)):
            condition = feed.chunk(start, count)
            assert condition.shape == (1, 3, count, 48, 64)
        feed.finish()
        video = output / "model/final.mp4"
        video.parent.mkdir(parents=True)
        result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=1280x704:r=24", "-frames:v", "25",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(video)],
            capture_output=True, check=False)
        assert result.returncode == 0, result.stderr
        (output / "timeline.json").write_text(json.dumps({
            "schema": 1, "frames": frames, "fps": 24, "video_write_s": .01}))
        return video


class PackageV2VTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        mesh = self.root / "mesh.obj"
        mesh.write_text("v -1 0 1\nv 1 0 1\nv 0 0 3\nf 1 2 3\n")
        object_mesh = self.root / "object.obj"
        object_mesh.write_text("v -.1 0 -.1\nv .1 0 -.1\nv 0 .1 .1\nf 1 2 3\n")
        sources = {f"meshes/{name}.obj": (
            object_mesh if name.startswith("object") else mesh) for name in (
            "boundary", "unknown", "floor_visual", "floor_collision",
            "object_visual", "object_collision")}
        self.first = self.root / "first.png"
        self.first.write_bytes(b"fixture first image")
        image_hash = hashlib.sha256(self.first.read_bytes()).hexdigest()
        value = scene()
        value["observation_sha256"] = image_hash
        for entity in (*value["surfaces"], *value["objects"]):
            for evidence in entity["evidence"]:
                evidence["observation_sha256"] = image_hash
        value["initial_player"].update({"eye_offset_m": .7, "radius_m": .25,
                                         "height_m": 1.8})
        value["interaction"].update({"cell_size_m": .1,
            "trusted_cells_xz": [[x, z] for x in range(-20, 21)
                                 for z in range(-20, 41)]})
        self.package = self.root / "package"
        create_scene_package(self.package, value, sources)
        actions = self.root / "actions.json"
        actions.write_text(json.dumps({"schema": "pwm.semantic-actions.v1",
            "actions": [{"ticks": 120, "forward": 0, "turn_deg_s": 0}]}))
        self.physics = self.root / "physics"
        self.assertEqual(run_physics(self.package, actions, self.physics,
                         backend_factory=KinematicWorld)["status"], "complete")
        self.proxy = self.root / "proxy"
        proxy_result = run_proxy(self.package, self.physics, self.proxy, fps=24,
                                 width=64, backend="cpu")
        self.assertEqual(proxy_result["status"], "complete", proxy_result)
        self.config = self.root / "config.yaml"
        self.config.write_text("model: {}\ninference: {}\n")

    def _run(self, output):
        return run(self.package, self.physics, self.proxy, self.first, self.config, output,
                   width=64, prompt="test", runner=FakeRunner,
                   renderer_factory=FakeRenderer,
                   resize_rgb=lambda rgb: rgb.permute(2, 0, 1).float() / 127.5 - 1,
                   ops=FakeCudaOps())

    def test_lazy_cuda_tensor_feed_and_read_only_check(self):
        output = self.root / "v2v"
        ledger = self._run(output)
        self.assertEqual(ledger["status"], "complete")
        self.assertEqual(len(ledger["events"]), 25)
        self.assertEqual(len(ledger["spans"]), 3)
        self.assertEqual([n for span in ledger["spans"]
                          for n in span["source_frame_indices"]], list(range(0, 25, 4)))
        before = {p.relative_to(output).as_posix(): p.read_bytes()
                  for p in output.rglob("*") if p.is_file()}
        self.assertEqual(check(output)["frames"], 25)
        after = {p.relative_to(output).as_posix(): p.read_bytes()
                 for p in output.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.first.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "first_frame_sha256"):
            check(output)

    def test_failed_model_stage_is_preserved(self):
        class BrokenRunner:
            @staticmethod
            def run_with_feed(_first, _output, _config, feed, *, frames, prompt):
                feed.chunk(0, 1)
                raise RuntimeError("model unavailable")

        output = self.root / "failed"
        failure = run(self.package, self.physics, self.proxy, self.first, self.config, output,
                      width=64, runner=BrokenRunner,
                      renderer_factory=FakeRenderer,
                      resize_rgb=lambda rgb: rgb.permute(2, 0, 1).float(),
                      ops=FakeCudaOps())
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["stage"], "model")
        self.assertEqual(len(failure["events"]), 1)
        self.assertEqual(check(output)["status"], "failed")

    def test_wrong_first_frame_is_a_checkable_input_failure(self):
        self.first.write_bytes(b"another image")
        output = self.root / "wrong-input"
        failure = self._run(output)
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["stage"], "inputs")
        self.assertIn("differs from package", failure["reason"])
        self.assertEqual(check(output)["status"], "failed")

    def test_model_symlink_failure_is_preserved_without_following_link(self):
        class SymlinkRunner:
            @staticmethod
            def run_with_feed(_first, output, _config, feed, *, frames, prompt):
                output.mkdir(parents=True)
                (output / "outside").symlink_to(self.first)
                feed.chunk(0, 1)
                raise RuntimeError("model stopped")

        output = self.root / "symlink-failure"
        failure = run(self.package, self.physics, self.proxy, self.first, self.config,
                      output, width=64, runner=SymlinkRunner,
                      renderer_factory=FakeRenderer,
                      resize_rgb=lambda rgb: rgb.permute(2, 0, 1).float(),
                      ops=FakeCudaOps())
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["removed_unsafe_symlinks"], ["edenlive/outside"])
        self.assertEqual(check(output)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
