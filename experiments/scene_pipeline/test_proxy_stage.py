import json
import os
import shutil
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from experiments.scene_pipeline.contracts import create_scene_package, record_stage
from experiments.scene_pipeline.package_physics import KinematicWorld, run as run_physics
from experiments.scene_pipeline.proxy_geometry import CpuProxyScene, ProxyScene, _near_clipped, read_obj
from experiments.scene_pipeline.proxy_stage import _check_video_pixels, _encode, check, run, sample_steps
from experiments.scene_pipeline.test_contracts import scene


class PackageProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        floor = self.root / "floor.obj"
        floor.write_text("v -2 0 1\nv 2 0 1\nv 2 0 5\nv -2 0 5\nf 1 2 3 4\n")
        object_mesh = self.root / "object.obj"
        object_mesh.write_text("v -0.5 -0.5 0\nv 0.5 -0.5 0\nv 0.5 0.5 0\nv -0.5 0.5 0\nf 1 2 3 4\n")
        wall = self.root / "wall.obj"
        wall.write_text("v -2 0 5\nv 2 0 5\nv 2 3 5\nv -2 3 5\nf 1 2 3 4\n")
        sources = {f"meshes/{name}.obj": mesh for name, mesh in {
            "boundary": floor, "unknown": floor,
            "floor_visual": floor, "floor_collision": floor,
            "object_visual": object_mesh, "object_collision": object_mesh,
            "wall_candidate": wall}.items()}
        value = scene()
        value["initial_player"].update({"eye_offset_m": .7, "radius_m": .25,
                                         "height_m": 1.8})
        value["interaction"].update({"cell_size_m": .1,
            "trusted_cells_xz": [[x, z] for x in range(-20, 21)
                                 for z in range(-20, 51)]})
        value["surface_candidates"] = [{
            "id": "wall-0", "class_guess": "wall", "classification_status": "candidate",
            "fixed": False, "visual_mesh": "meshes/wall_candidate.obj",
            "collision_mesh": None, "category_color_rgb": [165, 105, 75],
            "evidence": [{"kind": "observed", "mesh": "meshes/wall_candidate.obj",
                          "observation_sha256": "a" * 64}]}]
        self.package = self.root / "package"
        create_scene_package(self.package, value, sources)
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({"schema": "pwm.semantic-actions.v1",
            "actions": [{"ticks": 120, "forward": 0, "turn_deg_s": 0}]}))
        self.physics = self.root / "physics"
        result = run_physics(self.package, self.actions, self.physics,
                             backend_factory=KinematicWorld)
        self.assertEqual(result["status"], "complete")

    def test_quad_obj_and_cpu_proxy_palette(self):
        mesh = self.root / "quad.obj"
        mesh.write_text("v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nf -4 -3 -2 -1\n")
        vertices, faces = read_obj(mesh)
        self.assertEqual(vertices.shape, (4, 3))
        self.assertEqual(faces.tolist(), [[0, 1, 2], [0, 2, 3]])
        renderer = CpuProxyScene(self.package, width=64)
        state = json.loads((self.physics / "trajectory.json").read_text())["initial"]
        rgb, depth, ids = renderer.frame(state)
        self.assertEqual(rgb.shape, (48, 64, 3))
        self.assertIn(0, ids)
        self.assertIn(1, ids)
        self.assertIn(2, ids)
        self.assertIn(3, ids)
        self.assertTrue(np.array_equal(rgb, renderer.geometry.palette[ids]))
        self.assertTrue(np.array_equal(depth == 0, ids == 0))
        clipped = _near_clipped(np.asarray([[-1., 0, .01], [1., 0, 1.],
                                             [0., 1, 1.]]), .05)
        self.assertEqual(len(clipped), 2)
        self.assertTrue(all(np.all(triangle[:, 2] >= .05) for triangle in clipped))

    def test_legacy_candidate_inherits_same_class_color(self):
        value = json.loads((self.package / "scene.json").read_text())
        value["surface_candidates"][0].pop("category_color_rgb")
        value["surfaces"].append({"id": "wall-fixed", "class": "wall", "fixed": True,
            "visual_mesh": "meshes/wall_candidate.obj",
            "collision_mesh": "meshes/floor_collision.obj",
            "category_color_rgb": [90, 150, 200],
            "evidence": [{"kind": "observed", "mesh": "meshes/wall_candidate.obj",
                          "observation_sha256": "a" * 64}]})
        manifest = json.loads((self.package / "manifest.json").read_text())
        sources = {name: self.package / name for name in manifest["assets"]}
        custom = self.root / "custom-package"
        create_scene_package(custom, value, sources)
        colors = {item["entity_id"]: item["color_rgb"] for item in ProxyScene(
            custom, width=64).entities}
        self.assertEqual(colors["wall-0"], colors["wall-fixed"])

    def test_24_and_30_fps_frames_check_read_only(self):
        for fps, frames in ((24, 25), (30, 31)):
            output = self.root / f"proxy-{fps}"
            ledger = run(self.package, self.physics, output, fps=fps, width=64,
                         backend="cpu")
            self.assertEqual(ledger["status"], "complete")
            self.assertEqual(len(ledger["frames"]), frames)
            before = {p.relative_to(output).as_posix(): p.read_bytes()
                      for p in output.rglob("*") if p.is_file()}
            self.assertEqual(check(output)["frames"], frames)
            after = {p.relative_to(output).as_posix(): p.read_bytes()
                     for p in output.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            self.assertTrue((output / "rgb.mp4").is_file())
        self.assertEqual(sample_steps(120, 24)[-1], 120)
        self.assertEqual(sample_steps(120, 30)[-1], 120)

    def test_checker_catches_modified_frame_and_package_relocation(self):
        output = self.root / "proxy"
        self.assertEqual(run(self.package, self.physics, output, fps=24,
                             width=64, backend="cpu")["status"], "complete")
        relocated = self.root / "relocated-package"
        shutil.move(self.package, relocated)
        self.assertEqual(check(output, relocated, self.physics)["status"], "complete")
        frame = output / "rgb/000000.png"
        frame.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            check(output, relocated, self.physics)

    def test_unavailable_cuda_keeps_a_checkable_failed_stage(self):
        import torch
        if torch.cuda.is_available():
            self.skipTest("CUDA is available")
        output = self.root / "failed-proxy"
        failure = run(self.package, self.physics, output, width=64)
        self.assertEqual(failure["status"], "failed")
        self.assertIn("CUDA device", failure["reason"])
        self.assertEqual(check(output)["status"], "failed")

    def test_checker_decodes_video_even_after_rehash(self):
        output = self.root / "video-check"
        self.assertEqual(run(self.package, self.physics, output, fps=24,
                             width=64, backend="cpu")["status"], "complete")
        result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=red:s=64x48:r=24", "-frames:v", "25",
            "-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24", "-y",
            str(output / "rgb.mp4")], capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        stage = json.loads((output / "stages/proxy.json").read_text())
        record_stage(output, "proxy", ["source.json"], list(stage["outputs"]),
                     implementation=stage["implementation"], version=stage["version"],
                     parameters=stage["parameters"], timing_s=stage["timing_s"])
        with self.assertRaisesRegex(ValueError, "video pixel mismatch"):
            check(output)

    def test_video_pixel_check_accepts_ffmpeg_without_sync_flags(self):
        frames = self.root / "frames"
        frames.mkdir()
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[:, :16] = [220, 50, 30]
        rgb[:, 16:] = [100, 200, 40]
        for index in range(2):
            Image.fromarray(rgb).save(frames / f"{index:06d}.png")
        ffmpeg = shutil.which("ffmpeg")
        wrapper_dir = self.root / "legacy-bin"
        wrapper_dir.mkdir()
        wrapper = wrapper_dir / "ffmpeg"
        wrapper.write_text("#!/bin/sh\n"
            "for arg in \"$@\"; do\n"
            "  [ \"$arg\" = '-fps_mode' ] && exit 97\n"
            "  [ \"$arg\" = '-vsync' ] && exit 97\n"
            "done\n"
            f"exec {shlex.quote(ffmpeg)} \"$@\"\n")
        wrapper.chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{wrapper_dir}:{os.environ['PATH']}"}):
            video = self.root / "legacy.mp4"
            _encode(frames, 24, video)
            _check_video_pixels(video, frames, 32, 32, 2)


if __name__ == "__main__":
    unittest.main()
