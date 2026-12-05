"""FFV1 package to shared DA3 multiview chain adapter contracts."""
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("video_da3_chain", HERE / "video_da3_chain.py")
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class Prediction:
    def __init__(self, count):
        h, w = 256, 320
        fx = fy = 280.0
        cx, cy = w / 2, h / 2
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        yray = -(rows - cy) / fy
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = 1.6 / -yray
        depth = np.where((yray < -0.02) & np.isfinite(depth), depth, 8.0)[None].astype(np.float32)
        intrinsics = np.array([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], dtype=float)
        poses = []
        for index in range(count):
            angle = math.radians(index * 3.0)
            pose = np.eye(4)
            pose[:3, :3] = [[math.cos(angle), 0, math.sin(angle)],
                            [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
            pose[0, 3] = index * 0.15
            poses.append(pose)
        self.depth = np.repeat(depth, count, axis=0)
        self.intrinsics = np.repeat(intrinsics, count, axis=0)
        self.extrinsics = np.asarray(poses)
        self.conf = self.processed_images = None
        self.is_metric = 1


class Provider:
    def __init__(self, fail=False):
        self.fail = fail

    def __call__(self, frames, weights, device):
        if self.fail:
            raise RuntimeError("synthetic inference failure")
        return Prediction(len(frames)), 0.001


class VideoDa3ChainTest(unittest.TestCase):
    def setUp(self):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg and ffprobe are required for verified FFV1 fixtures")
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.observations = self.root / "observations"
        self.observations.mkdir()
        self.frames = []
        for index, color in enumerate(((20, 40, 60), (90, 110, 130), (170, 80, 40))):
            path = self.observations / f"{index:04d}.ppm"
            Image.new("RGB", (64, 48), color).save(path)
            self.frames.append({"file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "tic": 70 + index, "time_seconds": (70 + index) / 35})
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "35", "-i",
            str(self.observations / "%04d.ppm"), "-c:v", "ffv1", "-level", "3",
            str(self.observations / "rgb.mkv")], check=True)
        self.source_manifest = {"schema": "pwm.rgb-observation.v1", "scene_version": "fixture",
            "route": "survey", "seed": 7, "camera": {"format": "RGB24", "width": 64,
                "height": 48, "fov_degrees": 90, "pose": "per-frame"},
            "frames": self.frames, "actions": [],
            "video": {"file": "rgb.mkv", "codec": "ffv1", "fps": 35}}
        (self.observations / "manifest.json").write_text(json.dumps(self.source_manifest))
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({"actions": [{"move": {"right": 0, "forward": 0},
            "jump": False, "dt_s": 0.1, "look_delta_deg": [0, 0]}]}))
        self.weights = self.root / "weights"
        self.weights.mkdir()
        (self.weights / "model.safetensors").write_bytes(b"synthetic weights")

    def tearDown(self):
        self.temp.cleanup()

    def test_verified_video_runs_shared_multiview_chain_and_checks_lineage(self):
        output = self.root / "output"
        result = adapter.run(self.observations, self.actions, self.weights, output, "cpu",
                             observation_provider=Provider())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["selection"]["source_indices"], [0, 1, 2])
        chain = json.loads((output / "da3_chain" / "chain.json").read_text())
        self.assertEqual(chain["schema"], "pwm.da3-sparse-multiview-chain.v1")
        self.assertEqual(chain["mode"], "sparse-multiview")
        self.assertEqual(chain["inputs"]["frame_count"], 3)
        selected = json.loads((output / "selected_rgb" / "manifest.json").read_text())
        self.assertEqual(selected["mode"], "sparse-multiview")
        self.assertEqual([f["tic"] for f in selected["frames"]], [70, 71, 72])
        self.assertEqual([f["source_index"] for f in selected["frames"]], [0, 1, 2])
        self.assertEqual(result["chronology_contract"],
            "source video frame chronology is independent of semantic replay actions")
        self.assertTrue(adapter.check(output)["passed"], adapter.check(output))

    def test_inference_failure_is_recorded_and_checker_rejects_tamper(self):
        output = self.root / "failure"
        result = adapter.run(self.observations, self.actions, self.weights, output, "cpu",
                             observation_provider=Provider(fail=True))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(json.loads((output / "da3_chain" / "chain.json").read_text())[
            "failure"]["stage"], "observation")
        self.assertFalse(adapter.check(output)["passed"])

        # A completed run is required for a positive lineage check.
        complete = self.root / "complete"
        adapter.run(self.observations, self.actions, self.weights, complete, "cpu",
                    observation_provider=Provider())
        self.assertTrue(adapter.check(complete)["passed"])
        ppm = complete / "selected_rgb" / "00000.ppm"
        payload = bytearray(ppm.read_bytes())
        payload[-3:] = b"\x00\xff\x00"
        ppm.write_bytes(payload)
        self.assertFalse(adapter.check(complete)["checks"]["output_hashes"])
        self.assertFalse(adapter.check(complete)["checks"]["selected_decoded_rgb"])

    def test_final_video_adapter_check_failure_cannot_be_complete(self):
        output = self.root / "failed-adapter-check"
        with patch.object(adapter, "check", return_value={"passed": False,
                                                          "checks": {"source_video_package": False}}):
            result = adapter.run(self.observations, self.actions, self.weights, output,
                                 "cpu", observation_provider=Provider())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["stage"], "adapter_check")
        self.assertFalse(adapter.check(output)["passed"])

    def test_source_video_change_invalidates_end_to_end_lineage(self):
        output = self.root / "changed-source"
        adapter.run(self.observations, self.actions, self.weights, output, "cpu",
                    observation_provider=Provider())
        with (self.observations / "rgb.mkv").open("ab") as stream:
            stream.write(b"tamper")
        report = adapter.check(output)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["source_video_package"])


if __name__ == "__main__":
    unittest.main()
