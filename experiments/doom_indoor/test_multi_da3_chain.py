"""Synthetic end-to-end contracts for the #31 Doom multi DA3 adapter."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("doom_multi_da3_chain", HERE / "multi_da3_chain.py")
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class Prediction:
    def __init__(self, count):
        h, w = 256, 320
        fx = fy = 280.0
        cx, cy = w / 2, h / 2
        _, rows = np.meshgrid(np.arange(w), np.arange(h))
        yray = -(rows - cy) / fy
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = 1.6 / -yray
        depth = np.where((yray < -0.02) & np.isfinite(depth), depth, 8.0)[None].astype(np.float32)
        self.depth = np.repeat(depth, count, axis=0)
        self.intrinsics = np.repeat(np.array([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]]), count, axis=0)
        poses = []
        for i in range(count):
            angle = math.radians(i * 3)
            pose = np.eye(4)
            pose[:3, :3] = [[math.cos(angle), 0, math.sin(angle)],
                            [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
            pose[0, 3] = i * 0.15
            poses.append(pose)
        self.extrinsics = np.asarray(poses)
        self.conf = self.processed_images = None
        self.is_metric = 1


class Provider:
    def __call__(self, frames, weights, device):
        return Prediction(len(frames)), 0.001


class DoomMultiDa3Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "multi"
        self.source.mkdir()
        self.frames = []
        self.rgb_payloads = []
        header = b"P6\n320 240\n255\n"
        for i in range(8):
            rgb = bytes(((x + i * 17) % 256 for x in range(320 * 240 * 3)))
            payload = header + rgb
            name = f"{i:04d}.ppm"
            (self.source / name).write_bytes(payload)
            self.rgb_payloads.append(rgb)
            tic = 100 + i * 19
            self.frames.append({"file": name, "sha256": hashlib.sha256(payload).hexdigest(),
                                "tic": tic, "time_seconds": tic / 35})
        self.source_manifest = {"schema": "pwm.rgb-observation.v1", "scene_version": "fixture-sha",
            "route": "survey", "seed": 31030,
            "camera": {"width": 320, "height": 240, "format": "RGB24",
                       "fov_degrees": 90, "pose": "unknown"},
            "actions": [{"button": "FORWARD", "tics": 1}], "frames": self.frames, "video": None}
        (self.source / "manifest.json").write_text(json.dumps(self.source_manifest))
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({"actions": [{"move": {"right": 0, "forward": 0},
            "jump": False, "dt_s": 0.1, "look_delta_deg": [0, 0]}]}))
        self.weights = self.root / "weights"
        self.weights.mkdir()
        (self.weights / "model.safetensors").write_bytes(b"synthetic weights")

    def tearDown(self):
        self.temp.cleanup()

    def test_adapter_runs_multiview_chain_preserving_source_ppm_bytes_and_lineage(self):
        output = self.root / "output"
        result = adapter.run(self.source, self.actions, self.weights, output, "cpu",
                             observation_provider=Provider())
        self.assertEqual(result["status"], "complete")
        converted = json.loads((output / "adapted_rgb/manifest.json").read_text())
        self.assertEqual(converted["mode"], "sparse-multiview")
        self.assertEqual(converted["camera"], self.source_manifest["camera"])
        self.assertEqual(converted["frames"], self.frames)
        self.assertNotEqual(hashlib.sha256((self.source / "manifest.json").read_bytes()).hexdigest(),
                            hashlib.sha256((output / "adapted_rgb/manifest.json").read_bytes()).hexdigest())
        for frame in self.frames:
            self.assertEqual((self.source / frame["file"]).read_bytes(),
                             (output / "adapted_rgb" / frame["file"]).read_bytes())
        chain_doc = json.loads((output / "da3_chain/chain.json").read_text())
        self.assertEqual(chain_doc["mode"], "sparse-multiview")
        self.assertEqual(chain_doc["inputs"]["frame_count"], 8)
        report = adapter.check(output)
        self.assertTrue(report["passed"], report)

        ppm = output / "adapted_rgb/0000.ppm"
        payload = bytearray(ppm.read_bytes()); payload[-1] ^= 0xFF; ppm.write_bytes(payload)
        self.assertFalse(adapter.check(output)["passed"])

    def test_rejects_bad_source_hash_and_nonempty_output(self):
        tampered = self.source / "0000.ppm"
        tampered.write_bytes(tampered.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            adapter.run(self.source, self.actions, self.weights, self.root / "bad", "cpu",
                        observation_provider=Provider())
        tampered.write_bytes(b"restore")
        output = self.root / "occupied"; output.mkdir(); marker = output / "keep"; marker.write_text("x")
        with self.assertRaisesRegex(ValueError, "must be empty"):
            adapter.run(self.source, self.actions, self.weights, output, "cpu",
                        observation_provider=Provider())
        self.assertEqual(marker.read_text(), "x")

    def test_outer_adapter_check_failure_changes_completed_chain_to_failed(self):
        output = self.root / "outer-check-failure"
        with patch.object(adapter, "check", return_value={"passed": False,
                "checks": {"synthetic_rejection": False}}) as check:
            result = adapter.run(self.source, self.actions, self.weights, output, "cpu",
                                 observation_provider=Provider())
        self.assertEqual(check.call_count, 1)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"], {"stage": "adapter_check",
                         "checks": {"synthetic_rejection": False}})
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        report = adapter.check(output)
        self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
