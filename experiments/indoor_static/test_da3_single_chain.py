"""Synthetic end-to-end contracts for the opt-in DA3 single-image chain."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    from . import da3_observation
    from . import da3_multiview_chain as multi_chain
    from . import da3_single_chain as chain
except ImportError:  # unittest discovery with -s experiments/indoor_static
    import da3_observation
    import da3_multiview_chain as multi_chain
    import da3_single_chain as chain


class Prediction:
    def __init__(self):
        h, w = 256, 320
        fx = fy = 280.0
        cx, cy = w / 2, h / 2
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        yray = -(rows - cy) / fy
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = 1.6 / -yray
        self.depth = np.where((yray < -0.02) & np.isfinite(depth), depth, 8.0)[None].astype(np.float32)
        self.intrinsics = np.array([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], dtype=float)
        self.extrinsics = np.eye(4, dtype=float)[None]
        self.conf = self.processed_images = None
        self.is_metric = 1


class Provider:
    def __init__(self, fail=False):
        self.fail = fail

    def __call__(self, frames, weights, device):
        if self.fail:
            raise RuntimeError("synthetic inference failure")
        return Prediction(), 0.001


class DASingleImageChainTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rgb = self.root / "rgb"
        self.rgb.mkdir()
        frame = self.rgb / "frame.png"
        Image.new("RGB", (32, 32), (20, 30, 40)).save(frame)
        (self.rgb / "manifest.json").write_text(json.dumps({
            "schema": "pwm.rgb-observation.v1",
            "camera": {"format": "RGB24", "width": 32, "height": 32,
                       "fov_degrees": 90, "pose": "unknown"},
            "frames": [{"file": "frame.png", "sha256": da3_observation.sha256(frame)}]}))
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({"actions": [{"move": {"right": 0, "forward": 0},
            "jump": False, "dt_s": 0.1, "look_delta_deg": [0, 0]}]}))
        self.weights = self.root / "weights"
        self.weights.mkdir()
        (self.weights / "model.safetensors").write_bytes(b"synthetic weights")

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_chain_links_all_checked_stages(self):
        output = self.root / "chain"
        result = chain.run(self.rgb, self.actions, self.weights, output, "cpu",
                           observation_provider=Provider())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["stage"], "complete")
        self.assertEqual(result["schema"], chain.SCHEMA)
        self.assertNotIn("mode", result)
        self.assertNotIn("frame_count", result["inputs"])
        report = chain.check(output)
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["checks"]["chain_linkage"])
        self.assertEqual(result["model"]["weight_sha256"], da3_observation.sha256(
            self.weights / "model.safetensors"))
        self.assertEqual(set(result["stages"]), set(chain.STAGES))
        self.assertTrue(all(result["stages"][stage]["checker"] for stage in chain.STAGES))
        self.assertIn("no video-to-video model was run or accepted", result["limitations"])

    def test_inference_failure_is_recorded_and_never_complete(self):
        output = self.root / "failed"
        result = chain.run(self.rgb, self.actions, self.weights, output, "cpu",
                           observation_provider=Provider(fail=True))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["stage"], "observation")
        self.assertEqual(result["stages"]["observation"]["status"], "failed")
        self.assertNotEqual(result["stage"], "complete")
        self.assertTrue(chain.check(output)["passed"], chain.check(output))

    def test_final_chain_checker_failure_cannot_be_marked_complete(self):
        output = self.root / "failed-final-check"
        with patch.object(chain, "check", return_value={"passed": False,
                                                         "checks": {"chain_linkage": False}}):
            result = chain.run(self.rgb, self.actions, self.weights, output, "cpu",
                               observation_provider=Provider())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["stage"], "chain_check")
        self.assertEqual(json.loads((output / "chain.json").read_text())["status"], "failed")

    def test_rejects_multiframe_input_as_input_failure(self):
        frame = self.rgb / "second.png"
        Image.new("RGB", (32, 32)).save(frame)
        manifest_path = self.rgb / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["frames"].append({"file": frame.name, "sha256": da3_observation.sha256(frame)})
        manifest_path.write_text(json.dumps(manifest))
        output = self.root / "multiframe"
        result = chain.run(self.rgb, self.actions, self.weights, output, "cpu",
                           observation_provider=Provider())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["stage"], "input")
        self.assertTrue(chain.check(output)["passed"], chain.check(output))


class MultiPrediction(Prediction):
    def __init__(self):
        super().__init__()
        import math
        angle = math.radians(8)
        pose = np.eye(4, dtype=float)
        pose[:3, :3] = [[math.cos(angle), 0, math.sin(angle)],
                        [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
        pose[0, 3] = 0.18
        self.depth = np.concatenate([self.depth, self.depth], axis=0)
        self.intrinsics = np.concatenate([self.intrinsics, self.intrinsics], axis=0)
        self.extrinsics = np.concatenate([self.extrinsics, pose[None]], axis=0)


class MultiProvider(Provider):
    def __call__(self, frames, weights, device):
        if self.fail:
            raise RuntimeError("synthetic inference failure")
        return MultiPrediction(), 0.001


class DASparseMultiviewChainTest(unittest.TestCase):
    def setUp(self):
        self.multi = multi_chain
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rgb = self.root / "rgb"
        self.rgb.mkdir()
        frames = []
        for name, color in (("a.png", (10, 20, 30)), ("b.png", (40, 50, 60))):
            frame = self.rgb / name
            Image.new("RGB", (32, 32), color).save(frame)
            frames.append({"file": name, "sha256": da3_observation.sha256(frame)})
        (self.rgb / "manifest.json").write_text(json.dumps({
            "schema": "pwm.rgb-observation.v1", "mode": "sparse-multiview",
            "camera": {"format": "RGB24", "width": 32, "height": 32,
                       "fov_degrees": 90, "pose": "per-frame DA3"},
            "frames": frames}))
        self.actions = self.root / "actions.json"
        self.actions.write_text(json.dumps({"actions": [{"move": {"right": 0, "forward": 0},
            "jump": False, "dt_s": 0.1, "look_delta_deg": [0, 0]}]}))
        self.weights = self.root / "weights"
        self.weights.mkdir()
        (self.weights / "model.safetensors").write_bytes(b"synthetic weights")

    def tearDown(self):
        self.temp.cleanup()

    def test_sparse_multiview_shared_frame_lineage_and_tamper(self):
        output = self.root / "multi-chain"
        result = self.multi.run(self.rgb, self.actions, self.weights, output, "cpu",
                                observation_provider=MultiProvider())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["schema"], self.multi.SCHEMA)
        self.assertEqual(result["mode"], "sparse-multiview")
        self.assertTrue(self.multi.check(output)["passed"])
        obs = json.loads((output / "observation/run.json").read_text())
        self.assertEqual([f["file"] for f in obs["input"]["frames"]], ["a.png", "b.png"])
        matrices = np.load(output / "observation/prediction.npz")["extrinsics"]
        self.assertFalse(np.allclose(matrices[0], matrices[1]))
        chain_path = output / "chain.json"
        chain = json.loads(chain_path.read_text())
        chain["inputs"]["frames"].reverse()
        chain_path.write_text(json.dumps(chain, indent=2, sort_keys=True) + "\n")
        report = self.multi.check(output)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["chain_linkage"])

    def test_sparse_multiview_requires_declared_mode_and_two_frames(self):
        manifest_path = self.rgb / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.pop("mode")
        manifest_path.write_text(json.dumps(manifest))
        output = self.root / "bad-mode"
        result = self.multi.run(self.rgb, self.actions, self.weights, output, "cpu",
                                observation_provider=MultiProvider())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["stage"], "input")
        self.assertTrue(self.multi.check(output)["passed"])

        manifest["mode"] = "sparse-multiview"
        manifest["frames"] = manifest["frames"][:1]
        manifest_path.write_text(json.dumps(manifest))
        one_frame = self.root / "one-frame"
        result = self.multi.run(self.rgb, self.actions, self.weights, one_frame, "cpu",
                                observation_provider=MultiProvider())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"]["stage"], "input")
        self.assertIn("2..12", result["failure"]["reason"])
        self.assertTrue(self.multi.check(one_frame)["passed"])


if __name__ == "__main__":
    unittest.main()
