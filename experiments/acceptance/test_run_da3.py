import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.acceptance import run_da3


class RouteRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rgb = self.root / "rgb"
        self.rgb.mkdir()
        (self.rgb / "frame.png").write_bytes(b"rgb")
        self.actions = self.root / "actions.json"
        self.actions.write_text('{"actions": []}')
        self.weights = self.root / "weights"
        self.weights.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_runs_chain_then_read_only_acceptance_and_records_hashes(self):
        output = self.root / "out"
        calls = []

        def fake_chain(rgb, actions, weights, dest, device, **kwargs):
            calls.append((rgb, actions, weights, device))
            for name in ("scene", "replay", "proxy"):
                folder = dest / name
                folder.mkdir(parents=True)
                (folder / "artifact.json").write_text("{}")
            nested = dest / "observation"
            nested.mkdir()
            (nested / "manifest.json").write_text('{"nested":true}')
            chain = {"status": "complete", "revision": run_da3._revision(), "inputs": {
                "rgb_directory": str(rgb), "actions_path": str(actions),
                "actions_sha256": run_da3.sha(actions), "weights_path": str(weights)}}
            (dest / "chain.json").write_text(json.dumps(chain))
            return {"status": "complete"}

        with patch.object(run_da3.da3_single_chain, "run", fake_chain), \
             patch.object(run_da3.da3_single_chain, "check", return_value={"passed": True, "checks": {"lineage": True}}) as check, \
             patch.object(run_da3.da3, "evaluate", return_value={"valid": True, "observations": {}}) as accept:
            result = run_da3.run("single", self.rgb, self.actions, self.weights, output, "cpu")

        self.assertEqual("complete", result["status"])
        self.assertEqual("complete", result["stages"]["da3_chain"]["status"])
        self.assertEqual(1, len(calls))
        check.assert_called_once()
        self.assertEqual("complete", result["stages"]["chain_check"]["status"])
        accept.assert_called_once()
        self.assertTrue(result["outputs"])
        self.assertIn("chain/observation/manifest.json", result["outputs"])
        self.assertEqual(json.loads((output / "manifest.json").read_text()), result)
        with patch.object(run_da3.da3_single_chain, "check", return_value={"passed": True, "checks": {"lineage": True}}), \
             patch.object(run_da3.da3, "evaluate", return_value={"valid": True, "observations": {}}):
            report = run_da3.check(output)
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["checks"]["input_binding"])

    def test_check_detects_nested_artifact_tampering(self):
        output = self.root / "out"

        def fake_chain(rgb, actions, weights, dest, device, **kwargs):
            for name in ("scene", "replay", "proxy"):
                folder = dest / name
                folder.mkdir(parents=True)
                (folder / "artifact.json").write_text("{}")
            nested = dest / "observation"
            nested.mkdir()
            (nested / "manifest.json").write_text('{"nested":true}')
            (dest / "chain.json").write_text('{"status":"complete"}')
            return {"status": "complete"}

        with patch.object(run_da3.da3_single_chain, "run", fake_chain), \
             patch.object(run_da3.da3_single_chain, "check", return_value={"passed": True}), \
             patch.object(run_da3.da3, "evaluate", return_value={"valid": True}):
            run_da3.run("single", self.rgb, self.actions, self.weights, output)
            (output / "chain" / "observation" / "manifest.json").write_text('{"nested":false}')
            report = run_da3.check(output)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["output_inventory"])

    def test_check_detects_actions_hash_change(self):
        output = self.root / "out"

        def fake_chain(rgb, actions, weights, dest, device, **kwargs):
            for name in ("scene", "replay", "proxy"):
                folder = dest / name
                folder.mkdir(parents=True)
                (folder / "artifact.json").write_text("{}")
            (dest / "chain.json").write_text('{"status":"complete"}')
            return {"status": "complete"}

        with patch.object(run_da3.da3_single_chain, "run", fake_chain), \
             patch.object(run_da3.da3_single_chain, "check", return_value={"passed": True}), \
             patch.object(run_da3.da3, "evaluate", return_value={"valid": True}):
            run_da3.run("single", self.rgb, self.actions, self.weights, output)
            self.actions.write_text('{"actions": [1]}')
            report = run_da3.check(output)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["input_actions"])

    def test_failed_chain_skips_acceptance(self):
        output = self.root / "out"
        with patch.object(run_da3.da3_single_chain, "run", return_value={"status": "failed", "failure": {"stage": "observation"}}), \
             patch.object(run_da3.da3, "evaluate") as accept:
            result = run_da3.run("single", self.rgb, self.actions, self.weights, output)
        self.assertEqual("failed", result["status"])
        self.assertEqual("da3_chain", result["failure"]["stage"])
        accept.assert_not_called()

    def test_route_checker_rejection_skips_acceptance(self):
        output = self.root / "out"

        def fake_chain(rgb, actions, weights, dest, device, **kwargs):
            for name in ("scene", "replay", "proxy"):
                folder = dest / name
                folder.mkdir(parents=True)
                (folder / "artifact.json").write_text("{}")
            (dest / "chain.json").write_text('{"status":"complete"}')
            return {"status": "complete"}

        rejected = {"passed": False, "checks": {"video_lineage": False}}
        with patch.object(run_da3.da3_single_chain, "run", fake_chain), \
             patch.object(run_da3.da3_single_chain, "check", return_value=rejected), \
             patch.object(run_da3.da3, "evaluate") as accept:
            result = run_da3.run("single", self.rgb, self.actions, self.weights, output)
        self.assertEqual("failed", result["status"])
        self.assertEqual("chain_check", result["failure"]["stage"])
        self.assertEqual("failed", result["stages"]["chain_check"]["status"])
        self.assertEqual(rejected, result["stages"]["chain_check"]["result"])
        accept.assert_not_called()

    def test_video_route_binds_lineage_record_not_hash_manifest(self):
        output = self.root / "video-out"
        def fake_video(_rgb, actions, _weights, dest, _device, **_kwargs):
            for name in ("scene", "replay", "proxy"):
                (dest / "da3_chain" / name).mkdir(parents=True)
            lineage = {"status": "complete", "source": {
                "observation_directory": str(self.rgb.resolve())},
                "semantic_actions": {"file": str(actions.resolve()),
                                     "sha256": run_da3.sha(actions)}}
            (dest / "lineage.json").write_text(json.dumps(lineage))
            (dest / "manifest.json").write_text('{"status":"complete"}')
            return lineage
        with patch.object(run_da3.video_da3_chain, "run", fake_video), \
             patch.object(run_da3.video_da3_chain, "check", return_value={"passed": True}), \
             patch.object(run_da3.da3, "evaluate", return_value={"valid": True}):
            result = run_da3.run("video", self.rgb, self.actions, self.weights, output, "cpu")
            audit = run_da3.check(output)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["stages"]["da3_chain"]["record"], "chain/lineage.json")
        self.assertTrue(audit["passed"], audit)

    def test_object_evidence_requires_pair_and_multiview_route(self):
        with self.assertRaises(ValueError):
            run_da3.run("single", self.rgb, self.actions, self.weights, self.root / "out",
                        object_replay=self.root / "replay")

    def test_multi_object_route_requires_explicit_sam2_weights(self):
        output = self.root / "multi-out"
        with self.assertRaisesRegex(ValueError, "--sam2-weights"):
            run_da3.run("multi", self.rgb, self.actions, self.weights, output, "cpu")
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
