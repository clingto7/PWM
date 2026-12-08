import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.scene_pipeline import single_scene_chain as chain
from experiments.scene_pipeline.contracts import sha256


class SingleSceneChainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rgb = self.root / "rgb"
        self.rgb.mkdir()
        self.image = self.rgb / "image.png"
        Image.new("RGB", (32, 32), (20, 30, 40)).save(self.image)
        (self.rgb / "manifest.json").write_text(json.dumps({
            "schema": "pwm.rgb-observation.v1",
            "camera": {"format": "RGB24", "width": 32, "height": 32,
                       "fov_degrees": 90, "pose": "unknown"},
            "frames": [{"file": self.image.name, "sha256": sha256(self.image)}],
        }))
        self.da3 = self.root / "da3_weights"
        self.sam = self.root / "sam_weights"
        self.hunyuan = self.root / "hunyuan_weights"
        self.da3.mkdir()
        self.sam.mkdir()
        self.hunyuan.mkdir()
        (self.da3 / "model.safetensors").write_bytes(b"DA3")
        (self.sam / "model.safetensors").write_bytes(b"SAM")

    def _stages(self, fail=None):
        def write_record(name):
            def call(*args, **kwargs):
                if name == fail:
                    raise ValueError(f"{name} source rejected")
                output = (args[1] if name == "observation" else
                          args[2] if name == "completion" else
                          args[-1])
                path = Path(output) / chain.RECORDS[name]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"objects": [], "failed_object_count": 0})
                                if name == "objects" else name)
            return call

        return [patch.object(chain.da3_observation, "run", write_record("observation")),
                patch.object(chain.da3_single_completion, "run", write_record("completion")),
                patch.object(chain.structural_surfaces, "run_checked_completion", write_record("structure")),
                patch.object(chain.object_mesh_stage, "run", write_record("objects")),
                patch.object(chain.scene_package_builder, "run", write_record("scene_package"))]

    def _proposal(self, image, weights, output, device):
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, masks=np.ones((1, 32, 32), dtype=bool),
                            scores=np.array([.95]))

    def test_same_entrypoint_checks_stages_and_detects_changed_package(self):
        patches = self._stages()
        with patch.object(chain, "_stage_check"), patch.object(
                chain.scene_package_builder, "check", return_value={
                    "observation_sha256": sha256(self.image)}):
            for item in patches:
                item.start()
            self.addCleanup(lambda: [item.stop() for item in patches])
            out = self.root / "out"
            result = chain.run(self.rgb, self.da3, self.sam, self.hunyuan, out, "cpu",
                               proposal_provider=self._proposal)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["observation_implementation"], "da3_nested_local")
            self.assertEqual(chain.check(out)["completed_stages"], list(chain.STAGES))
            manifest = json.loads((out / "chain.json").read_text())
            manifest["observation_implementation"] = "injected_typo"
            (out / "chain.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "unknown observation implementation"):
                chain.check(out)
            manifest["observation_implementation"] = "da3_nested_local"
            manifest["object_outcomes"]["failed"] = 1
            (out / "chain.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "object failure or verification count differs"):
                chain.check(out)
            manifest["object_outcomes"]["failed"] = 0
            (out / "chain.json").write_text(json.dumps(manifest))
            (self.sam / "model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SAM weight file changed"):
                chain.check(out)
            (self.sam / "model.safetensors").write_bytes(b"SAM")
            (out / "scene_package/package/manifest.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "inventory differs"):
                chain.check(out)

    def test_failure_keeps_prefix_and_reason(self):
        patches = self._stages(fail="structure")
        with patch.object(chain, "_stage_check"):
            for item in patches:
                item.start()
            self.addCleanup(lambda: [item.stop() for item in patches])
            out = self.root / "failed"
            result = chain.run(self.rgb, self.da3, self.sam, self.hunyuan, out, "cpu",
                               proposal_provider=self._proposal)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["current_stage"], "structure")
            self.assertIn("source rejected", result["failure"]["reason"])
            self.assertEqual(chain.check(out)["completed_stages"],
                             ["observation", "proposals", "completion"])

    def test_injected_observation_provider_is_recorded(self):
        patches = self._stages()
        with patch.object(chain, "_stage_check"), patch.object(
                chain.scene_package_builder, "check", return_value={
                    "observation_sha256": sha256(self.image)}):
            for item in patches:
                item.start()
            self.addCleanup(lambda: [item.stop() for item in patches])
            out = self.root / "injected"
            result = chain.run(self.rgb, self.da3, self.sam, self.hunyuan, out, "cpu",
                               observation_provider=object(), proposal_provider=self._proposal)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["observation_implementation"], "injected_provider")
            self.assertEqual(chain.check(out)["status"], "complete")

    def test_proposal_pixels_and_weight_lineage(self):
        proposal = self.root / "proposals.npz"
        self._proposal(self.image, self.sam, proposal, "cpu")
        chain._check_proposals(proposal, self.image)
        np.savez_compressed(proposal, masks=np.ones((1, 31, 32), dtype=bool),
                            scores=np.array([.95]))
        with self.assertRaisesRegex(ValueError, "differ from RGB"):
            chain._check_proposals(proposal, self.image)


if __name__ == "__main__":
    unittest.main()
