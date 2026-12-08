import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.scene_pipeline.contracts import load_scene_package
from experiments.scene_pipeline.scene_package_builder import _boundary_mesh, check, run


OBJ = "v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n"


class ScenePackageBuilderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.da3 = self.root / "da3"
        self.completion = self.root / "completion"
        self.structural = self.root / "structural"
        for directory in (self.da3, self.completion / "objects", self.structural):
            directory.mkdir(parents=True)
        (self.da3 / "run.json").write_text("{}")
        (self.da3 / "prediction.npz").write_bytes(b"checked prediction fixture")
        (self.completion / "run.json").write_text("{}")
        (self.structural / "surfaces.json").write_text("{}")
        for name in ("floor_observed.obj", "wall_candidate.obj"):
            (self.structural / name).write_text(OBJ)
        (self.completion / "objects/object_000.obj").write_text(
            "v -0.5 -1.7 1.5\nv 0.5 -1.7 1.5\n"
            "v -0.5 -0.7 2.5\nv 0.5 -0.7 2.5\n"
            "f 1 2 3\nf 2 4 3\n")
        (self.completion / "objects/object_000.json").write_text(json.dumps({
            "object_id": "object_000", "proxy": {"center_world_m": [0, -1.2, 2]}}))
        (self.completion / "objects.json").write_text(json.dumps({"objects": [{
            "object_id": "object_000", "record": "objects/object_000.json",
            "mesh": "objects/object_000.obj"}]}))
        self.completed_scene = {"floor": {
            "plane": [0, 1, 0, 1.6], "cell_size_m": .1,
            "observed_cells_xz": [[1, 0], [1, 1]],
            "near_camera_inferred_cells_xz": [[0, 0], [0, 1]],
            "object_occlusion_inferred_cells_xz": [[2, 0]],
        }}
        self.structure = {"schema": "pwm.structural-surfaces.v1", "status": "complete",
                          "observation_sha256": "a" * 64,
                          "surfaces": {"floor": {"mesh": "floor_observed.obj"},
                                       "wall": {"mesh": "wall_candidate.obj"}}}
        self.observation = {"model": {"weight_sha256": "b" * 64}}
        self.prediction = SimpleNamespace(depth=np.ones((1, 4, 4)),
                                          intrinsics=np.array([[[10., 0, 2],
                                                                [0, 10., 2],
                                                                [0, 0, 1.]]]))

    def test_build_relocate_and_load_without_sources(self):
        with patch("experiments.scene_pipeline.scene_package_builder._inputs",
                   return_value=(self.structure, self.completed_scene,
                                 self.observation, self.prediction)):
            run(self.da3, self.completion, self.structural, self.root / "run")
            scene = check(self.root / "run", self.da3, self.completion, self.structural)
        self.assertEqual([item["class"] for item in scene["surfaces"]], ["floor", "floor"])
        self.assertEqual(scene["surface_candidates"][0]["class_guess"], "wall")
        self.assertIsNone(scene["surface_candidates"][0]["collision_mesh"])
        self.assertEqual(scene["objects"][0]["state"], "candidate")
        self.assertNotIn([2, 0], scene["interaction"]["trusted_cells_xz"])
        local_mesh = (self.root / "run/package/meshes/object_000_extent_candidate.obj").read_text()
        coordinates = np.asarray([[float(value) for value in line.split()[1:]]
                                  for line in local_mesh.splitlines() if line.startswith("v ")])
        self.assertTrue(np.allclose((coordinates.min(axis=0) + coordinates.max(axis=0)) / 2, 0))
        self.assertEqual(scene["objects"][0]["mesh_space"], "entity_local")
        shutil.move(self.root / "run/package", self.root / "moved-package")
        for directory in (self.da3, self.completion, self.structural):
            shutil.rmtree(directory)
        self.assertEqual(load_scene_package(self.root / "moved-package")["objects"][0]["id"],
                         "object_000")

    def test_failed_source_is_recorded_and_checked(self):
        with patch("experiments.scene_pipeline.scene_package_builder._inputs",
                   side_effect=ValueError("untrusted structural input")):
            with self.assertRaisesRegex(ValueError, "untrusted structural input"):
                run(self.da3, self.completion, self.structural, self.root / "failed")
        self.assertEqual(check(self.root / "failed", self.da3, self.completion,
                               self.structural)["status"], "failed")
        (self.da3 / "run.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "upstream source changed"):
            check(self.root / "failed", self.da3, self.completion, self.structural)

    def test_failed_package_checker_accepts_missing_object_stage_as_failure(self):
        missing = self.root / "missing-object-stage"
        with patch("experiments.scene_pipeline.scene_package_builder._inputs",
                   side_effect=ValueError("checked completion unavailable")):
            with self.assertRaisesRegex(ValueError, "checked completion unavailable"):
                run(self.da3, self.completion, self.structural, self.root / "failed-object",
                    object_mesh_dir=missing)
        failed = check(self.root / "failed-object", self.da3, self.completion,
                       self.structural, missing)
        self.assertEqual(failed["status"], "failed")

    def test_interaction_boundary_boxes_face_outward(self):
        vertices, faces = _boundary_mesh({(0, 0)}, [0, 1, 0, 1.6], .1)
        self.assertEqual(len(faces), 48)
        for box_index in range(4):
            box_vertices = vertices[box_index * 8:(box_index + 1) * 8]
            center = box_vertices.mean(axis=0)
            for triangle in faces[box_index * 12:(box_index + 1) * 12]:
                points = vertices[triangle]
                normal = np.cross(points[1] - points[0], points[2] - points[0])
                self.assertGreater(np.dot(normal, points.mean(axis=0) - center), 0)

    def test_checked_hunyuan_object_uses_separate_local_meshes(self):
        from experiments.scene_pipeline.contracts import sha256

        object_dir = self.root / "mesh-stage"
        (object_dir / "object_000").mkdir(parents=True)
        (object_dir / "stage.json").write_text("{}")
        (object_dir / "object_000/visual_local.obj").write_text(OBJ)
        (object_dir / "object_000/collision_local.obj").write_text(OBJ)
        report = {"object_id": "object_000", "status": "fit_and_hull_verified",
                  "placement": {"center_world_m": [0, -1.2, 2]},
                  "evaluation": {"fit": {"best": {"silhouette_iou": .92,
                                                   "depth_mae_m": .08,
                                                   "support_gap_m": 0}}},
                  "geometry": {"hull_volume_m3": .2}}
        (object_dir / "object_000/report.json").write_text(json.dumps(report))
        stage = {"source": {"da3_run_sha256": sha256(self.da3 / "run.json"),
                            "completion_run_sha256": sha256(self.completion / "run.json")},
                 "model_implementation": "hunyuan3d-2.1-shape-only",
                 "objects": [{"object_id": "object_000", "report": "object_000/report.json"}]}
        with patch("experiments.scene_pipeline.scene_package_builder._inputs",
                   return_value=(self.structure, self.completed_scene,
                                 self.observation, self.prediction)), \
             patch("experiments.scene_pipeline.object_mesh_stage.check", return_value=stage):
            run(self.da3, self.completion, self.structural, self.root / "fitted",
                object_mesh_dir=object_dir)
            scene = check(self.root / "fitted", self.da3, self.completion,
                          self.structural, object_dir)
        obj = scene["objects"][0]
        self.assertEqual(obj["state"], "verified_movable")
        self.assertEqual(obj["mass_kg"], 36.0)
        self.assertEqual(obj["fit"]["silhouette_iou"], .92)
        self.assertNotEqual(obj["visual_mesh"], obj["collision_mesh"])
        fixture_stage = {**stage, "model_implementation": "injected_provider_fixture"}
        with patch("experiments.scene_pipeline.scene_package_builder._inputs",
                   return_value=(self.structure, self.completed_scene,
                                 self.observation, self.prediction)), \
             patch("experiments.scene_pipeline.object_mesh_stage.check", return_value=fixture_stage):
            run(self.da3, self.completion, self.structural, self.root / "fixture",
                object_mesh_dir=object_dir)
            fixture = check(self.root / "fixture")
        self.assertEqual(fixture["objects"][0]["state"], "candidate")
        self.assertIn("fixture", fixture["objects"][0]["failure_reason"])


if __name__ == "__main__":
    unittest.main()
