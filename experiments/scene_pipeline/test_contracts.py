import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.scene_pipeline.contracts import (
    SCENE_SCHEMA, check_stage, create_scene_package, load_scene_package, record_stage,
)


def scene():
    observation_hash = "a" * 64
    return {
        "schema": SCENE_SCHEMA,
        "observation_sha256": observation_hash,
        "coordinates": {"x": "right", "y": "up", "z": "forward", "unit": "meter"},
        "camera": {"position_m": [0, 1.6, 0], "orientation_xyzw": [0, 0, 0, 1],
                   "intrinsics_fx_fy_cx_cy": [300, 300, 160, 120],
                   "image_size_wh": [320, 240]},
        "initial_player": {"position_m": [0, 0.9, 0], "orientation_xyzw": [0, 0, 0, 1]},
        "interaction": {"boundary_mesh": "meshes/boundary.obj",
                        "unknown_region_mesh": "meshes/unknown.obj",
                        "unknown_color_rgb": [10, 10, 18]},
        "surfaces": [{"id": "floor-0", "class": "floor", "fixed": True,
                      "visual_mesh": "meshes/floor_visual.obj",
                      "collision_mesh": "meshes/floor_collision.obj",
                      "category_color_rgb": [75, 120, 80],
                      "evidence": [{"kind": "observed", "mesh": "meshes/floor_visual.obj",
                                    "observation_sha256": observation_hash}]}],
        "objects": [{"id": "object-0", "class": "object", "state": "candidate",
                     "fit_verified": False, "position_m": [0, 0.5, 2],
                     "orientation_xyzw": [0, 0, 0, 1],
                     "visual_mesh": "meshes/object_visual.obj",
                     "collision_mesh": "meshes/object_collision.obj",
                     "mesh_space": "entity_local",
                     "category_color_rgb": [160, 40, 35],
                     "evidence": [{"kind": "inferred", "mesh": "meshes/object_visual.obj",
                                   "observation_sha256": observation_hash,
                                   "method": "bounded extent prior"}]}],
    }


class ScenePackageContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = {}
        for name in ("boundary", "unknown", "floor_visual", "floor_collision",
                     "object_visual", "object_collision"):
            path = self.root / f"source_{name}.obj"
            path.write_text("v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n")
            self.sources[f"meshes/{name}.obj"] = path

    def test_package_survives_relocation_without_source_files(self):
        package = self.root / "package"
        create_scene_package(package, scene(), self.sources)
        shutil.move(package, self.root / "moved")
        for source in self.sources.values():
            source.unlink()
        loaded = load_scene_package(self.root / "moved")
        self.assertEqual(loaded["objects"][0]["id"], "object-0")

    def test_hash_and_inventory_reject_modified_assets(self):
        package = self.root / "package"
        create_scene_package(package, scene(), self.sources)
        (package / "meshes/floor_visual.obj").write_text("changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_scene_package(package)

    def test_candidate_cannot_be_relabelled_verified_without_fit(self):
        value = scene()
        value["objects"][0]["state"] = "verified_movable"
        with self.assertRaisesRegex(ValueError, "verified fit"):
            create_scene_package(self.root / "package", value, self.sources)

    def test_failed_candidate_is_preserved_without_meshes(self):
        value = scene()
        value["objects"][0].update({"visual_mesh": None, "collision_mesh": None,
                                     "evidence": [], "failure_reason": "mesh generation failed"})
        create_scene_package(self.root / "package", value, self.sources)
        self.assertEqual(load_scene_package(self.root / "package")["objects"][0]["failure_reason"],
                         "mesh generation failed")

    def test_fixed_object_requires_geometry(self):
        value = scene()
        value["objects"][0].update({"state": "fixed", "visual_mesh": None,
                                     "collision_mesh": None, "evidence": []})
        with self.assertRaisesRegex(ValueError, "fixed object requires"):
            create_scene_package(self.root / "package", value, self.sources)

    def test_proxy_colors_must_distinguish_entities(self):
        value = scene()
        value["objects"][0]["category_color_rgb"] = value["surfaces"][0]["category_color_rgb"]
        with self.assertRaisesRegex(ValueError, "colors must distinguish"):
            create_scene_package(self.root / "package", value, self.sources)

    def test_unverified_wall_is_kept_out_of_fixed_surfaces(self):
        value = scene()
        value["surface_candidates"] = [{
            "id": "wall-candidate-0", "class_guess": "wall",
            "classification_status": "candidate", "fixed": False,
            "visual_mesh": "meshes/wall_candidate.obj", "collision_mesh": None,
            "evidence": [{"kind": "observed", "mesh": "meshes/wall_candidate.obj",
                          "observation_sha256": "a" * 64}],
        }]
        wall = self.root / "source_wall_candidate.obj"
        wall.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        self.sources["meshes/wall_candidate.obj"] = wall
        create_scene_package(self.root / "package", value, self.sources)
        loaded = load_scene_package(self.root / "package")
        self.assertEqual(len(loaded["surfaces"]), 1)
        self.assertIsNone(loaded["surface_candidates"][0]["collision_mesh"])

    def test_invalid_source_leaves_output_available_for_retry(self):
        missing = dict(self.sources)
        missing["meshes/object_collision.obj"] = self.root / "absent.obj"
        with self.assertRaisesRegex(ValueError, "missing or symlinked"):
            create_scene_package(self.root / "package", scene(), missing)
        self.assertFalse((self.root / "package").exists())

    def test_copy_failure_leaves_output_available_for_retry(self):
        from unittest.mock import patch
        import shutil as shutil_module

        original = shutil_module.copyfile
        calls = 0

        def fail_second(source, target):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated copy failure")
            return original(source, target)

        with patch("experiments.scene_pipeline.contracts.shutil.copyfile", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "simulated copy failure"):
                create_scene_package(self.root / "package", scene(), self.sources)
        self.assertFalse((self.root / "package").exists())

    def test_stage_records_failure_and_detects_changed_input(self):
        run = self.root / "run"
        run.mkdir()
        (run / "image.png").write_bytes(b"input")
        record_stage(run, "reconstruction", ["image.png"], [],
                     implementation="fixture", version="1", parameters={},
                     timing_s={"model": 0.1, "write": 0.0},
                     status="failed", failure="insufficient floor evidence")
        self.assertEqual(check_stage(run, "reconstruction")["status"], "failed")
        (run / "image.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            check_stage(run, "reconstruction")

    def test_stage_rejects_escape_path(self):
        run = self.root / "run"
        run.mkdir()
        (self.root / "outside").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "escapes package"):
            record_stage(run, "observation", ["../outside"], ["../outside"],
                         implementation="fixture", version="1", parameters={},
                         timing_s={"total": 0})


if __name__ == "__main__":
    unittest.main()
