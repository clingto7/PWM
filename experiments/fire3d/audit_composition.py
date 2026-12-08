"""Check a FIRE3D world GLB against the canonical meshes and their recorded poses."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def audit(appearance):
    summary = json.loads((appearance / "appearance_summary.json").read_text())
    if summary["schema"] != "ff_scene_lc64_appearance_predictions_v1":
        raise ValueError("Unsupported appearance summary")
    world = summary["composed_world_scene"]
    if not world or not world.get("objects"):
        raise ValueError("Missing per-instance world composition records")
    assembled = trimesh.load(appearance / "predicted_textured_world_scene.glb",
                             force="scene", process=False)
    objects = []
    ids = set()
    nodes = set()
    for record in world["objects"]:
        instance = record["instance_id"]
        node = record["node_name"]
        if type(instance) is not int or instance < 0 or instance in ids or node in nodes:
            raise ValueError(f"Invalid or duplicate instance record: {instance}, {node}")
        ids.add(instance)
        nodes.add(node)
        pose, name = assembled.graph[node]
        expected = np.asarray(record["object_to_world"])
        if (expected.shape != (4, 4) or not np.isfinite(expected).all()
                or not np.allclose(pose, expected, atol=1e-6, rtol=1e-6)
                or not np.allclose(expected[3], [0, 0, 0, 1])
                or np.linalg.matrix_rank(expected[:3, :3]) != 3):
            raise ValueError(f"Invalid world transform for {node}")
        # Upstream records absolute paths. Use its relative release layout after transfer.
        local = (appearance / "textured_objects" / f"object_{record['object_position']:04d}"
                 / "canonical.glb")
        canonical = trimesh.load(local, force="mesh", process=False)
        placed = assembled.geometry[name]
        if (len(canonical.vertices) != record["vertices"] or len(canonical.faces) != record["faces"]
                or not len(canonical.faces) or not np.array_equal(canonical.faces, placed.faces)
                or not np.array_equal(canonical.vertices, placed.vertices)
                or not np.isfinite(placed.vertices).all()):
            raise ValueError(f"World GLB geometry differs from canonical mesh for {node}")
        vertices = trimesh.transform_points(placed.vertices, pose)
        objects.append({"instance_id": instance, "node": node,
                        "role": "background" if instance == 0 else "foreground_candidate",
                        "canonical_glb": str(local.relative_to(appearance)),
                        "object_to_world": expected.tolist(),
                        "bounds_world": [vertices.min(0).tolist(), vertices.max(0).tolist()],
                        "vertices": len(placed.vertices), "faces": len(placed.faces)})
    if nodes != set(assembled.graph.nodes_geometry) or len(objects) != world["num_objects"]:
        raise ValueError("Composition records do not account for every geometry node")
    return {"scene_id": summary["scene_id"], "background_present": 0 in ids,
            "foreground_instances": len(ids - {0}), "objects": objects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("appearance", type=Path)
    print(json.dumps(audit(parser.parse_args().appearance), indent=2, allow_nan=False))
