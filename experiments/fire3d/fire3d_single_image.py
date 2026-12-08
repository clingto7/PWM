"""Write an organized camera-relative Z-up point map for the indoor pilot."""
import json
import shutil


def write_scene(output, scene_id, rgb, w, h, points, intrinsics):
    if w % 32 or h % 32 or points.shape != (h // 2, w // 2, 3):
        raise ValueError("Expected the uncropped indoor pilot camera and half-size point map")
    scene = output / "data" / scene_id
    scene.mkdir(parents=True)
    shutil.copyfile(rgb, scene / "rgb.jpeg")
    with (scene / "aligned_pcd.ply").open("wb") as f:
        header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {points.shape[0] * points.shape[1]}\n"
                  "property float x\nproperty float y\nproperty float z\nend_header\n")
        f.write(header.encode("ascii"))
        f.write(points.astype("<f4").tobytes())
    camera = {"frame": {"eye": [0, 0, 0], "lookat": [0, 1, 0], "up": [0, 0, 1]},
              "forward": [0, 1, 0], "K": intrinsics,
              "width": w, "height": h, "crop_left": 0, "crop_top": 0, "source_size": [h, w]}
    (scene / "camera.json").write_text(json.dumps({"schema": "fire3d_single_image_camera_v1",
        "scene_id": scene_id, "native": camera, "reconstruction": camera}, indent=2))
