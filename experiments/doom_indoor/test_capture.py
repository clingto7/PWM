"""Public capture and verification contract for issue 31."""

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("capture.py")


def mean_red_green(ppm, y0, y1):
    """Measure warm ceiling/floor in a central image patch of an RGB capture."""
    pixels = ppm.split(b'\n', 3)[3]
    differences = []
    for y in range(y0, y1, 5):
        for x in range(100, 220, 5):
            offset = 3 * (y * 320 + x)
            differences.append(pixels[offset] - pixels[offset + 1])
    return sum(differences) / len(differences)


def rgb_bytes(folder, frame):
    return (folder / frame['file']).read_bytes().split(b'\n', 3)[3]


class CaptureContractTest(unittest.TestCase):
    def test_optional_loop_revisits_doorway_and_preserves_held_out(self):
        with tempfile.TemporaryDirectory() as root:
            baseline, looped, shifted, shortened = (Path(root) / name for name in
                                                     ('baseline', 'looped', 'shifted', 'shortened'))
            for mode, output in [('capture', baseline), ('capture-loop-dev', looped),
                                 ('capture-loop-dev-v6', shifted),
                                 ('capture-loop-dev-v7', shortened)]:
                subprocess.run([sys.executable, str(SCRIPT), mode, str(output)], check=True)
                subprocess.run([sys.executable, str(SCRIPT), 'check', str(output)], check=True)
            for name in ('single', 'multi', 'video', 'room_video', 'held_out',
                         'object_multi', 'object_video'):
                left = baseline / 'observations' / name
                manifest = json.loads((left / 'manifest.json').read_text())
                for other in (looped, shifted, shortened):
                    right = other / 'observations' / name
                    self.assertEqual((left / 'manifest.json').read_bytes(),
                                     (right / 'manifest.json').read_bytes())
                    self.assertTrue(all((left / f['file']).read_bytes() ==
                                        (right / f['file']).read_bytes() for f in manifest['frames']))
            package = looped / 'observations' / 'loop_dev'
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(manifest['route'], 'loop_dev')
            self.assertEqual(manifest['video']['frame_count'], len(manifest['frames']))
            self.assertGreater(len(manifest['frames']), 500)
            self.assertEqual(manifest['camera']['pose'], 'unknown')
            route = json.loads((looped / 'diagnostics' / 'engine.json').read_text())['routes']['loop_dev']
            crossings = sum((a['camera_x'] - 384) * (b['camera_x'] - 384) < 0
                            for a, b in zip(route, route[1:]))
            self.assertEqual(crossings, 3)
            revisits = sum(
                math.hypot(route[i]['camera_x'] - route[j]['camera_x'],
                           route[i]['camera_y'] - route[j]['camera_y']) < 25
                and abs((route[i]['camera_angle'] - route[j]['camera_angle'] + 180) % 360 - 180) < 5
                for i in range(94, 197, 5) for j in range(406, len(route), 5))
            self.assertGreaterEqual(revisits, 15)
            shifted_package = shifted / 'observations' / 'loop_dev_v6'
            shifted_manifest = json.loads((shifted_package / 'manifest.json').read_text())
            self.assertEqual(shifted_manifest['route'], 'loop_dev_v6')
            self.assertEqual(shifted_manifest['video']['frame_count'], 519)
            self.assertEqual(len(shifted_manifest['frames']), 519)
            shifted_route = json.loads((shifted / 'diagnostics' / 'engine.json').read_text())['routes']['loop_dev_v6']
            shifted_crossings = sum((a['camera_x'] - 384) * (b['camera_x'] - 384) < 0
                                    for a, b in zip(shifted_route, shifted_route[1:]))
            self.assertEqual(shifted_crossings, 3)
            shortened_package = shortened / 'observations' / 'loop_dev_v7'
            shortened_manifest = json.loads((shortened_package / 'manifest.json').read_text())
            self.assertEqual(shortened_manifest['route'], 'loop_dev_v7')
            self.assertEqual(shortened_manifest['video']['frame_count'], 489)
            self.assertEqual(len(shortened_manifest['frames']), 489)
            shortened_route = json.loads((shortened / 'diagnostics' / 'engine.json').read_text())['routes']['loop_dev_v7']
            shortened_crossings = sum((a['camera_x'] - 384) * (b['camera_x'] - 384) < 0
                                      for a, b in zip(shortened_route, shortened_route[1:]))
            self.assertEqual(shortened_crossings, 3)
            shortened_revisits = sum(
                math.hypot(shortened_route[i]['camera_x'] - shortened_route[j]['camera_x'],
                           shortened_route[i]['camera_y'] - shortened_route[j]['camera_y']) < 25
                and abs((shortened_route[i]['camera_angle'] - shortened_route[j]['camera_angle']
                         + 180) % 360 - 180) < 5
                for i in range(94, 197, 5) for j in range(408, len(shortened_route), 5))
            self.assertGreaterEqual(shortened_revisits, 15)

    def test_capture_rejects_nonempty_output_without_changing_it(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            output.mkdir()
            marker = output / "existing.ppm"
            marker.write_bytes(b"preserve this file")
            result = subprocess.run([sys.executable, str(SCRIPT), "capture", str(output)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("nonempty", result.stderr)
            self.assertEqual(list(output.iterdir()), [marker])
            self.assertEqual(marker.read_bytes(), b"preserve this file")

    def test_check_accepts_legacy_capture_without_room_video(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            subprocess.run([sys.executable, str(SCRIPT), "capture", str(output)], check=True)
            room_video = output / "observations" / "room_video"
            self.assertTrue(room_video.is_dir())
            shutil.rmtree(room_video)
            subprocess.run([sys.executable, str(SCRIPT), "check", str(output)], check=True)

    def test_packages_are_repeatable_and_diagnostics_are_isolated(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            for dest in (a, b):
                subprocess.run([sys.executable, str(SCRIPT), "capture", str(dest)], check=True)
                subprocess.run([sys.executable, str(SCRIPT), "check", str(dest)], check=True)
            rerun = subprocess.run([sys.executable, str(SCRIPT), "capture", str(a)],
                                   capture_output=True, text=True)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertIn("nonempty", rerun.stderr)
            for name in ("single", "multi", "video", "room_video", "held_out", "object_multi", "object_video"):
                ma = json.loads((a / "observations" / name / "manifest.json").read_text())
                mb = json.loads((b / "observations" / name / "manifest.json").read_text())
                self.assertEqual(ma, mb)
                self.assertEqual(ma["frames"], mb["frames"])
                self.assertTrue(all((a / "observations" / name / f["file"]).read_bytes() ==
                                    (b / "observations" / name / f["file"]).read_bytes()
                                    for f in ma["frames"]))
                self.assertFalse(any(key in ma for key in ("depth", "map", "engine_state", "position")))
                self.assertGreater(len({f['sha256'] for f in ma['frames']}), 1 if name != 'single' else 0)
            self.assertEqual(len(json.loads((a / "observations/single/manifest.json").read_text())["frames"]), 1)
            single = json.loads((a / "observations/single/manifest.json").read_text())["frames"][0]
            self.assertEqual(single["tic"], 225)
            video_frames = json.loads((a / "observations/video/manifest.json").read_text())["frames"]
            self.assertEqual(len(video_frames), 122)
            video_manifest = json.loads((a / "observations/video/manifest.json").read_text())
            self.assertEqual(video_manifest["video"], {"file": "rgb.mkv", "codec": "ffv1", "fps": 35})
            room_video_manifest = json.loads((a / "observations/room_video/manifest.json").read_text())
            room_video_frames = room_video_manifest["frames"]
            self.assertEqual(room_video_manifest["route"], "survey")
            self.assertEqual(room_video_manifest["video"],
                             {"file": "rgb.mkv", "codec": "ffv1", "fps": 35, "frame_count": 302})
            self.assertEqual(len(room_video_frames), 302)  # initial frame plus 301 route tics
            self.assertEqual([frame['tic'] for frame in room_video_frames], list(range(1, 303)))
            self.assertEqual([frame['file'] for frame in room_video_frames],
                             [f'{index:04d}.ppm' for index in range(302)])
            object_multi = json.loads((a / "observations/object_multi/manifest.json").read_text())
            self.assertEqual(object_multi['mode'], 'sparse-multiview')
            self.assertEqual(object_multi['route'], 'object_survey')
            self.assertEqual(len(object_multi['frames']), 12)
            self.assertEqual([frame['tic'] for frame in object_multi['frames']],
                             sorted(frame['tic'] for frame in object_multi['frames']))
            self.assertEqual(object_multi['frames'][0]['tic'], 211)
            object_video = json.loads((a / "observations/object_video/manifest.json").read_text())
            self.assertEqual(object_video['route'], 'object_survey')
            self.assertEqual(object_video['video']['codec'], 'ffv1')
            self.assertEqual(object_video['video'], {"file": "rgb.mkv", "codec": "ffv1", "fps": 35})
            self.assertEqual(object_video['frames'][0]['tic'], 211)
            self.assertEqual(object_video['frames'][-1]['tic'], object_multi['frames'][-1]['tic'])
            self.assertEqual([frame['file'] for frame in video_frames],
                             [f'{index:04d}.ppm' for index in range(180, 302)])
            self.assertEqual([frame['tic'] for frame in video_frames],
                             list(range(video_frames[0]['tic'], video_frames[0]['tic'] + 122)))
            multi = json.loads((a / 'observations/multi/manifest.json').read_text())['frames']
            close_pairs = [(first, second) for i, first in enumerate(multi)
                           for second in multi[i + 1:]
                           if 0 < second['tic'] - first['tic'] <= 10]
            spread_pairs = []
            for first, second in close_pairs:
                if not spread_pairs or first['tic'] - spread_pairs[-1][0]['tic'] >= 80:
                    spread_pairs.append((first, second))
            self.assertGreaterEqual(len(spread_pairs), 3)  # overlapping views at three route waypoints
            for first, second in spread_pairs:
                folder = a / 'observations/multi'
                left, right = rgb_bytes(folder, first), rgb_bytes(folder, second)
                self.assertEqual(len(left), len(right))
                mean_change = sum(abs(x - y) for x, y in zip(left, right)) / len(left)
                self.assertGreater(mean_change, 2)  # actual view change, not duplicate frames
                self.assertLess(mean_change, 35)  # substantial RGB overlap remains
            self.assertTrue((a / "diagnostics" / "engine.json").exists())
            engine = json.loads((a / "diagnostics" / "engine.json").read_text())
            self.assertEqual(engine['evaluation_geometry']['doorway'],
                             {'x': 384, 'y_min': 128, 'y_max': 256})
            self.assertEqual(engine['evaluation_geometry']['fixed_column'],
                             {'x': 210, 'y': 180})
            survey = engine['routes']['survey']
            self.assertGreater(max(p['x'] for p in survey), 768)  # doorway and bend traversed
            self.assertGreater(max(p['y'] for p in survey), 300)  # reaches second room
            self.assertGreater(max(p['z'] for p in survey), 20)  # jump visibly changes height
            self.assertTrue(all(p['view_height'] > 0 for p in survey))
            self.assertTrue(all('camera_x' in p and 'camera_y' in p and 'camera_z' in p
                                for p in engine['routes']['held_out']))
            self.assertTrue(any(o['name'] == 'ExplosiveBarrel' for o in survey[-1]['objects']))
            # The first camera should see a room through the internal sector
            # seams. An opaque midtexture there leaves the center of the image
            # looking like wall from ceiling to floor despite valid movement.
            single_rgb = (a / 'observations/single' / single['file']).read_bytes()
            self.assertGreater(mean_red_green(single_rgb, 0, 35), 12)
            self.assertGreater(mean_red_green(single_rgb, 205, 240), 12)
            video = a / 'observations/video/rgb.mkv'
            probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=nb_read_frames', '-of', 'default=nokey=1:noprint_wrappers=1',
                                    str(video)], check=True, capture_output=True, text=True)
            self.assertEqual(int(probe.stdout.strip()), len(video_frames))
            room_video = a / "observations/room_video/rgb.mkv"
            probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=nb_read_frames', '-of', 'default=nokey=1:noprint_wrappers=1',
                                    str(room_video)], check=True, capture_output=True, text=True)
            self.assertEqual(int(probe.stdout.strip()), len(room_video_frames))


if __name__ == "__main__":
    unittest.main()
