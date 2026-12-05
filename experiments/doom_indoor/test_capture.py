"""Public capture and verification contract for issue 31."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("capture.py")


class CaptureContractTest(unittest.TestCase):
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
            for name in ("single", "multi", "video", "held_out"):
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
            self.assertGreater(len(json.loads((a / "observations/video/manifest.json").read_text())["frames"]),
                               len(json.loads((a / "observations/multi/manifest.json").read_text())["frames"]))
            self.assertTrue((a / "diagnostics" / "engine.json").exists())
            engine = json.loads((a / "diagnostics" / "engine.json").read_text())
            survey = engine['routes']['survey']
            self.assertGreater(max(p['x'] for p in survey), 768)  # doorway and bend traversed
            self.assertGreater(max(p['y'] for p in survey), 300)  # reaches second room
            self.assertGreater(max(p['z'] for p in survey), 20)  # jump visibly changes height
            self.assertTrue(any(o['name'] == 'ExplosiveBarrel' for o in survey[-1]['objects']))
            video = a / 'observations/video/rgb.mkv'
            probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=nb_read_frames', '-of', 'default=nokey=1:noprint_wrappers=1',
                                    str(video)], check=True, capture_output=True, text=True)
            self.assertEqual(int(probe.stdout.strip()), len(json.loads((a / 'observations/video/manifest.json').read_text())['frames']))


if __name__ == "__main__":
    unittest.main()
