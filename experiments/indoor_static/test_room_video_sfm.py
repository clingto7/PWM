import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.indoor_static.room_video_sfm import select_indices, _verify_images


class SelectionTests(unittest.TestCase):
    def test_stride_five_plus_final_is_exactly_62_for_302(self):
        indices = select_indices(302)
        self.assertEqual(len(indices), 62)
        self.assertEqual(indices[:3], [0, 5, 10])
        self.assertEqual(indices[-2:], [300, 301])

    def test_invalid_selection_parameters_rejected(self):
        with self.assertRaises(ValueError):
            select_indices(1)
        with self.assertRaises(ValueError):
            select_indices(3, 0)


class ImageLineageTests(unittest.TestCase):
    def test_image_record_rejects_source_or_converted_tampering(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = bytes([12, 23, 34])
            Image.frombytes('RGB', (1, 1), raw).save(folder / '00000.png')
            frame = {'tic': 7, 'time_seconds': 0.2, 'file': 'source.ppm',
                     'rgb_sha256': hashlib.sha256(raw).hexdigest()}
            rec = {'file': '00000.png', 'source_index': 0, 'tic': 7,
                   'time_seconds': 0.2, 'source_file': 'source.ppm',
                   'source_rgb_sha256': frame['rgb_sha256'],
                   'converted_sha256': hashlib.sha256((folder / '00000.png').read_bytes()).hexdigest()}
            camera = {'width': 1, 'height': 1}
            _verify_images(folder, [rec], [0], [raw], [frame], camera)
            for field, value in [('tic', 8), ('source_index', 1), ('source_rgb_sha256', 'bad')]:
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'lineage'):
                    _verify_images(folder, [{**rec, field: value}], [0], [raw], [frame], camera)
            (folder / '00000.png').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'inventory|hash'):
                _verify_images(folder, [rec], [0], [raw], [frame], camera)


if __name__ == '__main__':
    unittest.main()
