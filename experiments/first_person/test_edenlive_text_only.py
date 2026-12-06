import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from edenlive_text_only import prepare


class TextOnlyPreparationTest(unittest.TestCase):
    def test_writes_proxy_and_text_without_image_condition(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            proxy = root / 'proxy.mp4'
            proxy.write_bytes(b'proxy')
            base = root / 'base.yaml'
            base.write_text(yaml.safe_dump({'model': {'adapter': 'wan22_diffusers'},
                'runtime': {'kv_cache': {'context': {'rope_mode': 'fixed_window'}}},
                'data': {'dataset': {'name': 'recording_manifest'}},
                'inference': {'strategy': 'chunk_causal', 'chunk_size': 3,
                    'pack_first_frame': True, 'use_image_condition': True}}))
            output = root / 'prepared'
            with patch('edenlive_text_only.video_profile', return_value=(640, 360, 24, 157)):
                prepare(proxy, base, 'A grey room with a red box.', output,
                        Path('/assigned/text-only'))
            config = yaml.safe_load((output / 'config.yaml').read_text())
            dataset = config['data']['dataset']
            self.assertEqual(dataset['name'], 'manifest')
            self.assertEqual(dataset['params']['path'], '/assigned/text-only/manifest.csv')
            self.assertEqual(dataset['params']['columns']['proxy_video']['params']['num_frames'], 40)
            self.assertEqual(set(dataset['params']['columns']), {'proxy_video', 'text'})
            self.assertFalse(config['inference']['pack_first_frame'])
            self.assertFalse(config['inference']['use_image_condition'])
            self.assertEqual(config['runtime']['kv_cache']['context']['rope_mode'], 'absolute')
            self.assertEqual(config['inference']['num_frames'], 157)
            with (output / 'manifest.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(set(row), {'id', 'proxy_video', 'text'})
            self.assertEqual(row['text'], 'A grey room with a red box.')
            self.assertIsNone(json.loads((output / 'lineage.json').read_text())['image_condition'])

    def test_rejects_nonmatching_temporal_contract(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            proxy = root / 'proxy.mp4'
            proxy.write_bytes(b'proxy')
            base = root / 'base.yaml'
            base.write_text('model: {}\n')
            with patch('edenlive_text_only.video_profile', return_value=(640, 360, 24, 156)):
                with self.assertRaisesRegex(ValueError, '4n\\+1'):
                    prepare(proxy, base, 'room', root / 'output')


if __name__ == '__main__':
    unittest.main()
