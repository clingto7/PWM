"""CPU-only contract tests for the first-person online model adapter."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import edenlive_online as online
from test_controller import scene_data


class ImageTensor:
    def __init__(self, image):
        self.image = image


class Video:
    def __init__(self, values):
        self.values = values
    def unsqueeze(self, axis):
        assert axis == 0
        return self


class Ops:
    @staticmethod
    def to_tensor(image):
        return ImageTensor(image)

    @staticmethod
    def stack(values, dim):
        assert dim == 1
        return Video(values)


class OnlineAdapterTests(unittest.TestCase):
    def setup_files(self, root):
        scene, actions = root / 'scene.json', root / 'actions.json'
        scene.write_text(json.dumps(scene_data()))
        actions.write_text(json.dumps({'initial_position_m': [0, 0, 1], 'actions': [
            {'move': {'forward': 1}, 'dt_s': .1},
            {'move': {'right': .2}, 'dt_s': .1},
            {'move': {'forward': 1}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1},
            {'move': {}, 'dt_s': .1}]}))
        return scene, actions

    def test_model_requests_drive_incremental_proxy_and_correspondence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root / 'out'
            seen = []
            def model(feed):
                seen.append(feed.chunk(0, 3))
                self.assertEqual(len(feed.events), 9)
                self.assertEqual(feed.chunk(3, 1).values[0].image.size, (48, 36))
                self.assertEqual(len(feed.events), 13)
                final = output / 'model' / 'final.mp4'
                final.parent.mkdir()
                final.write_bytes(b'fake generated model video')
                return final
            ledger = online.run_online(scene, actions, output, model,
                resize_rgb=lambda image: image.resize((48, 36)), tensor_ops=Ops)
            self.assertEqual(ledger['status'], 'complete')
            self.assertEqual(ledger['spans'][0]['source_frame_indices'], [0, 4, 8])
            self.assertEqual(len(list((output / 'proxy').glob('*.png'))), 13)
            steps = [json.loads(line) for line in (output / 'steps.jsonl').read_text().splitlines()]
            self.assertEqual([x['index'] for x in steps], list(range(13)))
            self.assertEqual(seen[0].values[0].image.size, (48, 36))
            self.assertTrue(all('physics_wall_s' in x and 'proxy_sha256' in x for x in steps))
            self.assertTrue((output / ledger['proxy_review_video']).is_file())
            self.assertTrue(ledger['model_output_sha256'])

    def test_model_exception_persists_failure_stage_and_partial_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root); output = root / 'out'
            def fail(feed):
                feed.chunk(0, 1)
                raise RuntimeError('fake model failure')
            with self.assertRaisesRegex(RuntimeError, 'fake model failure'):
                online.run_online(scene, actions, output, fail,
                    resize_rgb=lambda image: image.resize((48, 36)), tensor_ops=Ops)
            ledger = json.loads((output / 'action_timeline.json').read_text())
            self.assertEqual(ledger['status'], 'failed')
            self.assertEqual(ledger['failure_stage'], 'model_chunks')
            self.assertEqual(len(list((output / 'proxy').glob('*.png'))), 1)

    def test_concrete_runner_entrypoint_returns_video_artifact(self):
        class FakeRunner:
            resize_proxy_cuda = staticmethod(lambda image: image.resize((32, 24)))
            def run_with_feed(self, first_frame, output, config, feed, *, frames, prompt):
                assert frames == 13
                assert prompt == 'indoor'
                first_chunk = feed.chunk(0, 3)
                assert first_chunk.values[0].image.size == (32, 24)
                target = Path(output) / 'model' / 'final.mp4'
                target.parent.mkdir(parents=True)
                target.write_bytes(b'fake generated video')
                return target

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, actions = self.setup_files(root)
            first = root / 'first.png'; first.write_bytes(b'fake first frame')
            config = root / 'config.yaml'; config.write_text('fake: config')
            output = root / 'out'
            fake = FakeRunner()
            with patch.object(online, 'load_runner', return_value=fake), \
                 patch.dict(sys.modules, {'yaml': types.SimpleNamespace(
                     safe_load=lambda _text: {'inference': {}, 'model': {}})}):
                ledger = online.run_edenlive(scene, actions, first, output, config,
                                              prompt='indoor', runner=fake,
                                              tensor_ops=Ops)
            self.assertEqual(ledger['status'], 'complete')
            self.assertTrue((output / 'model' / 'final.mp4').is_file())
            self.assertEqual(Path(ledger['model_result']), output.resolve() / 'model' / 'final.mp4')


if __name__ == '__main__':
    unittest.main()
