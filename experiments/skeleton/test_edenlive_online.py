"""Online condition timing and KV-commit delivery without model weights."""

import sys
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from edenlive_online import (OnlineProxyFeed, ObservableCacheBackend,
                             mark_local_proxy_timeline, validate_frame_count,
                             validate_condition_contract)
from live_session import encode_proxy_video


class FakeRgb:
    is_cuda = True

    def __init__(self, index):
        self.index = index


class FakeVideo:
    is_cuda = True
    device = 'cuda:0'

    def __init__(self, rgb):
        self.rgb = rgb
        self.shape = (1, 3, len(rgb), 2, 2)

    def unsqueeze(self, axis):
        assert axis == 0
        return self


class FakeSession:
    def __init__(self):
        self.controls = []

    def step(self, control):
        index = len(self.controls)
        self.controls.append(control)
        return {'frame': {'rgb': FakeRgb(index)}}


class OnlineFeedTest(unittest.TestCase):
    def test_review_video_uses_model_timeline_fps(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index in range(4):
                (root/f'{index:04d}').mkdir()
                Image.new('RGB', (32, 32), (index * 25, 0, 0)).save(
                    root/f'{index:04d}'/'proxy_rgb.png')
            encode_proxy_video(root, fps=24)
            rate = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams',
                'v:0', '-show_entries', 'stream=r_frame_rate', '-of',
                'default=noprint_wrappers=1:nokey=1', str(root/'proxy.mp4')], text=True)
            self.assertEqual(rate.strip(), '24/1')

    def test_physics_advances_only_to_current_model_chunk(self):
        session = FakeSession()
        fake_torch = types.SimpleNamespace(is_tensor=lambda value: isinstance(value, FakeRgb),
                                           stack=lambda values, dim: FakeVideo(values))
        with patch.dict(sys.modules, {'torch': fake_torch}):
            feed = OnlineProxyFeed(session, ([i, 0, 0] for i in range(25)), 25,
                                   lambda rgb: rgb)
            first = feed.chunk(0, 3)
            self.assertEqual([rgb.index for rgb in first.rgb], [0, 4, 8])
            self.assertEqual(len(session.controls), 9)
            second = feed.chunk(3, 3)
            self.assertEqual([rgb.index for rgb in second.rgb], [12, 16, 20])
            self.assertEqual(len(session.controls), 21)
            third = feed.chunk(6, 1)
            self.assertEqual([rgb.index for rgb in third.rgb], [24])
            self.assertEqual(len(session.controls), 25)
            feed.finish()
            self.assertEqual([span['physics_frames_through'] for span in feed.spans], [8, 20, 24])

    def test_control_stream_cannot_end_before_model_window(self):
        session = FakeSession()
        fake_torch = types.SimpleNamespace(is_tensor=lambda value: True,
                                           stack=lambda values, dim: FakeVideo(values))
        with patch.dict(sys.modules, {'torch': fake_torch}):
            feed = OnlineProxyFeed(session, iter([[0, 0, 0]] * 8), 9, lambda rgb: rgb)
            with self.assertRaisesRegex(ValueError, 'ended before frame 8'):
                feed.chunk(0, 3)

    def test_frame_count_requires_wan_temporal_layout(self):
        self.assertEqual(validate_frame_count(37), 10)
        for invalid in (0, 5, 10, 38):
            with self.assertRaises(ValueError):
                validate_frame_count(invalid)


class CacheObservationTest(unittest.TestCase):
    def test_condition_contract_accepts_injected_cpu_tensor_and_rejects_bad_range(self):
        class FakeTensor:
            ndim = 5
            shape = (1, 3, 2, 4, 5)
            device = 'cpu'
            def __init__(self, lo, hi): self.lo, self.hi = lo, hi
            def detach(self): return self
        fake_torch = types.SimpleNamespace(is_floating_point=lambda _value: True,
            isfinite=lambda _value: types.SimpleNamespace(all=lambda: True),
            aminmax=lambda value: (value.lo, value.hi))
        value = FakeTensor(-1, 1)
        self.assertIs(validate_condition_contract(value, device='cpu', count=2,
            height=4, width=5, torch_module=fake_torch), value)
        with self.assertRaisesRegex(ValueError, 'normalized'):
            validate_condition_contract(FakeTensor(-1.1, 1), device='cpu', count=2,
                height=4, width=5, torch_module=fake_torch)

    def test_chunk_features_keep_global_latent_origin(self):
        data = types.SimpleNamespace(is_cuda=True, shape=(1, 1024, 3, 44, 80))
        payload = types.SimpleNamespace(data=data, metadata={})
        prepared = types.SimpleNamespace(require=lambda name: payload)
        self.assertIs(mark_local_proxy_timeline(prepared, 6, 3), prepared)
        self.assertEqual(payload.metadata['timeline_start'], 6)

    def test_chunk_emits_only_after_clean_kv_commit(self):
        order = []
        backend = types.SimpleNamespace(commit=lambda *args, **kwargs: order.append('commit'))
        recorder = types.SimpleNamespace(frame_seq_length=8,
            committed=lambda latent, frame: order.append(('output', frame)))
        proxy = ObservableCacheBackend(backend, recorder)
        proxy.commit('latent', 't0', 'condition', 'cache', current_start=24)
        self.assertEqual(order, ['commit', ('output', 3)])


if __name__ == '__main__':
    unittest.main()
