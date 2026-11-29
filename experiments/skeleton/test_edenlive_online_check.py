"""Artifact audit catches the short/fast playback mismatch from the pilot."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from edenlive_online_check import check


def make_video(path, frames, fps, size):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi',
        '-i', f'color=c=red:s={size}:r={fps}', '-frames:v', str(frames),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OnlineOutputCheckTest(unittest.TestCase):
    def test_checks_chunk_coverage_and_proxy_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ('live', 'model/chunks', 'model/conditions'):
                (root/directory).mkdir(parents=True)
            proxy = root/'live/proxy.mp4'
            final = root/'model/final.mp4'
            chunk = root/'model/chunks/0000.mp4'
            preview = root/'model/conditions/0000.mp4'
            make_video(proxy, 9, 24, '504x280')
            make_video(final, 9, 24, '1280x704')
            make_video(chunk, 9, 24, '1280x704')
            make_video(preview, 3, 6, '1280x704')
            (root/'live/session.json').write_text(json.dumps({
                'renderer': 'gpu_raster', 'steps_per_control': 10, 'inputs_unchanged': True}))
            (root/'live/steps.jsonl').write_text(''.join(json.dumps({'index': i}) + '\n'
                for i in range(9)))
            event = {'latent_start': 0, 'latent_count': 3, 'decoded_frame_start': 0,
                     'decoded_frame_end_exclusive': 9, 'video': 'chunks/0000.mp4',
                     'sha256': sha(chunk)}
            span = {'latent_start': 0, 'latent_count': 3,
                    'source_frame_indices': [0, 4, 8], 'physics_frames_through': 8,
                    'condition_device': 'cuda:0', 'condition_preview': 'model/conditions/0000.mp4',
                    'condition_preview_sha256': sha(preview)}
            (root/'model/chunks.jsonl').write_text(json.dumps(event) + '\n')
            (root/'timeline.json').write_text(json.dumps({'frames': 9, 'fps': 24,
                'physics_hz': 240, 'physics_steps_per_frame': 10,
                'condition_stride_frames': 4, 'latent_frames': 3,
                'proxy_size_wh': [504, 280], 'spans': [span]}))
            (root/'result.json').write_text(json.dumps({'timeline': 'timeline.json',
                'effective_num_frames': 9, 'proxy_review_video': 'live/proxy.mp4',
                'model_output': 'model/final.mp4', 'model_output_sha256': sha(final),
                'chunks': [event]}))
            self.assertEqual(check(root)['frames'], 9)
            make_video(proxy, 9, 30, '504x280')
            with self.assertRaisesRegex(ValueError, 'wrong frame count or FPS'):
                check(root)


if __name__ == '__main__':
    unittest.main()
