"""Run one continuous Bullet -> CUDA raster -> EdenLive 5B rollout.

The model receives live CUDA RGB tensors, never a proxy MP4. A finite frame
limit bounds one session, while controls may arrive on stdin as the model runs.
Each committed AR chunk is decoded and written before the next physics chunk.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

# The existing A800 EdenLive environment has the model stack but not Bullet or
# trimesh. Append the already-installed PWM environment after it, so the model
# keeps its verified diffusers/transformers versions without installing either.
physics_packages = os.environ.get('PWM_PHYSICS_SITE_PACKAGES')
if physics_packages:
    if not Path(physics_packages).is_dir():
        raise FileNotFoundError(physics_packages)
    sys.path.append(physics_packages)

from edenlive_infer import ensure_torchvision_compat
from live_session import LiveSession, encode_proxy_video, write_json


def validate_frame_count(count, chunk_size=3):
    if count < 9 or (count - 1) % 4:
        raise ValueError('frames must be at least 9 and have form 4n+1')
    if chunk_size != 3:
        raise ValueError('EdenLive 5B online baseline uses 3 latent frames per chunk')
    return (count - 1) // 4 + 1


class OnlineProxyFeed:
    """Advance physics only when the next AR chunk asks for its RGB control."""

    def __init__(self, session, controls, frames, resize_rgb):
        self.session = session
        self.controls = iter(controls)
        self.frames = frames
        self.resize_rgb = resize_rgb
        self.next_frame = 0
        self.spans = []

    def chunk(self, latent_start, latent_count):
        import torch

        samples = [4 * index for index in range(latent_start, latent_start + latent_count)]
        if not samples or samples[-1] >= self.frames or samples[0] < self.next_frame:
            raise ValueError('online proxy chunks must arrive once, in latent order')
        sampled = []
        while self.next_frame <= samples[-1]:
            try:
                control = next(self.controls)
            except StopIteration as exc:
                raise ValueError(f'control stream ended before frame {self.next_frame}') from exc
            result = self.session.step(control)
            if self.next_frame in samples:
                rgb = result['frame']['rgb']
                if not torch.is_tensor(rgb) or not rgb.is_cuda:
                    raise TypeError('model proxy must come from a CUDA RGB tensor')
                sampled.append(self.resize_rgb(rgb))
            self.next_frame += 1
        if len(sampled) != latent_count:
            raise RuntimeError('wrong number of sparse model condition frames')
        control_video = torch.stack(sampled, dim=1).unsqueeze(0)
        if not control_video.is_cuda or tuple(control_video.shape[1:3]) != (3, latent_count):
            raise RuntimeError('invalid CUDA model condition layout')
        self.spans.append({'latent_start': latent_start, 'latent_count': latent_count,
                           'source_frame_indices': samples, 'physics_frames_through': self.next_frame - 1,
                           'condition_device': str(control_video.device)})
        return control_video

    def finish(self):
        # The final AR chunk may contain one or two latent frames. It still
        # represents four decoded physics frames per new latent after frame 0.
        while self.next_frame < self.frames:
            try:
                control = next(self.controls)
            except StopIteration as exc:
                raise ValueError(f'control stream ended before frame {self.next_frame}') from exc
            self.session.step(control)
            self.next_frame += 1


def resize_proxy_cuda(rgb, *, height=704, width=1280):
    """Match the official recording loader's center crop and bilinear resize."""
    import torch.nn.functional as F

    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.is_cuda:
        raise ValueError('expected HWC CUDA RGB frame')
    h, w = rgb.shape[:2]
    crop_w, crop_h = min(w, round(h * width / height)), min(h, round(w * height / width))
    left, top = (w - crop_w) // 2, (h - crop_h) // 2
    chw = rgb[top:top + crop_h, left:left + crop_w].permute(2, 0, 1)[None].float()
    resized = F.interpolate(chw, size=(height, width), mode='bilinear', align_corners=False)
    return resized[0].div_(127.5).sub_(1.0)


def load_first_frame(path, *, height=704, width=1280):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    image = torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).permute(2, 0, 1)
    scale = max(height / image.shape[1], width / image.shape[2])
    size = (math.ceil(image.shape[1] * scale), math.ceil(image.shape[2] * scale))
    image = F.interpolate(image[None].float(), size=size, mode='bilinear', align_corners=False)[0]
    top, left = (image.shape[1] - height) // 2, (image.shape[2] - width) // 2
    return image[:, top:top + height, left:left + width][None].to('cuda').div_(127.5).sub_(1.0)


class ChunkOutputRecorder:
    """Observe clean KV commits and materialize each completed model chunk."""

    def __init__(self, model, runtime_context, output, fps):
        self.model, self.runtime_context = model, runtime_context
        self.output, self.fps = output, fps
        self.latents = []
        self.decoded_count = 0
        self.events = []
        self.video_write_s = 0.0
        (output/'chunks').mkdir(parents=True)

    def committed(self, latent, start_frame):
        import torch
        from edenlive.inference.io import _save_video_array

        if start_frame != sum(part.shape[2] for part in self.latents):
            raise RuntimeError('KV commits are not contiguous')
        self.latents.append(latent.detach().to('cpu'))
        prefix = torch.cat(self.latents, dim=2)
        with torch.no_grad():
            decoded = self.model.decode_video_latents(prefix, self.runtime_context)
        expected = 4 * (prefix.shape[2] - 1) + 1
        if int(decoded.shape[2]) != expected:
            raise RuntimeError(f'VAE decoded {decoded.shape[2]} frames, expected {expected}')
        new_video = decoded[0, :, self.decoded_count:expected]
        chunk_index = len(self.events)
        destination = self.output/'chunks'/f'{chunk_index:04d}.mp4'
        video_write_started = time.perf_counter()
        _save_video_array(new_video, destination, fps=self.fps)
        video_write_s = time.perf_counter() - video_write_started
        self.video_write_s += video_write_s
        event = {'chunk_index': chunk_index, 'latent_start': start_frame,
                 'latent_count': int(latent.shape[2]), 'decoded_frame_start': self.decoded_count,
                 'decoded_frame_end_exclusive': expected, 'video': str(destination.relative_to(self.output)),
                 'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
                 'video_write_s': video_write_s}
        self.events.append(event)
        with (self.output/'chunks.jsonl').open('a') as stream:
            stream.write(json.dumps(event, sort_keys=True) + '\n')
        self.decoded_count = expected
        print(json.dumps({'model_chunk': event}), flush=True)


class ObservableCacheBackend:
    def __init__(self, backend, recorder):
        self.backend, self.recorder = backend, recorder
        self.runtime_context = getattr(backend, 'runtime_context', None)

    def allocate(self, *args, **kwargs):
        return self.backend.allocate(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return self.backend.forward(*args, **kwargs)

    def commit(self, latent, timestep, condition, cache, *, current_start, **kwargs):
        result = self.backend.commit(latent, timestep, condition, cache,
                                     current_start=current_start, **kwargs)
        # The first-stage experiment fixes guidance_scale=1, so there is one
        # cache branch and exactly one commit per completed latent chunk.
        frame_seq_length = self.recorder.frame_seq_length
        self.recorder.committed(latent, current_start // frame_seq_length)
        return result


def mark_local_proxy_timeline(prepared, start, count):
    control = prepared.require('proxy_dino')
    if not control.data.is_cuda or int(control.data.shape[2]) != count:
        raise RuntimeError('Proxy-DINO features left CUDA or lost a latent frame')
    # The adapter's causal backend slices conditions using global latent frame
    # offsets. Our payload holds only this chunk, so declare its local origin.
    control.metadata['timeline_start'] = start
    return prepared


def validate_condition_contract(condition, *, device, count, height=704, width=1280,
                                torch_module=None):
    """Validate the model handoff shape, device, normalized range and size."""
    if getattr(condition, 'ndim', None) != 5:
        raise ValueError('model condition must have [B,C,T,H,W] dimensions')
    shape = tuple(int(value) for value in condition.shape)
    if shape[0] != 1 or shape[1] != 3 or shape[2] != count or shape[3:] != (height, width):
        raise ValueError(f'invalid model condition dimensions: {shape}')
    if condition.device != device:
        raise ValueError(f'model condition device {condition.device} differs from runtime {device}')
    if torch_module is None:
        import torch as torch_module
    if not torch_module.is_floating_point(condition):
        raise ValueError('model condition must use a floating point dtype')
    if not bool(torch_module.isfinite(condition).all()):
        raise ValueError('model condition contains non-finite values')
    minimum, maximum = torch_module.aminmax(condition.detach())
    if float(minimum) < -1.001 or float(maximum) > 1.001:
        raise ValueError('model condition values must be normalized to [-1,1]')
    return condition


def load_model(config):
    import torch
    from edenlive.core.factory import build_model_adapter, build_runtime_plugins
    from edenlive.core.types import RuntimeContext
    from edenlive.inference.offline import _init_distributed
    from edenlive.runtime.precision import attach_runtime_precision, resolve_torch_dtype

    device, _rank, world = _init_distributed()
    if world != 1:
        raise ValueError('online CUDA tensor handoff currently requires one model rank')
    runtime = RuntimeContext(device=device)
    runtime.extras['mode'] = 'inference'
    dtype = resolve_torch_dtype('bfloat16')
    attach_runtime_precision(runtime, compute_dtype=dtype, param_dtype=dtype)
    model = build_model_adapter(config)
    plugins = build_runtime_plugins(config)
    for plugin in plugins:
        runtime = plugin.attach(model, runtime)
    model.load_components(runtime)
    priority = {'torch_compile': 0, 'sequence_parallel': 1, 'fsdp2': 2}
    for plugin in sorted(plugins, key=lambda item: priority.get(item.name, 1)):
        plugin.prepare_model(model, runtime)
    model.prepare_causal(runtime)
    return model, runtime


def run(scene, first_frame, output, config, controls, *, frames, prompt,
        camera_mode='fixed', camera_arc_deg=12, camera_period_s=5,
        camera_follow_time_s=.25, camera_follow_limit_m=.5):
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    with LiveSession(scene, output/'live', renderer='gpu_raster', steps_per_control=10,
                     camera_mode=camera_mode, camera_arc_deg=camera_arc_deg,
                     camera_period_s=camera_period_s,
                     camera_follow_time_s=camera_follow_time_s,
                     camera_follow_limit_m=camera_follow_limit_m) as session:
        return _run_with_feed(scene, first_frame, output, config,
            OnlineProxyFeed(session, controls, frames, resize_proxy_cuda), frames=frames,
            prompt=prompt, session=session, started=time.perf_counter())


def run_with_feed(first_frame, output, config, feed, *, frames, prompt='',
                 initialized_output_contract=None):
    """Use EdenLive's existing model path with a caller-provided lazy RGB feed.

    The feed must implement ``chunk(latent_start, latent_count)``, ``finish()``,
    and expose ``spans``. It must return CUDA `[1,3,T,H,W]` conditions.
    """
    allow_initialized_output = False
    output = Path(output)
    if initialized_output_contract is not None:
        expected = Path(initialized_output_contract).resolve()
        actual = output.resolve()
        if expected != actual or not (actual / 'action_timeline.json').is_file():
            raise ValueError('initialized output contract must identify this adapter ledger directory')
        ledger = json.loads((actual / 'action_timeline.json').read_text())
        if (ledger.get('schema') != 'pwm.first-person-edenlive-online.v1'
                or ledger.get('status') != 'running'):
            raise ValueError('initialized output contract requires an active first-person ledger')
        allow_initialized_output = True
    return _run_with_feed(None, first_frame, output, config, feed,
                          frames=frames, prompt=prompt, session=None,
                          started=time.perf_counter(), allow_initialized_output=allow_initialized_output)


def _run_with_feed(scene, first_frame, output, config, feed, *, frames, prompt,
                   session, started, allow_initialized_output=False):
    import torch
    from edenlive.core.types import ConditionBundle, ModalityPayload
    from edenlive.inference.io import _save_video_array
    from edenlive.inference.strategies.utils import generator_from_params, resolve_guidance
    from edenlive.runtime.cache import ChunkCausalGenerationManager
    from edenlive.schedulers import InferenceSchedulerSpec, build_inference_scheduler

    latent_frames = validate_frame_count(frames)
    params = dict(config['inference'])
    if (params.get('strategy') != 'chunk_causal' or int(params.get('chunk_size', 3)) != 3
            or float(params.get('guidance_scale', 1)) != 1.0 or not params.get('pack_first_frame')):
        raise ValueError('online baseline requires chunk_causal, chunk_size=3, guidance_scale=1, pack_first_frame')
    if params.get('height') != 704 or params.get('width') != 1280 or params.get('fps') != 24:
        raise ValueError('online baseline requires 1280x704 at 24 FPS')
    proxy_config = config['model'].get('proxy_dino', {})
    if not proxy_config.get('enabled') or proxy_config.get('video_context_time_axis') != 'latent':
        raise ValueError('online baseline requires latent-time Proxy-DINO conditioning')
    if (session is None and not allow_initialized_output
            and output.exists() and any(output.iterdir())):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    model, runtime = load_model(config)
    generator = generator_from_params(params, runtime.device)
    noise = model.prepare_generation_latents(batch_size=1, height=704, width=1280,
        num_frames=frames, runtime_context=runtime, generator=generator)
    if int(noise.shape[2]) != latent_frames:
        raise RuntimeError('model latent count disagrees with decoded frame count')
    prompt_embeds = model.encode_prompts([prompt], runtime)
    first = load_first_frame(first_frame)
    condition_latents = model.encode_image_condition(first, runtime, num_frames=frames)
    scheduler_cfg = params.get('scheduler')
    scheduler_spec = InferenceSchedulerSpec.from_config(scheduler_cfg)
    scheduler = build_inference_scheduler(model, scheduler_cfg, runtime)
    recorder = ChunkOutputRecorder(model, runtime, output/'model', fps=24)
    recorder.frame_seq_length = int(model.generation_frame_seq_length(noise, runtime))
    (output/'model'/'conditions').mkdir(parents=True)
    backend = ObservableCacheBackend(model.cache_backend(runtime), recorder)
    manager = ChunkCausalGenerationManager(backend)
    if params.get('offload_generated_chunks', runtime.cache.get('kv_cache', {}).get('offload_generated_chunks', True)):
        noise = model.offload_generation_latents(noise, runtime)
    condition_preview_write_s = 0.0

    def prepare_chunk(start, count):
        nonlocal condition_preview_write_s
        proxy = validate_condition_contract(feed.chunk(start, count),
                                            device=runtime.device, count=count,
                                            torch_module=torch)
        bundle = ConditionBundle(items={'video_context': ModalityPayload(
            'video_context', proxy, metadata={'value_range': '-1,1', 'time_axis': 'latent'})})
        prepared = mark_local_proxy_timeline(
            model.prepare_dit_conditions(prompt_embeds, bundle, runtime), start, count)
        preview = output/'model'/'conditions'/f'{start:04d}.mp4'
        preview_write_started = time.perf_counter()
        _save_video_array(proxy[0], preview, fps=6)
        condition_preview_write_s += time.perf_counter() - preview_write_started
        feed.spans[-1]['condition_preview'] = str(preview.relative_to(output))
        feed.spans[-1]['condition_preview_sha256'] = hashlib.sha256(preview.read_bytes()).hexdigest()
        return prepared

    with torch.no_grad():
        result = manager.generate(latents=noise, scheduler=scheduler,
                decode_fn=lambda z: model.decode_video_latents(z, runtime),
                frame_seq_length=recorder.frame_seq_length, chunk_size=3,
                num_inference_steps=int(params['num_inference_steps']), device=runtime.device,
                scheduler_config=scheduler_spec.options, condition_latents=condition_latents,
                runtime_context=runtime, generator=generator, offload_generated_chunks=True,
                pack_first_frame=True, guidance=resolve_guidance(params),
                branch_condition_fns={'cond': prepare_chunk})
    feed.finish()
    if session is not None and len(session.timings) != frames:
        raise RuntimeError('physics session produced the wrong number of frames')
    if recorder.decoded_count != frames:
        raise RuntimeError('model rollout produced the wrong number of frames')
    final = result.frames[0]
    final_video_write_started = time.perf_counter()
    _save_video_array(final, output/'model'/'final.mp4', fps=24)
    final_video_write_s = time.perf_counter() - final_video_write_started
    write_json(output/'timeline.json', {'schema': 1, 'frames': frames, 'fps': 24,
            'physics_hz': 240 if session is not None else None,
            'physics_steps_per_frame': 10 if session is not None else None,
            'latent_frames': latent_frames,
            'camera_mode': 'first_person_script' if session is None else 'live_session',
            'camera_parameters': {} if session is None else session.camera_parameters,
            'condition_stride_frames': 4,
            'proxy_size_wh': [1280, 704] if session is None else
                [session.source.renderer.width, session.source.renderer.height],
            'spans': feed.spans, 'prompt': prompt,
            'first_frame_sha256': hashlib.sha256(first_frame.read_bytes()).hexdigest(),
            'video_write_s': recorder.video_write_s + condition_preview_write_s + final_video_write_s,
            'chunk_video_write_s': recorder.video_write_s,
            'condition_preview_write_s': condition_preview_write_s,
            'final_video_write_s': final_video_write_s,
            'elapsed_s': time.perf_counter() - started})
    if session is not None:
        encode_proxy_video(output/'live', fps=24)
    config_path = Path(config['_source'])
    write_json(output/'result.json', {'schema': 1, 'model_output': 'model/final.mp4',
        'model_output_sha256': hashlib.sha256((output/'model'/'final.mp4').read_bytes()).hexdigest(),
        'proxy_review_video': 'live/proxy.mp4' if session is not None else None,
        'chunks': recorder.events,
        'timeline': 'timeline.json', 'scene': str(scene), 'config': str(config_path),
        'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'effective_num_frames': frames})
    return output/'model'/'final.mp4'


def control_lines(stream):
    for line in stream:
        if line.strip():
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('first_frame', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', required=True, type=Path, help='pinned EdenLive resolved YAML')
    parser.add_argument('--frames', required=True, type=int, help='4n+1 decoded frames')
    parser.add_argument('--controls', type=Path, help='JSON control vectors; omit for live stdin JSONL')
    parser.add_argument('--prompt', default='')
    parser.add_argument('--camera-mode', choices=('fixed', 'orbit_follow'), default='fixed')
    parser.add_argument('--camera-arc-deg', type=float, default=12)
    parser.add_argument('--camera-period-s', type=float, default=5)
    parser.add_argument('--camera-follow-time-s', type=float, default=.25)
    parser.add_argument('--camera-follow-limit-m', type=float, default=.5)
    args = parser.parse_args()
    validate_frame_count(args.frames)
    if args.controls:
        controls = json.loads(args.controls.read_text())
        if len(controls) != args.frames:
            parser.error('--controls must have one vector per decoded frame')
    else:
        controls = control_lines(sys.stdin)
    ensure_torchvision_compat()
    import yaml
    config = yaml.safe_load(args.config.read_text())
    config['_source'] = str(args.config.resolve())
    print(run(args.scene.resolve(), args.first_frame.resolve(), args.output.resolve(),
              config, controls, frames=args.frames, prompt=args.prompt,
              camera_mode=args.camera_mode, camera_arc_deg=args.camera_arc_deg,
              camera_period_s=args.camera_period_s,
              camera_follow_time_s=args.camera_follow_time_s,
              camera_follow_limit_m=args.camera_follow_limit_m), flush=True)


if __name__ == '__main__':
    main()
