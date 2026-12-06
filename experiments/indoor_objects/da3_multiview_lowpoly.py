"""Optional RGB-derived low-poly visual fitted to a checked multiview box.

This stage never changes the collision proxy. A provider is injected by the
local caller; absent providers and all provider failures retain the box visual.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import da3_multiview_object_proxy as proxy
from . import da3_multiview_association as association

SCHEMA = 'pwm.da3-multiview-lowpoly.v2'
LEGACY_SCHEMA = 'pwm.da3-multiview-lowpoly.v1'
CHECK_SCHEMA = 'pwm.da3-multiview-lowpoly-check.v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bridge():
    path = Path(__file__).with_name('skeleton_mesh_bridge.py')
    spec = importlib.util.spec_from_file_location('pwm_skeleton_mesh_bridge', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _associated_frame(association_run, proposal_run, rgb_source, proxy_doc):
    """Select the lowest-index authenticated association frame deterministically."""
    doc = json.loads((Path(association_run) / 'association.json').read_text())
    selected = doc.get('selected') or {}
    members = selected.get('members', [])
    if not members:
        raise ValueError('association has no selected multiview members')
    candidates = [(member.get('frame_index'), member) for member in members
                  if isinstance(member, dict) and type(member.get('frame_index')) is int]
    if not candidates:
        raise ValueError('association has no valid selected frame index')
    member = min(candidates, key=lambda item: item[0])[1]
    rgb_doc = json.loads((Path(rgb_source) / 'manifest.json').read_text())
    proposal_doc = json.loads((Path(proposal_run) / 'manifest.json').read_text())
    frames = rgb_doc['frames']; index = member['frame_index']
    proposal_frames = proposal_doc.get('frames')
    if not 0 <= index < len(frames) or not isinstance(proposal_frames, list) or index >= len(proposal_frames):
        raise ValueError('association frame index is outside RGB/proposal manifest')
    frame = Path(rgb_source) / frames[index]['file']
    if sha(frame) != frames[index]['sha256']:
        raise ValueError('selected RGB frame hash mismatch')
    # Resolve selected proposal mask from association mask lineage.
    lineage_member = next((x for x in proxy_doc['mask_lineage']['selected_members']
                           if x['frame_index'] == index), None)
    if lineage_member is None:
        raise ValueError('selected association frame has no checked scene mask lineage')
    proposal_row = proposal_frames[index]
    proposal_name = proposal_row.get('file') if isinstance(proposal_row, dict) else None
    if not isinstance(proposal_name, str) or Path(proposal_name).name != proposal_name:
        raise ValueError('invalid proposal artifact path in manifest')
    mask_path = Path(proposal_run) / proposal_name
    if mask_path.is_symlink() or not mask_path.is_file() or sha(mask_path) != proposal_row.get('sha256'):
        raise ValueError('proposal artifact is missing or does not match manifest hash')
    with np.load(mask_path, allow_pickle=False) as data:
        masks = np.asarray(data['masks'], dtype=bool)
    proposal_index = member.get('proposal_index')
    if masks.ndim != 3 or type(proposal_index) is not int or not (0 <= proposal_index < masks.shape[0]):
        raise ValueError('association selected proposal index is invalid')
    raw_mask = masks[proposal_index]
    expected = lineage_member.get('proposal_mask_sha256')
    if expected and association.mask_sha(raw_mask) != expected:
        raise ValueError('selected raw mask differs from checked proxy lineage')
    # Association members hash masks on the DA3 grid. To obtain the selected
    # raw RGB alpha, isolate the proposal's source-grid mask recorded above.
    mask = raw_mask
    return index, frame, mask


def _fit_glb(path, dimensions, center):
    """Scale a provider GLB's aggregate bounds exactly to proxy dimensions."""
    import trimesh
    mesh = trimesh.load(path, force='scene')
    bounds = mesh.bounds
    extent = bounds[1] - bounds[0]
    if not np.isfinite(extent).all() or np.any(extent <= 1e-8):
        raise ValueError('provider GLB has degenerate bounds')
    target = np.asarray(dimensions, dtype=float)
    mesh.apply_translation(-(bounds[0] + bounds[1]) / 2)
    mesh.apply_scale(target / extent)
    mesh.apply_translation(np.asarray(center, dtype=float))
    mesh.export(path, file_type='glb')
    fitted = trimesh.load(path, force='scene')
    if not np.allclose(fitted.bounds[1] - fitted.bounds[0], target, atol=1e-5):
        raise ValueError('fitted GLB bounds do not match checked proxy dimensions')
    if not np.allclose((fitted.bounds[0] + fitted.bounds[1]) / 2, center, atol=1e-5):
        raise ValueError('fitted GLB center does not match checked proxy center')


def _push_evidence(replay_run, scene, proxy_json):
    from ..indoor_static import da3_multiview_object_proxy_renderer as renderer

    # _verified calls the replay checker and removes precisely the proxy residual voxels.
    _, run, _, runtime, replay = renderer._verified(scene/'scene.json', replay_run)
    if replay['proxy_sha256'] != sha(proxy_json):
        raise ValueError('replay references a different proxy')
    before = replay['initial']
    for step in replay['steps']:
        if any(event['type'] == 'object_push' for event in step['contacts']):
            states = [before, step]
            evidence = {'replay_sha256': sha(run/'replay.json'),
                        'actions_sha256': replay['actions_sha256'],
                        'proxy_sha256': replay['proxy_sha256'],
                        'steps': [{'index': state.get('index', -1),
                                   'position_grid_m': state['object']['position_grid_m']}
                                  for state in states]}
            return evidence, runtime, states
        before = step
    raise ValueError('checked replay contains no object push')


def _comparison(mesh_path, center, runtime, states):
    import trimesh
    from ..indoor_static.da3_multiview_object_proxy_renderer import ObjectGridRenderer

    renderer = ObjectGridRenderer(runtime, (128, 96))
    mesh = trimesh.load(mesh_path, force='mesh')
    local_world = mesh.vertices - np.asarray(center)
    geometry = renderer.geometry
    local = np.column_stack((local_world @ geometry.axis_u,
                             local_world @ geometry.normal,
                             local_world @ geometry.axis_v))
    image = Image.new('RGB', (2 * renderer.width, 2 * renderer.height))
    for row, state in enumerate(states):
        player, obj = state['player'], state['object']
        box = renderer.render_object(player, obj)
        candidate = renderer.render(player)
        # GLB offsets use box-local right/up/forward. Replay positions locate the foot.
        offset = np.subtract(obj['position_grid_m'], player['grid_position_m'])
        offset[1] += obj['dimensions_m'][1] / 2 - player['eye_height_m']
        x, y, z = (local + offset).T
        yaw, pitch = np.radians([player['yaw_deg'], player['pitch_deg']])
        side = x*np.cos(yaw) - z*np.sin(yaw)
        forward = x*np.sin(yaw) + z*np.cos(yaw)
        up = y*np.cos(pitch) - forward*np.sin(pitch)
        depth = forward*np.cos(pitch) + y*np.sin(pitch)
        screen = np.column_stack((renderer.width/2 + renderer.fx*side/np.maximum(depth, .01),
                                  renderer.height/2 - renderer.fx*up/np.maximum(depth, .01)))
        draw = ImageDraw.Draw(candidate)
        visible = mesh.faces[np.all(depth[mesh.faces] > .01, axis=1)]
        for face in visible[np.argsort(-depth[visible].mean(axis=1), kind='stable')]:
            draw.polygon([tuple(point) for point in screen[face]], fill=(210, 135, 62))
        image.paste(box, (0, row*renderer.height))
        image.paste(candidate, (renderer.width, row*renderer.height))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    pixels = np.asarray(image)
    differences = []
    for row in range(2):
        pair = pixels[row*renderer.height:(row+1)*renderer.height]
        differences.append(int(np.count_nonzero(np.any(
            pair[:, :renderer.width] != pair[:, renderer.width:], axis=2))))
    return buffer.getvalue(), differences


COMPARISON = 'comparison.png'
COMPARISON_NOTE = 'Illustrative candidate projection without static depth occlusion.'


def build(association_run, proposal_run, rgb_source, da3_run, scene_dir,
          proxy_json, output_dir, provider_fn=None, provider='hunyuan3d21', weights=None, replay_run=None):
    started = time.perf_counter()
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('low-poly output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    inputs = [Path(p).resolve() for p in (association_run, proposal_run, rgb_source, da3_run, scene_dir)]
    assoc, proposals, rgb, observation, scene = inputs
    proxy_check = proxy.check(proxy_json, assoc, proposals, rgb, observation, scene)
    if proxy_check.get('status') != 'complete':
        raise ValueError('checked multiview object proxy checker did not pass')
    proxy_doc = json.loads(Path(proxy_json).read_text())
    if replay_run is not None:
        evidence, runtime, states = _push_evidence(replay_run, scene, proxy_json)
    index, frame, mask = _associated_frame(assoc, proposals, rgb, proxy_doc)
    rgba, crop = _bridge().prepare_rgba(frame, mask)
    rgba_path = output / 'visual_input.png'; rgba.save(rgba_path)
    box = proxy_doc['proxy']
    dimensions = box.get('dimensions_m')
    center = box.get('center_world_m')
    record = {'schema': SCHEMA, 'status': 'fallback',
        'inputs': {'association_sha256': sha(assoc/'association.json'),
            'proposal_manifest_sha256': sha(proposals/'manifest.json'),
            'rgb_manifest_sha256': sha(rgb/'manifest.json'), 'rgb_sha256': sha(frame),
            'selected_mask_sha256': association.mask_sha(mask),
            'proxy_sha256': sha(proxy_json)},
        'selected_frame_index': index, 'rgba_crop': crop,
        'rgba_sha256': sha(rgba_path), 'provider': provider,
        'model_revision': None, 'weights_sha256': None, 'parameters': {},
        'latency_seconds': None, 'failure': None,
        'visual': {'type': 'box', 'dimensions_m': dimensions, 'center_world_m': center},
        'collision': box.get('collision_mesh', {'type':'box','dimensions_m':dimensions,'center_world_m':center}),
        'candidate_mesh': None}
    try:
        if not dimensions or not center:
            raise ValueError('checked proxy has no metric dimensions or center')
        if provider_fn is None:
            raise RuntimeError('Hunyuan low-poly provider unavailable in this runtime')
        mesh_path = output / 'visual_candidate.glb'
        meta = provider_fn(rgba_path, mesh_path, weights)
        if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
            raise ValueError('provider did not create a GLB')
        from . import object_physics
        decimation = object_physics.decimate_visual_glb(mesh_path, target_faces=5000)
        _fit_glb(mesh_path, dimensions, center)
        comparison = None
        if replay_run is not None:
            comparison_png, differences = _comparison(mesh_path, center, runtime, states)
            (output/COMPARISON).write_bytes(comparison_png)
            comparison = {'file': COMPARISON, 'sha256': sha(output/COMPARISON),
                          'different_pixels_before_after': differences,
                          'limitations': COMPARISON_NOTE}
        record.update({'status':'candidate', 'model_revision':meta.get('model_revision'),
            'weights_sha256':meta.get('weights_sha256'), 'parameters':meta.get('parameters',{}),
            'decimation':decimation, 'candidate_mesh':'visual_candidate.glb', 'candidate_sha256':sha(mesh_path),
            'provider_latency_seconds':meta.get('latency_seconds'),
            'provider_load_seconds':meta.get('load_seconds'),
            'provider_inference_seconds':meta.get('inference_seconds'),
            'visual':{'type':'low_poly_mesh','file':'visual_candidate.glb',
                'dimensions_m':dimensions,'center_world_m':center}})
        if comparison is not None:
            record['comparison'] = comparison
    except Exception as exc:
        (output/'visual_candidate.glb').unlink(missing_ok=True)
        (output/COMPARISON).unlink(missing_ok=True)
        record['failure'] = f'{type(exc).__name__}: {exc}'
    if replay_run is not None:
        record['replay'] = evidence
    record['latency_seconds'] = time.perf_counter() - started
    record['collision'] = box.get('collision_mesh', record['collision'])
    record['recorded_at_runtime'] = True
    (output/'artifact.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')
    return record


def check(artifact_dir, association_run, proposal_run, rgb_source, da3_run, scene_dir, proxy_json, replay_run=None):
    root = Path(artifact_dir)
    try:
        doc = json.loads((root/'artifact.json').read_text())
        if not isinstance(doc, dict) or doc.get('status') not in ('candidate', 'fallback'):
            return {'schema':CHECK_SCHEMA,'status':'failed','checks':{'artifact_status':False}}
    except (OSError, ValueError, TypeError):
        return {'schema':CHECK_SCHEMA,'status':'failed','checks':{'artifact_readable':False}}
    assoc, proposals, rgb, observation, scene = map(Path,
        (association_run, proposal_run, rgb_source, da3_run, scene_dir))
    try:
        upstream = proxy.check(proxy_json, assoc, proposals, rgb, observation, scene)
        proxy_doc = json.loads(Path(proxy_json).read_text())
        index, frame, mask = _associated_frame(assoc, proposals, rgb, proxy_doc)
        rgba, crop = _bridge().prepare_rgba(frame, mask)
        crop_path = root/'visual_input.png'
        with Image.open(crop_path) as saved:
            same_crop = saved.convert('RGBA').size == rgba.size and np.array_equal(
                np.asarray(saved.convert('RGBA')), np.asarray(rgba))
        box = proxy_doc['proxy']
        expected_collision = box.get('collision_mesh', {'type':'box',
            'dimensions_m':box.get('dimensions_m'),'center_world_m':box.get('center_world_m')})
        expected_files = {'artifact.json', 'visual_input.png'}
        if doc['status'] == 'candidate':
            expected_files.add('visual_candidate.glb')
        if replay_run is not None:
            evidence, runtime, states = _push_evidence(replay_run, scene, proxy_json)
            if doc['status'] == 'candidate':
                expected_files.add(COMPARISON)
        checks = {'replay': doc.get('replay') == evidence if replay_run is not None else 'replay' not in doc,
            'comparison_presence': ('comparison' in doc) == (COMPARISON in expected_files),
            'output_inventory':root.is_dir() and
            {path.name for path in root.iterdir()} == expected_files and
            all(path.is_file() and not path.is_symlink() for path in root.iterdir()),
            'upstream_proxy':upstream.get('status') == 'complete',
            'schema':doc.get('schema') in (SCHEMA, LEGACY_SCHEMA)
                and (doc.get('schema') == SCHEMA or replay_run is None),
            'association_hash':doc['inputs']['association_sha256'] == sha(assoc/'association.json'),
            'proposal_hash':doc['inputs']['proposal_manifest_sha256'] == sha(proposals/'manifest.json'),
            'rgb_manifest_hash':doc['inputs']['rgb_manifest_sha256'] == sha(rgb/'manifest.json'),
            'rgb_hash':doc['inputs']['rgb_sha256'] == sha(frame),
            'selected_frame':doc.get('selected_frame_index') == index,
            'selected_mask':doc['inputs']['selected_mask_sha256'] == association.mask_sha(mask),
            'proxy_hash':doc['inputs']['proxy_sha256'] == sha(proxy_json),
            'crop_metadata':doc.get('rgba_crop') == crop,
            'rgba_hash':doc['rgba_sha256'] == sha(crop_path) and same_crop,
            'collision_unchanged':doc.get('collision') == expected_collision}
    except Exception:
        return {'schema':CHECK_SCHEMA,'status':'failed','checks':{'recompute_inputs':False}}
    mesh = root/'visual_candidate.glb'
    if doc.get('status') == 'candidate':
        try:
            from . import object_physics
            faces = object_physics.validate_visual_glb(mesh)['triangles']
            if doc['schema'] == SCHEMA:
                decimation = doc['decimation']
                before = decimation['faces_before']
                checks['face_budget'] = (type(before) is int and 0 < faces <= min(before, 5000)
                    and decimation['faces_after'] == faces and decimation['target_faces'] == min(before, 5000)
                    and (before > 5000 or before == faces)
                    and decimation['method'] == ('pymeshlab_quadric_edge_collapse' if before > 5000 else 'already_below_target'))
            else:
                checks['legacy_candidate'] = 'decimation' not in doc and 'replay' not in doc
            if replay_run is not None:
                png, differences = _comparison(mesh, box['center_world_m'], runtime, states)
                checks['comparison'] = ((root/COMPARISON).read_bytes() == png and doc['comparison'] ==
                    {'file': COMPARISON, 'sha256': hashlib.sha256(png).hexdigest(),
                     'different_pixels_before_after': differences,
                     'limitations': COMPARISON_NOTE})
            import trimesh
            loaded = trimesh.load(mesh, force='scene')
            dimensions = np.asarray(doc['visual']['dimensions_m'], dtype=float)
            center = np.asarray(doc['visual']['center_world_m'], dtype=float)
            checks['mesh_hash'] = doc['candidate_sha256'] == sha(mesh)
            checks['mesh_dimensions'] = np.allclose(loaded.bounds[1]-loaded.bounds[0], dimensions, atol=1e-5)
            checks['mesh_center'] = np.allclose((loaded.bounds[0]+loaded.bounds[1])/2, center, atol=1e-5)
            checks['visual_proxy_fit'] = np.array_equal(dimensions, np.asarray(proxy_doc['proxy']['dimensions_m'], dtype=float)) and np.array_equal(center, np.asarray(proxy_doc['proxy']['center_world_m'], dtype=float))
        except Exception:
            checks['mesh_hash'] = False
            checks['mesh_dimensions'] = False
            checks['mesh_center'] = False
    else:
        checks['fallback_box'] = (doc.get('visual',{}).get('type') == 'box' and
            doc.get('visual',{}).get('dimensions_m') == proxy_doc['proxy'].get('dimensions_m') and
            doc.get('visual',{}).get('center_world_m') == proxy_doc['proxy'].get('center_world_m'))
        checks['candidate_absent'] = not mesh.exists()
    return {'schema':CHECK_SCHEMA,'status':'complete' if all(checks.values()) else 'failed','checks':checks}


def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='command',required=True)
    r=s.add_parser('run')
    for name in ('association_run','proposal_run','rgb_source','da3_run','scene_dir','proxy_json','output_dir'): r.add_argument(name,type=Path)
    r.add_argument('--visual-hunyuan',action='store_true',help='opt in to local Hunyuan3D 2.1 shape generation')
    r.add_argument('--hunyuan-weights',type=Path)
    r.add_argument('--fake-visual-provider',action='store_true',help='use object_physics fake fixture provider')
    c=s.add_parser('check')
    for name in ('artifact_dir','association_run','proposal_run','rgb_source','da3_run','scene_dir','proxy_json'): c.add_argument(name,type=Path)
    for parser in (r, c):
        parser.add_argument('--replay-run', type=Path)
    a=p.parse_args()
    if a.command=='run':
        if a.visual_hunyuan and a.fake_visual_provider: p.error('choose --visual-hunyuan or --fake-visual-provider')
        if a.hunyuan_weights and not a.visual_hunyuan: p.error('--hunyuan-weights requires --visual-hunyuan')
        if a.visual_hunyuan and not a.hunyuan_weights: p.error('--hunyuan-weights is required with --visual-hunyuan')
        provider_fn = None
        if a.visual_hunyuan or a.fake_visual_provider:
            from . import object_physics
            provider_fn = object_physics.fake_provider if a.fake_visual_provider else object_physics.hunyuan_provider
        result=build(a.association_run,a.proposal_run,a.rgb_source,a.da3_run,a.scene_dir,a.proxy_json,a.output_dir,
                     provider_fn=provider_fn, weights=a.hunyuan_weights, replay_run=a.replay_run,
                     provider='fake' if a.fake_visual_provider else 'hunyuan3d21')
    else:
        result=check(a.artifact_dir,a.association_run,a.proposal_run,a.rgb_source,a.da3_run,a.scene_dir,a.proxy_json,replay_run=a.replay_run)
    print(json.dumps(result,sort_keys=True))
    if a.command == 'check' and result['status'] != 'complete':
        raise SystemExit(1)

if __name__ == '__main__': main()
