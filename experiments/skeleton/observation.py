"""Original image to checked DA3/SAM 2.1 observation artifacts.

Saved model outputs permit local replay; omit their source flags for inference with
local weights. The optional mesh is a downstream compatibility proxy for ticket 16.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from stage_contracts import check, digest, record

DEFAULT_MODELS = Path(__file__).resolve().parents[1]/'first_image/models'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def verify_saved_file(source, metadata, filename):
    expected = metadata.get('files', {}).get(filename, {}).get('sha256')
    if expected and digest(source/filename) != expected:
        raise ValueError(f'saved model output hash mismatch: {filename}')


def depth_live(image, destination, weights):
    if not weights or not (weights/'model.safetensors').is_file():
        raise ValueError('DA3 local weights required; no model download is permitted')
    import numpy as np
    import torch
    # Load torchvision's compiled ops before deciding whether a compatibility
    # schema is needed. Looking up torch.ops first misses operators that are
    # registered only during torchvision import and can duplicate NMS on a
    # host with a working binary extension.
    try:
        import torchvision
    except RuntimeError as exc:
        if 'operator torchvision::nms does not exist' not in str(exc):
            raise
        for name in list(sys.modules):
            if name == 'torchvision' or name.startswith('torchvision.'):
                del sys.modules[name]
        nms_schema = torch.library.Library('torchvision', 'FRAGMENT')
        nms_schema.define('nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor')
        import torchvision
    from depth_anything_3.api import DepthAnything3
    load_started = time.perf_counter()
    model = DepthAnything3.from_pretrained(str(weights)).to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-load_started
    inference_started = time.perf_counter()
    prediction = model.inference([str(image)], infer_gs=False, process_res=504)
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter()-inference_started
    arrays = {'depth': np.asarray(prediction.depth)}
    for name in ('conf', 'sky', 'intrinsics', 'extrinsics', 'processed_images'):
        value = getattr(prediction, name, None)
        if value is not None:
            arrays[name] = np.asarray(value)
    np.savez_compressed(destination/'prediction.npz', **arrays)
    return {'model': 'depth-anything/DA3NESTED-GIANT-LARGE-1.1',
            'is_metric': bool(prediction.is_metric), 'weight_sha256': digest(weights/'model.safetensors'),
            'timing_s': {'load': load_seconds, 'inference': inference_seconds}}


def letterbox(image, side=1024):
    """Preserve source aspect ratio for square SAM input and retain its mapping."""
    from PIL import Image
    width, height = image.size
    scale = side / max(width, height)
    resized_w = max(1, round(width * scale))
    resized_h = max(1, round(height * scale))
    left = (side - resized_w) // 2
    top = (side - resized_h) // 2
    canvas = Image.new('RGB', (side, side), (123, 116, 103))
    canvas.paste(image.resize((resized_w, resized_h), Image.Resampling.BILINEAR),
                 (left, top))
    return canvas, (width, height, resized_w, resized_h, left, top)


def align_sam_mask(mask, size, transform=None):
    """Map a SAM mask to source or depth pixels without changing its aspect."""
    import numpy as np
    from PIL import Image
    image = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
    if transform is not None:
        source_w, source_h, resized_w, resized_h, left, top = map(int, transform)
        if min(source_w, source_h, resized_w, resized_h) <= 0:
            raise ValueError('invalid SAM image transform')
        scale_x = image.width / 1024
        scale_y = image.height / 1024
        box = (round(left * scale_x), round(top * scale_y),
               round((left + resized_w) * scale_x),
               round((top + resized_h) * scale_y))
        image = image.crop(box)
    return np.asarray(image.resize(size, Image.Resampling.NEAREST)) > 127


def segmentation_live(image_path, destination, weights):
    if not weights or not (weights/'model.safetensors').is_file():
        raise ValueError('SAM 2.1 Large local weights required; no model download is permitted')
    import numpy as np
    import torch
    from PIL import Image
    from transformers import Sam2Model
    image = Image.open(image_path).convert('RGB')
    width, height = image.size
    processed, transform = letterbox(image)
    rgb = np.asarray(processed, dtype=np.float32)/255
    rgb = (rgb-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    pixels = torch.from_numpy(rgb.transpose(2,0,1).copy()).float()[None].cuda()
    points = np.array([(x*width,y*height) for y in np.linspace(.04,.96,9)
                       for x in np.linspace(.04,.96,16)], dtype=np.float32)
    _, _, resized_w, resized_h, left, top = transform
    prompt_xy = points*np.array([resized_w/width,resized_h/height], dtype=np.float32)
    prompt_xy += np.array([left,top],dtype=np.float32)
    prompts = torch.from_numpy(prompt_xy).cuda()[None,:,None]
    load_started = time.perf_counter()
    model = Sam2Model.from_pretrained(weights, local_files_only=True).cuda().eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-load_started
    inference_started = time.perf_counter()
    with torch.inference_mode():
        result = model(pixel_values=pixels, input_points=prompts, multimask_output=True)
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter()-inference_started
    scores_all = result.iou_scores[0].float().cpu().numpy()
    best = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(points)), best]
    logits = result.pred_masks[0, torch.arange(len(points)), torch.from_numpy(best).cuda()]
    masks = (logits > 0).cpu().numpy()
    areas = masks.mean(axis=(1,2))
    eligible = np.where((scores > .8) & (areas > .0005) & (areas < .7))[0]
    selected = []
    for idx in eligible[np.argsort(scores[eligible])[::-1]]:
        mask = masks[idx]
        if all((mask & masks[prior]).sum() / max(1,(mask | masks[prior]).sum()) < .8 for prior in selected):
            selected.append(int(idx))
    np.savez_compressed(destination/'sam2_masks.npz', masks_256=masks, points_xy=points,
                        scores=scores, selected=np.array(selected, dtype=int),
                        image_transform=np.asarray(transform, dtype=np.int32))
    return {'model':'facebook/sam2.1-hiera-large', 'weight_sha256':digest(weights/'model.safetensors'),
            'method':'aspect-preserving letterbox; uniform 16x9 point prompts; best IoU mask; IoU deduplication',
            'timing_s': {'load': load_seconds, 'inference': inference_seconds}}


def select_subject(masks_path, depth_path, image_path, output):
    import numpy as np
    from PIL import Image
    with np.load(masks_path) as data:
        masks, points, scores = data['masks_256'], data['points_xy'], data['scores']
        indices = data['selected'] if 'selected' in data else np.arange(len(masks))
        transform = data['image_transform'] if 'image_transform' in data else None
    with np.load(depth_path) as prediction:
        depth = np.asarray(prediction['depth'][0], dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError('DA3 depth must be one image plane')
    width, height = Image.open(image_path).size
    if transform is not None and tuple(map(int, transform[:2])) != (width, height):
        raise ValueError('SAM transform belongs to a different image size')
    aligned_masks = np.stack([align_sam_mask(mask, depth.shape[::-1], transform)
                              for mask in masks])
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError('DA3 has no valid depth for subject selection')
    # The median excludes sky/far background from the foreground scale.
    near, far = np.percentile(depth[valid], [10, 50])
    if far-near < 1e-6:
        near, far = float(depth[valid].min()), float(depth[valid].max())
    spread = max(float(far-near), 1e-6)
    candidates = []
    for idx in indices:
        idx = int(idx)
        mask = aligned_masks[idx]
        ys,xs = np.nonzero(mask)
        if not len(xs) or (mask & valid).sum() < 20:
            continue
        area = len(xs)/mask.size
        cx,cy = float(xs.mean()/mask.shape[1]),float(ys.mean()/mask.shape[0])
        values = depth[mask & valid]
        median = float(np.median(values))
        relative_depth = float(np.clip((far-median)/spread, 0, 1))
        continuity = float(np.clip(1-np.median(np.abs(values-median))/spread*4, 0, 1))
        # Four-connected boundary gives a resolution-independent compactness cue.
        padded = np.pad(mask, 1)
        interior = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] &
                    padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
        perimeter = int((mask & ~interior).sum())
        contour = float(np.clip(4*np.sqrt(len(xs))/max(perimeter, 1), 0, 1))
        center = max(0., 1.-abs(cx-.5)*2.)
        extent = float(np.clip(area/.10, 0, 1))
        quality = float(np.clip(scores[idx],0,1))
        # A complete, central instance should outrank its compact fragments.
        # All cues are image-relative and independent of object category.
        score = (.36*relative_depth + .18*continuity + .09*contour +
                 .07*quality + .15*center + .15*extent)
        candidates.append({'index':idx,'score':round(score,6),'model_iou':quality,
                           'relative_depth':round(relative_depth,6), 'median_depth':median,
                           'depth_continuity':round(continuity,6), 'contour':round(contour,6),
                           'area_fraction':area,'centroid_xy_fraction':[cx,cy],
                           'bbox_xyxy_depth':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
                           'prompt_xy':points[idx].tolist()})
    candidates.sort(key=lambda value:value['score'], reverse=True)
    # SAM point prompts often return a whole instance and several nested parts.
    # A nested part is evidence for the same subject, not a competing subject.
    for candidate in candidates:
        mask = aligned_masks[candidate['index']]
        for other in candidates:
            if other['index'] == candidate['index'] or other['area_fraction'] < 1.5*candidate['area_fraction']:
                continue
            if other['score'] < candidate['score']-.15:
                continue
            parent = aligned_masks[other['index']]
            if (mask & parent).sum()/max(int(mask.sum()), 1) >= .95:
                candidate['contained_by'] = other['index']
                break
    distinct = [candidate for candidate in candidates if 'contained_by' not in candidate]
    # Inspect the ranked shortlist. The adjacent strip below the lower silhouette
    # is a cheap local support cue, not a full support-plane reconstruction.
    for candidate in distinct[:8]:
        mask = aligned_masks[candidate['index']]
        support = []
        for x in np.flatnonzero(mask.any(axis=0)):
            bottom = int(np.flatnonzero(mask[:, x])[-1])
            for y in range(bottom+1, min(bottom+7, mask.shape[0])):
                if valid[y, x] and not mask[y, x]:
                    support.append(float(depth[y, x]))
        support_depth = float(np.median(support)) if support else None
        # Compare neighboring depths at the candidate's own scale. A far sky
        # cannot turn a many-meter separation into apparent contact.
        gap = abs(support_depth-candidate['median_depth'])/max(candidate['median_depth'], 1e-6) if support else None
        contact = bool(support and gap <= .12)
        candidate['contact'] = {'supported':contact, 'sample_count':len(support),
                                'support_median_depth':support_depth,
                                'relative_depth_gap':round(gap,6) if gap is not None else None,
                                'gap_scale':'candidate_median_depth'}
        candidate['final_score'] = round(candidate['score'] + (.03 if contact else 0), 6)
    eligible = sorted((c for c in distinct[:8] if c['contact']['supported']),
                      key=lambda c:c['final_score'], reverse=True)
    # A very prominent central instance can have an unreliable depth seam
    # below its silhouette. Defer its contact decision to scene fitting when
    # it clearly outranks other distinct masks.
    prominent = distinct[0] if len(distinct) >= 2 else None
    dominant_without_contact = bool(
        prominent and not prominent['contact']['supported'] and
        prominent['score'] >= .70 and prominent['area_fraction'] >= .05 and
        .30 <= prominent['centroid_xy_fraction'][0] <= .70 and
        prominent['score'] - distinct[1]['score'] >= .16)
    if dominant_without_contact:
        eligible = [prominent]
    reason = None
    if not eligible:
        reason = 'no candidate has local support/contact evidence'
    elif eligible[0]['score'] < .45:
        reason = 'insufficient depth and contour evidence'
    elif len(eligible)>1 and eligible[0]['final_score']-eligible[1]['final_score'] < .035:
        reason = 'near-tied supported candidates'
    elif distinct[0]['index'] != eligible[0]['index'] and distinct[0]['score']-eligible[0]['score'] > .16:
        reason = 'foreground occluder conflicts with support/contact evidence'
    if reason:
        write(output/'selection.json', {'candidates':candidates,'selected_index':None,
                                        'source_image_size_wh':[width,height],
                                        'depth_image_size_wh':[depth.shape[1],depth.shape[0]],
                                        'sam_image_transform':transform.tolist() if transform is not None else None,
                                        'reason':reason, 'method':'relative DA3 depth, contour, continuity, local contact'})
        raise ValueError(reason+'; inspect selection.json')
    index = eligible[0]['index']
    selected = Image.fromarray(np.uint8(align_sam_mask(masks[index], (width,height), transform))*255)
    selected.save(output/'raw_selected_mask.png')
    from subject_mesh import isolate_selected_mask
    cleaned, cleanup = isolate_selected_mask(selected)
    cleaned.save(output/'inputs/car_mask.png')
    write(output/'selection.json', {'candidates':candidates,'selected_index':index,
                                    'source_image_size_wh':[width,height],
                                    'depth_image_size_wh':[depth.shape[1],depth.shape[0]],
                                    'sam_image_transform':transform.tolist() if transform is not None else None,
                                    'score_margin':eligible[0]['final_score']-(eligible[1]['final_score'] if len(eligible)>1 else 0),
                                    'cleanup':cleanup,
                                    'reason':('dominant central candidate; contact deferred to scene fitting'
                                              if dominant_without_contact else 'strongest supported candidate'),
                                    'method':'relative DA3 depth, contour, continuity, local contact'})


def _build(args):
    import numpy as np
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('output directory is not empty')
    (out/'inputs').mkdir(parents=True)
    image = args.image.resolve()
    shutil.copyfile(image,out/'inputs/input.jpg')
    write(out/'stage_status.json', {'stage':'depth','status':'running'})
    start=time.perf_counter()
    if args.depth_source:
        source=args.depth_source.resolve()
        metadata=json.loads((source/'run.json').read_text())
        if metadata.get('input_sha256') and metadata['input_sha256'] != digest(image):
            raise ValueError('saved DA3 source belongs to a different image')
        verify_saved_file(source,metadata,'prediction.npz')
        shutil.copyfile(source/'prediction.npz',out/'inputs/prediction.npz')
        implementation='saved '+metadata.get('model','DA3')
    else:
        metadata=depth_live(image,out/'inputs',args.da3_weights)
        implementation=metadata['model']
    with np.load(out/'inputs/prediction.npz') as prediction:
        depth=prediction['depth']
        intrinsic=prediction['intrinsics'] if 'intrinsics' in prediction else None
        has_camera=(intrinsic is not None and intrinsic.shape==(1,3,3) and
                    np.isfinite(intrinsic).all() and intrinsic[0,0,0]>0 and intrinsic[0,1,1]>0)
        valid_depth=depth.ndim==3 and depth.shape[0]==1 and np.isfinite(depth).all() and (depth>0).any()
    from PIL import Image
    source_w, source_h = Image.open(image).size
    depth_h, depth_w = depth.shape[-2:] if depth.ndim == 3 else (0, 0)
    capability={'scale':'metric_m' if metadata.get('is_metric') is True else 'relative',
                'camera_intrinsics':bool(has_camera),'positive_finite_depth':bool(valid_depth),
                'source_image_size_wh':[source_w,source_h],
                'depth_image_size_wh':[depth_w,depth_h],
                'source_to_depth_xy':[[depth_w/source_w,0,0],[0,depth_h/source_h,0],[0,0,1]],
                'model':metadata.get('model'),'weight_sha256':metadata.get('weight_sha256')}
    write(out/'depth_capability.json',capability)
    if capability['scale']!='metric_m' or not has_camera or not valid_depth:
        raise ValueError('scene requires metric depth and camera intrinsics; see depth_capability.json')
    record(out,'depth',['inputs/input.jpg'],['inputs/prediction.npz','depth_capability.json'],
           implementation,'1',capability,time.perf_counter()-start,
           timing={'seconds': metadata.get('timing_s'), 'scope':
               'saved-source copy/validation' if args.depth_source else 'cold model load and inference'})
    write(out/'stage_status.json', {'stage':'segmentation','status':'running'})
    start=time.perf_counter()
    if args.segmentation_source:
        source=args.segmentation_source.resolve()
        metadata=json.loads((source/'run.json').read_text())
        if metadata.get('input_sha256') and metadata['input_sha256'] != digest(image):
            raise ValueError('saved SAM source belongs to a different image')
        verify_saved_file(source,metadata,'sam2_masks.npz')
        shutil.copyfile(source/'sam2_masks.npz',out/'sam2_masks.npz')
        implementation='saved '+metadata.get('model','SAM 2.1')
    else:
        metadata=segmentation_live(image,out,args.sam_weights)
        implementation=metadata['model']
    select_subject(out/'sam2_masks.npz',out/'inputs/prediction.npz',image,out)
    record(out,'segmentation',['inputs/input.jpg','inputs/prediction.npz'],['sam2_masks.npz','selection.json','raw_selected_mask.png','inputs/car_mask.png'],
           implementation,'1',{'model':metadata.get('model'),'weight_sha256':metadata.get('weight_sha256'),
                                'method':metadata.get('method')},time.perf_counter()-start,
           timing={'seconds': metadata.get('timing_s'), 'scope':
               'saved-source copy/selection' if args.segmentation_source else 'cold model load, inference and selection'})
    record(out,'observation',['inputs/input.jpg'],['inputs/prediction.npz','inputs/car_mask.png',
        'sam2_masks.npz','selection.json','raw_selected_mask.png','depth_capability.json'],
        'DA3 + SAM 2.1 Large','1',
        {'depth_stage':'stages/depth.json','segmentation_stage':'stages/segmentation.json'},
        check(out,'depth')['seconds']+check(out,'segmentation')['seconds'])
    if args.mesh or args.generate_mesh:
        from subject_mesh import build as build_mesh, verify as verify_mesh
        mesh_dir = out/'mesh'
        build_mesh(out/'inputs/input.jpg', out/'inputs/car_mask.png', mesh_dir,
                   saved_mesh=args.mesh, provider=args.mesh_provider, weights=args.mesh_weights)
        verify_mesh(mesh_dir)
        shutil.copyfile(mesh_dir/'car_shape.glb',out/'inputs/car_shape.glb')
        write(out/'bundle.json', {'schema':1,'inputs':{'image':'inputs/input.jpg','da3':'inputs/prediction.npz',
            'sam_car':'inputs/car_mask.png','hunyuan_mesh':'inputs/car_shape.glb'},
            'source_sha256':{'image':digest(out/'inputs/input.jpg'),'da3':digest(out/'inputs/prediction.npz'),
            'sam_car':digest(out/'inputs/car_mask.png'),'hunyuan_mesh':digest(out/'inputs/car_shape.glb')}})
        record(out,'downstream_bundle',['inputs/input.jpg','inputs/prediction.npz',
            'inputs/car_mask.png','selection.json'],['inputs/car_shape.glb','bundle.json'],
            'subject mesh bundle','1',{'mesh_sha256':digest(out/'inputs/car_shape.glb'), 'mesh_artifact': 'mesh/subject_mesh.json'},json.loads((mesh_dir/'subject_mesh.json').read_text())['timing_s']['total'])
    write(out/'stage_status.json', {'stage':'observation','status':'complete'})
    print(json.dumps({'observation':str(out),'bundle':str(out) if (args.mesh or args.generate_mesh) else None,
                      'selected_index':json.loads((out/'selection.json').read_text())['selected_index']}))


def build(args):
    try:
        return _build(args)
    except Exception as exc:
        out = args.output.resolve()
        if out.is_dir():
            try:
                status = json.loads((out/'stage_status.json').read_text())
            except (OSError, ValueError):
                status = {'stage': 'setup'}
            write(out/'stage_status.json', {'stage': status.get('stage', 'setup'),
                  'status': 'failed', 'error_type': type(exc).__name__, 'reason': str(exc)})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path,nargs='?')
    parser.add_argument('output',type=Path)
    parser.add_argument('--depth-source',type=Path)
    parser.add_argument('--segmentation-source',type=Path)
    parser.add_argument('--da3-weights',type=Path,default=DEFAULT_MODELS/'da3nested')
    parser.add_argument('--sam-weights',type=Path,default=DEFAULT_MODELS/'sam21large')
    parser.add_argument('--mesh',type=Path,help='reuse a saved GLB without inference')
    parser.add_argument('--generate-mesh',action='store_true')
    parser.add_argument('--mesh-provider',default='hunyuan3d21')
    parser.add_argument('--mesh-weights',type=Path,default=DEFAULT_MODELS/'hunyuan21')
    args=parser.parse_args()
    if args.image=='check':
        raise ValueError('use check ROOT STAGE')
    try:
        build(args)
    except Exception as exc:
        if args.output.is_dir():
            try:
                status=json.loads((args.output/'stage_status.json').read_text())
            except (OSError, ValueError):
                status={'stage':'setup'}
            write(args.output/'stage_status.json', {'stage':status.get('stage','setup'),'status':'failed',
                'error_type':type(exc).__name__,'reason':str(exc)})
        raise


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='check':
        try:
            print(json.dumps(check(Path(sys.argv[2]),sys.argv[3])))
        except Exception as exc:
            sys.exit(str(exc))
    else:
        main()
