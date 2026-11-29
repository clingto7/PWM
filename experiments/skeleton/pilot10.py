"""Score the selected ten-image engineering pilot without a holdout claim.

Usage: pilot10.py DATASET IMAGES RUNS REVIEWS OUTPUT

RUNS contains one automatic-chain directory per scene ID. REVIEWS is JSON:
{ "scenes": { "220": { "subject": true, "support": true,
  "contact": true, "proxy_video": true, "state_transition": true,
  "notes": "...", "annotation": "/path/to/manual-mask.json" } } }
Manual annotations use evaluation.py's subject_runs_y_x0_x1 schema and are
never passed into a pipeline run.
"""
import argparse
import json
from pathlib import Path

from stage_contracts import digest

REVIEW_GATES = ('subject', 'support', 'contact', 'proxy_video', 'state_transition')


def _runs_to_source_mask(reference, width, height):
    import numpy as np
    from PIL import Image
    mask = np.zeros((height, width), dtype=np.uint8)
    for y, x0, x1 in reference:
        if not (0 <= y < height and 0 <= x0 < x1 <= width):
            raise ValueError('manual subject runs leave source image bounds')
        mask[y, x0:x1] = 1
    return mask


def _runs_to_mask(runs, shape):
    import numpy as np
    mask = np.zeros(shape, dtype=bool)
    for y, x0, x1 in runs:
        if not (0 <= y < shape[0] and 0 <= x0 < x1 <= shape[1]):
            raise ValueError('projection runs leave output image bounds')
        mask[y, x0:x1] = True
    return mask


def _iou(a, b):
    import numpy as np
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def score(dataset, images, runs, reviews):
    import numpy as np
    from PIL import Image
    from automatic_chain import check as chain_check

    scenes = dataset.get('scenes', [])
    if dataset.get('schema') != 1 or len(scenes) != 10 or dataset.get('eligible_count') != 10:
        raise ValueError('pilot requires exactly ten pinned eligible scenes')
    if len({item['id'] for item in scenes}) != 10:
        raise ValueError('pilot scene IDs must be unique')
    rows = []
    for item in scenes:
        row = {'id': item['id'], 'image': item['filename'], 'sha256': item['sha256'],
               'technical_accounted': False, 'quality_pass': False, 'metrics': {}}
        try:
            image = images/item['filename']
            if digest(image) != item['sha256']:
                raise ValueError('image SHA differs from pinned pilot dataset')
            with Image.open(image) as source:
                if list(source.size) != item['size_wh']:
                    raise ValueError('image dimensions differ from pinned pilot dataset')
            root = runs/item['id']
            chain = json.loads((root/'chain.json').read_text())
            if chain.get('inputs', {}).get('image') != item['sha256']:
                raise ValueError('saved run input differs from pinned pilot image')
            if chain.get('status') not in ('complete', 'failed'):
                raise ValueError('saved run has no terminal status')
            failure = chain.get('failure', {})
            if chain['status'] == 'failed' and not failure.get('reason'):
                raise ValueError('failed run has no diagnostic reason')
            row['chain_status'] = chain['status']
            row['failed_stage'] = failure.get('stage') if chain['status'] == 'failed' else None
            row['failure_reason'] = failure.get('reason') if chain['status'] == 'failed' else None
            row['metrics']['total_seconds'] = chain.get('timings_s', {}).get('total')
            row['metrics']['stage_seconds'] = chain.get('timings_s', {})
            if chain['status'] != 'complete':
                row['technical_accounted'] = True
                rows.append(row)
                continue
            checked = chain_check(root)
            if checked.get('status') != 'complete':
                raise ValueError('read-only chain check failed')
            row['technical_accounted'] = True
            semantic = checked.get('semantic_check', {}).get('metrics', {})
            row['metrics']['contact_fit_rms_m'] = semantic.get('contact_fit_rms_m')
            row['metrics']['contact_penetration_m'] = semantic.get('max_penetration_m')
            review = reviews.get('scenes', {}).get(item['id'], {})
            row['review'] = {key: review.get(key) for key in REVIEW_GATES}
            row['review_notes'] = review.get('notes')
            annotation_path = review.get('annotation')
            if annotation_path:
                annotation = json.loads(Path(annotation_path).read_text())
                if annotation.get('schema') != 1 or not annotation.get('subject_runs_y_x0_x1'):
                    raise ValueError('manual subject annotation missing pixel runs')
                projection = json.loads((root/'automatic/run/initial_projection.json').read_text())
                width, height = item['size_wh']
                source_mask = _runs_to_source_mask(annotation['subject_runs_y_x0_x1'], width, height)
                with Image.open(root/'automatic/run/instance_id/0000.png') as rendered_image:
                    target_size = rendered_image.size
                reference = np.asarray(Image.fromarray(source_mask).resize(target_size, Image.Resampling.NEAREST)) > 0
                shape = (target_size[1], target_size[0])
                detected = _runs_to_mask(projection['reference_runs_y_x0_x1'], shape)
                rendered = _runs_to_mask(projection['rendered_runs_y_x0_x1'], shape)
                row['metrics']['detection_iou'] = _iou(reference, detected)
                row['metrics']['render_iou'] = _iou(reference, rendered)
                row['annotation_sha256'] = digest(Path(annotation_path))
            row['quality_pass'] = (all(review.get(key) is True for key in REVIEW_GATES)
                                   and annotation_path is not None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row['evaluation_error'] = str(exc)
        rows.append(row)
    technical = sum(row['technical_accounted'] for row in rows)
    quality = sum(row['quality_pass'] for row in rows)
    return {'schema': 1, 'scope': 'selected ten-image engineering pilot, not blind generalization',
            'eligible': 10, 'technical_accounted': technical,
            'quality_passes': quality, 'passed': technical == 10 and quality >= 8,
            'scenes': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('images', type=Path)
    parser.add_argument('runs', type=Path)
    parser.add_argument('reviews', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.dataset.read_text()), args.images, args.runs,
                   json.loads(args.reviews.read_text()))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'passed': result['passed'], 'technical_accounted': result['technical_accounted'],
                      'quality_passes': result['quality_passes']}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
