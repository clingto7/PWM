"""RGB floor-VO known-pose triangulation diagnostic for Issue #41.

This tests whether the continuous, metric, RGB-only VO trajectory supports
static multi-view geometry. It does not claim a navigable fused room.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.indoor_static import room_video_floor_vo as vo
from experiments.indoor_static import room_video_sfm as sfm

SCHEMA = 'pwm.room-video-known-pose-triangulation.v1'
CLAIM = 'rgb_vo_fixed_pose_sparse_triangulation_diagnostic_no_scene_claim'


def spatial_pose(planar: np.ndarray) -> np.ndarray:
    """Lift an upright planar world-to-camera pose into COLMAP xyz axes."""
    planar = np.asarray(planar, dtype=np.float64)
    if planar.shape != (3, 3) or not np.isfinite(planar).all():
        raise ValueError('VO planar pose must be finite 3x3')
    rotation = planar[:2, :2]
    if (not np.allclose(planar[2], [0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
        raise ValueError('VO planar pose is not a proper rigid transform')
    return np.array([[rotation[0, 0], 0.0, rotation[0, 1], planar[0, 2]],
                     [0.0, 1.0, 0.0, 0.0],
                     [rotation[1, 0], 0.0, rotation[1, 1], planar[1, 2]]])


def vo_camera_poses(record: dict, frames: list[dict]) -> list[np.ndarray]:
    sfm._vo_prior_positions(record, frames)
    poses = [spatial_pose(np.eye(3))]
    for edge in record['edges']:
        pose = np.asarray(edge.get('chained_world_to_camera'), dtype=np.float64)
        matrix = spatial_pose(pose)
        center = -matrix[:, :3].T @ matrix[:, 3]
        if not np.allclose(center[[0, 2]], edge['camera_center_m'], atol=1e-7, rtol=0):
            raise ValueError('VO chained pose center differs from declared edge center')
        poses.append(matrix)
    return poses


def _inputs(sfm_dir: Path, vo_dir: Path):
    sfm_dir, vo_dir = Path(sfm_dir).resolve(), Path(vo_dir).resolve()
    sfm_record = sfm.check(sfm_dir)
    vo_check = vo.check(vo_dir)
    if not vo_check.get('passed'):
        raise ValueError('VO independent check failed')
    vo_record = json.loads((vo_dir / 'artifact.json').read_text())
    frames = sfm_record['source']['frames']
    if (sfm_record['selection']['stride'] != 1 or len(frames) != 302
            or sfm_record['selection']['indices'] != list(range(302))
            or vo_record['frames'] != vo.frame_lineage(frames)):
        raise ValueError('known-pose source selection or frame lineage mismatch')
    models = [model for model in sfm_record['models']
              if model['registered_count'] == 302 and model['point3d_count'] > 0]
    if len(models) != 1:
        raise ValueError('expected one complete RGB match-source model')
    return sfm_dir, vo_dir, sfm_record, vo_record, models[0], vo_camera_poses(vo_record, frames)


def model_quality(model, image_names: list[str]) -> dict:
    if set(image.name for image in model.images.values() if image.has_pose) != set(image_names):
        raise ValueError('known-pose triangulation lacks a source image')
    points = list(model.points3D.values())
    errors = sorted(float(point.error) for point in points)
    if any(not math.isfinite(error) or error < 0 for error in errors):
        raise ValueError('triangulated point has invalid reprojection error')
    three_view = sum(point.track.length() >= 3 for point in points)
    per_image = {image.name: int(image.num_points3D) for image in model.images.values()}
    return {'registered_count': len(image_names), 'point3d_count': len(points),
            'three_view_point_count': three_view,
            'reprojection_error_median_px': float(np.median(errors)) if errors else None,
            'reprojection_error_p90_px': float(np.percentile(errors, 90)) if errors else None,
            'images_with_points': sum(count > 0 for count in per_image.values()),
            'per_image_point_count': {name: per_image[name] for name in image_names}}


def _pose_check(model, image_records: list[dict], poses: list[np.ndarray]) -> None:
    by_name = {image.name: image for image in model.images.values()}
    if set(by_name) != {entry['file'] for entry in image_records}:
        raise ValueError('triangulated image inventory mismatch')
    for entry, expected in zip(image_records, poses):
        actual = np.asarray(by_name[entry['file']].cam_from_world().matrix())
        if not np.allclose(actual, expected, atol=1e-6, rtol=0):
            raise ValueError('triangulated camera pose differs from RGB VO')


def _provenance(sfm_dir: Path, vo_dir: Path) -> dict:
    return {'sfm_directory': str(sfm_dir),
            'sfm_manifest_sha256': sfm.sha256(sfm_dir / 'manifest.json'),
            'vo_directory': str(vo_dir),
            'vo_manifest_sha256': sfm.sha256(vo_dir / 'manifest.json'),
            'vo_artifact_sha256': sfm.sha256(vo_dir / 'artifact.json')}


def run(sfm_dir: Path, vo_dir: Path, output: Path) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source, vo_source, sfm_record, _, model_record, poses = _inputs(sfm_dir, vo_dir)
    import pycolmap
    if pycolmap.__version__ != sfm.PYCOLMAP_VERSION:
        raise RuntimeError('pycolmap runtime version mismatch')
    base = pycolmap.Reconstruction(str(source / model_record['directory']))
    by_name = {image.name: image for image in base.images.values()}
    for entry, pose in zip(sfm_record['images'], poses):
        frame = base.frames[by_name[entry['file']].frame_id]
        frame.rig_from_world = pycolmap.Rigid3d(pose)
    _pose_check(base, sfm_record['images'], poses)
    options = pycolmap.IncrementalPipelineOptions(ba_use_gpu=False, num_threads=1,
        ba_refine_focal_length=False, ba_refine_principal_point=False,
        ba_refine_extra_params=False, use_prior_position=False)
    # COLMAP can change a database while loading matches. Never open the
    # independently hashed SfM input database as a mutable runtime handle.
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        match_database = Path(scratch) / 'matches.db'
        shutil.copy2(source / 'database.db', match_database)
        result = pycolmap.triangulate_points(base, str(match_database),
            str(source / 'images'), str(output / 'model'), clear_points=True,
            options=options, refine_intrinsics=False)
    result.write(str(output / 'model'))
    saved = pycolmap.Reconstruction(str(output / 'model'))
    _pose_check(saved, sfm_record['images'], poses)
    quality = model_quality(saved, [entry['file'] for entry in sfm_record['images']])
    record = {'schema': SCHEMA, 'status': 'complete', 'claim': CLAIM,
        'outcome': ('triangulation_diagnostic_complete' if quality['point3d_count'] > 0
                    else 'abstained_no_multiview_geometry'),
        'source': _provenance(source, vo_source),
        'runtime': {'pycolmap_version': pycolmap.__version__, 'device': 'cpu'},
        'pose_policy': 'RGB_floor_VO_fixed_upright_metric',
        'triangulation_policy': {'clear_existing_points': True, 'refine_intrinsics': False,
                                 'use_position_prior': False},
        'quality': quality, 'timing_s': {'total': time.perf_counter() - started}}
    record['outputs_sha256'] = sfm._inventory(output)
    (output / 'manifest.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    check(output)
    return record


def check(output: Path) -> dict:
    output = Path(output).resolve()
    record = json.loads((output / 'manifest.json').read_text())
    if (record.get('schema') != SCHEMA or record.get('status') != 'complete'
            or record.get('claim') != CLAIM or record.get('outputs_sha256') != sfm._inventory(output)):
        raise ValueError('known-pose artifact schema, status, claim, or hash mismatch')
    source = record.get('source', {})
    sfm_dir, vo_dir, sfm_record, _, _, poses = _inputs(
        Path(source['sfm_directory']), Path(source['vo_directory']))
    if source != _provenance(sfm_dir, vo_dir):
        raise ValueError('known-pose input provenance mismatch')
    import pycolmap
    if record.get('runtime') != {'pycolmap_version': sfm.PYCOLMAP_VERSION, 'device': 'cpu'}:
        raise ValueError('known-pose runtime mismatch')
    model = pycolmap.Reconstruction(str(output / 'model'))
    _pose_check(model, sfm_record['images'], poses)
    quality = model_quality(model, [entry['file'] for entry in sfm_record['images']])
    if (record.get('pose_policy') != 'RGB_floor_VO_fixed_upright_metric'
            or record.get('triangulation_policy') != {'clear_existing_points': True,
                'refine_intrinsics': False, 'use_position_prior': False}
            or record.get('quality') != quality
            or record.get('outcome') != ('triangulation_diagnostic_complete'
                if quality['point3d_count'] > 0 else 'abstained_no_multiview_geometry')):
        raise ValueError('known-pose triangulation summary mismatch')
    return {'schema': SCHEMA, 'passed': True, 'outcome': record['outcome'], 'quality': quality}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('sfm', type=Path)
    run_parser.add_argument('floor_vo', type=Path)
    run_parser.add_argument('output', type=Path)
    check_parser = sub.add_parser('check')
    check_parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.sfm, args.floor_vo, args.output)
                     if args.command == 'run' else check(args.output), sort_keys=True))


if __name__ == '__main__':
    main()
