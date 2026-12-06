"""Bounded near-view RGB loop diagnostic. All poses map world to camera."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

if __package__:
    from . import room_video_floor_vo as vo
else:
    import room_video_floor_vo as vo

SCHEMA = 'pwm.room-video-loop-graph.v1'
# Fixed before running on the survey. Pixel thresholds refer to 320x240 inputs.
STRIDE, MIN_GAP, PER_QUERY, MAX_PAIRS = 5, 40, 2, 64
MIN_CORR, PEAK_MARGIN, NEAR_PX = .92, .08, 12
FLOOR_ERROR, MIN_LOOPS = .07, 3


def describe(rgb):
    # Dense 20x20 grayscale patches represented by 5x5 block averages.
    gray = rgb.mean(axis=2).reshape(60, 4, 80, 4).mean(axis=(1, 3))
    windows = np.lib.stride_tricks.sliding_window_view(gray, (5, 5))
    desc = windows.reshape(-1, 25).astype(np.float32)
    desc -= desc.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(desc, axis=1)
    desc /= np.maximum(norms[:, None], 1)
    desc[norms < 40] = 0
    y, x = np.indices(windows.shape[:2]).reshape(2, -1) * 4 + 10
    return desc, np.column_stack((x, y))


def peaks(scores, xy):
    best = scores.argmax(axis=1)
    corr = scores[np.arange(len(scores)), best]
    distant = np.max(np.abs(xy[None] - xy[best, None]), axis=2) > 8
    second = np.max(np.where(distant, scores, -1), axis=1)
    return best, (corr >= MIN_CORR) & (corr - second >= PEAK_MARGIN)


def rigid(x, y):
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    rotation = vt.T @ np.diag([1, np.linalg.det(vt.T @ u.T)]) @ u.T
    step = np.eye(3)
    step[:2, :2] = rotation
    step[:2, 2] = y.mean(0) - rotation @ x.mean(0)
    return step


def verify(a, b):
    da, xy = a
    db, _ = b
    anchors = np.flatnonzero(((xy[:, 0]-10) % 20 == 0) & ((xy[:, 1]-10) % 20 == 0))
    target, ok = peaks(np.einsum('ik,jk->ij', da[anchors], db), xy)
    reverse, rev_ok = peaks(np.einsum('ik,jk->ij', db[target], da), xy)
    ok &= rev_ok & (reverse == anchors)
    p, q = xy[anchors], xy[target]
    ok &= np.max(abs(p-q), axis=1) <= NEAR_PX
    upper = ok & (p[:, 1] < 110) & (q[:, 1] < 120)
    floor = ok & (p[:, 1] >= 150) & (q[:, 1] >= 150)
    evidence = dict(upper_matches=int(upper.sum()), floor_matches=int(floor.sum()))
    if (upper.sum() < 6 or np.ptp(p[upper, 0]) < 120 or floor.sum() < 8
            or np.ptp(p[floor, 0]) < 120 or np.ptp(p[floor, 1]) < 40):
        return dict(**evidence, reason='insufficient_distinctive_spatial_support')
    x, y = vo.ground_points(p[floor]), vo.ground_points(q[floor])
    step = rigid(x, y)
    errors = np.linalg.norm(x @ step[:2, :2].T + step[:2, 2] - y, axis=1)
    evidence['floor_p90_m'] = float(np.quantile(errors, .9))
    if evidence['floor_p90_m'] > FLOOR_ERROR:
        return dict(**evidence, reason='floor_rigidity')
    return dict(**evidence, reason='verified', step=step.tolist())


def candidates(images):
    thumbs, features = {}, {}
    for i in range(0, len(images), STRIDE):
        rgb = np.frombuffer(images[i], np.uint8).reshape(240, 320, 3)
        thumbs[i] = rgb.reshape(12, 20, 16, 20, 3).mean(axis=(1, 3))
        features[i] = describe(rgb)
    pairs = []
    for j in thumbs:
        scores = [(float(np.abs(thumbs[i]-thumbs[j]).mean()), i, j)
                  for i in thumbs if j-i >= MIN_GAP]
        pairs.extend(sorted(scores)[:PER_QUERY])
    return [dict(i=i, j=j, rgb_mae=s, **verify(features[i], features[j]))
            for s, i, j in sorted(pairs)[:MAX_PAIRS]]


def matrices(params):
    result = np.tile(np.eye(3), (len(params), 1, 1))
    c, s = np.cos(params[:, 2]), np.sin(params[:, 2])
    result[:, 0, 0], result[:, 1, 1] = c, c
    result[:, 1, 0], result[:, 0, 1] = s, -s
    result[:, :2, 2] = params[:, :2]
    return result


def corroborates(p, q, poses):
    # Transport an independent revisit across two short VO segments.
    di, dj = p['i'] - q['i'], p['j'] - q['j']
    if not (10 <= abs(di) <= 35 and 10 <= abs(dj) <= 35):
        return False
    predicted = (poses[p['j']] @ np.linalg.inv(poses[q['j']]) @ q['step']
                 @ poses[q['i']] @ np.linalg.inv(poses[p['i']]))
    error = predicted @ np.linalg.inv(p['step'])
    return (np.linalg.norm(error[:2, 2]) <= .25
            and abs(np.arctan2(error[1, 0], error[0, 0])) <= np.deg2rad(5))


def optimize(edges, proposals):
    original = [np.eye(3).tolist()] + [e['chained_world_to_camera'] for e in edges]
    selected = []
    for p in proposals:
        if p['reason'] != 'verified':
            continue
        if any(min(abs(a-b) for a in (p['i'], p['j']) for b in (q['i'], q['j'])) < 10
               for q in selected):
            p['reason'] = 'redundant_endpoint'
        else:
            selected.append(p)
    result = dict(poses=original, outcome='abstained_insufficient_loops')
    if any(v is None for v in original):
        return dict(result, outcome='abstained_incomplete_vo')
    supported = []
    for p in selected:
        p['witnesses'] = [[q['i'], q['j']] for q in selected
                          if corroborates(p, q, original)]
        if p['witnesses']:
            supported.append(p)
        else:
            p['reason'] = 'uncorroborated'
    selected = supported
    if len(selected) < MIN_LOOPS:
        return result
    constraints = [(k, k+1, e['step_world_to_camera']) for k, e in enumerate(edges)]
    constraints += [(p['i'], p['j'], p['step']) for p in selected]
    n = len(edges)
    i, j = np.array([c[:2] for c in constraints]).T
    steps = np.array([c[2] for c in constraints])
    initial = np.asarray(original)
    params = np.column_stack((initial[:, :2, 2], np.arctan2(initial[:, 1, 0], initial[:, 0, 0])))
    sigma = np.ones((len(i), 3)) * [.04, .04, .015]

    def residual(flat):
        poses = matrices(np.vstack(([0, 0, 0], flat.reshape(-1, 3))))
        rot = poses[j, :2, :2] @ poses[i, :2, :2].transpose(0, 2, 1)
        trans = poses[j, :2, 2] - (rot @ poses[i, :2, 2, None])[:, :, 0]
        delta = rot @ steps[:, :2, :2].transpose(0, 2, 1)
        return (np.column_stack((trans-steps[:, :2, 2],
                                 np.arctan2(delta[:, 1, 0], delta[:, 0, 0]))) / sigma).ravel()

    pattern = lil_matrix((3*len(i), 3*n))
    for k, pair in enumerate(zip(i, j)):
        for node in pair:
            if node:
                pattern[3*k:3*k+3, 3*node-3:3*node] = 1
    fit = least_squares(residual, params[1:].ravel(), jac_sparsity=pattern.tocsr(),
                        loss='soft_l1', max_nfev=100)
    errors = abs(fit.fun.reshape(-1, 3)).max(axis=1)
    result['max_standardized_residual'] = float(errors.max())
    if not fit.success or np.max(errors) > 3:
        return dict(result, outcome='abstained_inconsistent_graph')
    params[1:] = fit.x.reshape(-1, 3)
    return dict(result, outcome='loop_pose_diagnostic', poses=matrices(params).tolist())


def compute(vo_dir):
    if not vo.check(vo_dir)['passed']:
        raise ValueError('floor VO replay failed')
    artifact = vo_dir / 'artifact.json'
    record = json.loads(artifact.read_text())
    _, _, _, images, _ = vo.authenticated_source(Path(record['source_path']))
    proposals = candidates(images)
    graph = optimize(record['edges'], proposals)
    return dict(schema=SCHEMA, claim=vo.CLAIM, vo_path=str(vo_dir.resolve()),
                vo_sha256=vo.sha(artifact), frames=record['frames'],
                source_video_sha256=record['source_video_sha256'],
                thresholds={'stride_frames': STRIDE, 'minimum_frame_gap': MIN_GAP,
                            'candidates_per_query': PER_QUERY, 'maximum_pairs': MAX_PAIRS,
                            'minimum_patch_correlation': MIN_CORR,
                            'minimum_peak_margin': PEAK_MARGIN,
                            'maximum_match_motion_px': NEAR_PX,
                            'maximum_floor_p90_m': FLOOR_ERROR,
                            'minimum_corroborated_loops': MIN_LOOPS},
                limitations=['near-view matching can miss revisits from different headings',
                             'repeated room textures can remain ambiguous',
                             'internal graph residuals do not establish true metric accuracy'],
                proposals=proposals, **graph)


def check(vo_dir, artifact):
    try:
        actual = json.loads(artifact.read_text())
        return actual == compute(vo_dir)
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'check'])
    parser.add_argument('vo_dir', type=Path)
    parser.add_argument('artifact', type=Path)
    args = parser.parse_args()
    if args.command == 'check':
        passed = check(args.vo_dir, args.artifact)
        print(json.dumps(dict(passed=passed)))
        raise SystemExit(0 if passed else 1)
    record = compute(args.vo_dir)
    with args.artifact.open('x') as out:
        json.dump(record, out, sort_keys=True, allow_nan=False)
    print(record['outcome'])


if __name__ == '__main__':
    main()
