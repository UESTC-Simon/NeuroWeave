"""Pre-B bridges, dense-voxel supervision and training-only descriptor gates."""

from collections import defaultdict
from itertools import combinations, product

import numpy as np
from disk_decode import archive, save
from disk_links import fold, midpoint, publish, check_done

SPACING = np.array([9., 9., 20.])
SMALL = 10_000


def bridges(short, volume, origin=(0, 0, 0)):
    """E3b shape and leg constraints, with IDs in the pre-B GASP namespace."""
    a, b = short['p1'], short['p2']
    end_a, end_b = short['xyz1_local'].astype(int), short['xyz2_local'].astype(int)
    d = np.linalg.norm((end_a - end_b) * SPACING, axis=1)
    fs = fold(midpoint(short) + origin)
    sa, sb = volume[a] < SMALL, volume[b] < SMALL
    usable = (volume[a] >= 200) & (volume[b] >= 200) & (d > 0) & (d <= 500)
    near = defaultdict(list)
    for j in np.flatnonzero(usable & (sa ^ sb)):
        small, big = (a[j], b[j]) if sa[j] else (b[j], a[j])
        near[int(small)].append((int(big), int(j)))
    for small, pairs in near.items():
        near[small] = sorted(pairs, key=lambda item: (d[item[1]], -short['b_short'][item[1]], item[1]))[:8]

    def endpoint(row, label):
        return end_a[row] if a[row] == label else end_b[row]

    sequence, legs, features, features_fold = [], [], [], []

    def add(left, u, middle, v, right):
        p, j = left
        q, k = right
        if p == q or fs[j] != fs[k] or (middle >= 0 and fs[middle] != fs[j]):
            return
        if p > q:
            p, q, j, k = q, p, k, j
            if v:
                u, v = v, u
        pa, pb = endpoint(j, p), endpoint(k, q)
        chord = (pb-pa)*SPACING
        span = np.linalg.norm(chord)
        if not 0 < span <= 5000 or fold(((pa+pb)//2 + origin)[None])[0] != fs[j]:
            return
        left_vec = (endpoint(j, u)-pa)*SPACING
        right_vec = (pb-endpoint(k, v or u))*SPACING
        alignment = np.dot(left_vec, right_vec)/(d[j]*d[k])
        features.append((span, min(d[j], d[k]), max(d[j], d[k]), d[middle] if v else np.nan,
                         alignment, np.dot(left_vec, chord)/(d[j]*span),
                         np.dot(right_vec, chord)/(d[k]*span), np.log1p(volume[u]+(volume[v] if v else 0)),
                         np.log1p(min(volume[p], volume[q])), np.log1p(max(volume[p], volume[q])),
                         short['b_short'][j], short['b_short'][k], short['b_short'][middle] if v else np.nan))
        sequence.append((p, u, v, q))
        legs.append((j, middle, k))
        features_fold.append(fs[j])

    for small, pairs in near.items():
        for left, right in combinations(pairs, 2):
            add(left, small, -1, 0, right)
    for j in np.flatnonzero(usable & sa & sb):
        for left, right in product(near.get(a[j], ()), near.get(b[j], ())):
            add(left, int(a[j]), int(j), int(b[j]), right)
    names = ('chord_nm', 'min_leg_nm', 'max_leg_nm', 'middle_nm', 'leg_alignment', 'left_vs_chord',
             'right_vs_chord', 'log_small_mass', 'log_min_big_mass', 'log_max_big_mass',
             'left_affinity', 'right_affinity', 'middle_affinity')
    return dict(sequence=np.asarray(sequence, np.int32).reshape(-1, 4),
                legs=np.asarray(legs, np.int32).reshape(-1, 3), fold=np.asarray(features_fold, np.uint8),
                X=np.asarray(features, np.float32).reshape(-1, len(names)), feature_names=np.asarray(names))


def dense_points(array, points):
    points = np.asarray(points, int).reshape(-1, 3)
    result = np.empty(len(points), array.dtype)
    chunks = np.asarray(getattr(array, 'chunks', array.shape)[:3])
    assert np.all(points >= 0) and np.all(points < np.asarray(array.shape[:3]))
    keys, inverse = np.unique(points//chunks, axis=0, return_inverse=True)
    ordered = np.argsort(inverse, kind='stable')
    for key, rows in zip(keys, np.split(ordered, np.flatnonzero(np.diff(inverse[ordered]))+1)):
        if not len(rows):
            continue
        lo = key*chunks
        sl = tuple(slice(a, b) for a, b in zip(lo, lo+chunks))
        result[rows] = array[sl][tuple((points[rows]-lo).T)]
    return result


def pair_classes(pool, gt, origin=(0, 0, 0)):
    ends = np.stack((pool['xyz1_local'], pool['xyz2_local']), axis=1).astype(int) + origin
    owners = dense_points(gt, ends.reshape(-1, 3)).reshape(-1, 2)
    y = np.where((owners > 0).all(axis=1), np.where(owners[:, 0] == owners[:, 1], 1, 2), 0)
    return y.astype(np.uint8), owners


def bridge_classes(routes, leg_cls, leg_owners):
    idx = routes['legs']
    present = idx >= 0
    status = leg_cls[idx.clip(min=0)]
    owners = leg_owners[idx.clip(min=0)].reshape(-1, 6)
    keep = np.repeat(present, 2, axis=1)
    different = (np.where(keep, owners, 0).max(axis=1) !=
                 np.where(keep, owners.astype(int), np.iinfo(np.int32).max).min(axis=1))
    known = (np.where(present, status, 1) > 0).all(axis=1)
    return np.where(known, np.where(different, 2, 1), 0).astype(np.uint8)


def descriptor_rows(pool, long=False):
    """Use deterministic domain eligibility so this stage fits no tree or probe."""
    use = pool['min_voxels'] >= 10_000
    if long:
        use &= pool['distance_squared_nm'] <= 800**2
    return dict(rows=np.flatnonzero(use), fold=fold(midpoint(pool)))


def training_tables(run, gt, include_r2r3):
    if check_done(run, 'e11_training_tables'):
        assert check_done(run, 'outer_fold_gates')
        return
    short = archive(run/'short_pool.npz')
    sizes = archive(run/'candidates/prediction_geometry.npz')['voxel_counts']
    route = bridges(short, sizes)
    save(run/'bridge_pool.npz', **route)
    expected = [run/'bridge_pool.npz']
    for branch in ('short', 'long'):
        pool = short if branch == 'short' else archive(run/'long_pool.npz')
        y, owner = pair_classes(pool, gt)
        path = run/(branch+'_training_labels.npz')
        save(path, y=y, endpoint_gt=owner)
        expected.append(path)
        if branch == 'short' or include_r2r3:
            gates = run/(branch+'_gates.npz')
            save(gates, **descriptor_rows(pool, long=branch == 'long'))
            expected.append(gates)
        if branch == 'short':
            labels = run/'bridge_training_labels.npz'
            save(labels, y=bridge_classes(route, y, owner))
            expected.append(labels)
    publish(run, 'outer_fold_gates', [p for p in expected if p.name.endswith('_gates.npz')],
            training_only=True, fitted_gate=False, selection='ge10k and optional R2/R3 at <=800 nm')
    publish(run, 'e11_training_tables', expected, training_only=True, classes={'unknown': 0, 'positive': 1, 'negative': 2})
