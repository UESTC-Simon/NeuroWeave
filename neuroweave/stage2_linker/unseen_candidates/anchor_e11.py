"""Prediction-only anchor geometry carried over from the E10 oracle.

E10 local_oracle.py binds this geometry to a validation-only runtime. E11 uses
these kernels independently of the E10 data guards, I/O and truth scoring.
"""

from itertools import product
import multiprocessing as mp

from numba import njit
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

SPACING = np.array([9., 9., 20.])
POOL = np.array([4, 4, 2])
COARSE_SPACING = SPACING * POOL
TILE = np.array([100, 100, 100])
HALO = 14
NEIGHBORS = np.array([xyz for xyz in product((-1, 0, 1), repeat=3) if xyz != (0, 0, 0)])
_radius_points = np.array(list(product(range(-8, 9), range(-8, 9), range(-7, 8))))
_radius_distance = np.linalg.norm(_radius_points * COARSE_SPACING, axis=1)
_radius_order = np.argsort(_radius_distance, kind='stable')
_radius_order = _radius_order[_radius_distance[_radius_order] <= 300]
RADIUS_OFFSETS = _radius_points[_radius_order]
RADIUS_DISTANCE = _radius_distance[_radius_order]
ANCHOR_INPUT = None


@njit
def reduce_slab(pred, coarse, offsets):
    for i in range(coarse.shape[0]):
        for j in range(coarse.shape[1]):
            for k in range(coarse.shape[2]):
                values = pred[4*i:4*i+4, 4*j:4*j+4, 2*k:2*k+2]
                candidate, vote = 0, 0
                distinct = False
                for x in range(4):
                    for y in range(4):
                        for z in range(2):
                            value = values[x, y, z]
                            if value == 0:
                                continue
                            if vote == 0:
                                candidate, vote = value, 1
                            elif candidate == value:
                                vote += 1
                            else:
                                distinct = True
                                vote -= 1
                if candidate == 0:
                    continue
                if distinct:
                    best = 0
                    for x in range(4):
                        for y in range(4):
                            for z in range(2):
                                value = values[x, y, z]
                                if value == 0:
                                    continue
                                count = np.count_nonzero(values == value)
                                if count > best or (count == best and value < candidate):
                                    candidate, best = value, count
                coarse[i, j, k] = candidate
                best_distance = 1000.
                for x in range(4):
                    for y in range(4):
                        for z in range(2):
                            if values[x, y, z] != candidate:
                                continue
                            distance = ((x-1.5)**2 + (y-1.5)**2)*81 + (z-.5)**2*400
                            if distance < best_distance:
                                offsets[i, j, k] = x*8 + y*2 + z


def terminal_trace(skeleton, degree, leaf):
    point = leaf.copy()
    previous = None
    first = None
    length = 0.
    while length <= 1300:
        if previous is not None and degree[tuple(point)] != 2:
            return first, bool(degree[tuple(point)] >= 3)
        crop = tuple(slice(p-1, p+2) for p in point)
        neighbors = np.argwhere(skeleton[crop]) + point - 1
        other = np.any(neighbors != point, axis=1)
        if previous is not None:
            other &= np.any(neighbors != previous, axis=1)
        candidates = neighbors[other]
        if len(candidates) != 1:
            break
        nxt = candidates[0]
        length += np.linalg.norm((nxt-point)*COARSE_SPACING)
        previous, point = point, nxt
        if first is None or length <= 300:
            first = point.copy()
    return first, False


@njit
def leaf_radius(mask, point):
    for j in range(len(RADIUS_OFFSETS)):
        x, y, z = point + RADIUS_OFFSETS[j]
        if (x < 0 or y < 0 or z < 0 or x >= mask.shape[0] or y >= mask.shape[1] or
                z >= mask.shape[2] or not mask[x, y, z]):
            return RADIUS_DISTANCE[j]
    return np.inf


def skeleton_tile(origin):
    volume, offsets = ANCHOR_INPUT
    coordinates, directions, labels, categories = [], [], [], []
    shape = np.asarray(volume.shape)
    origin = np.array(origin)
    lo, hi = np.maximum(0, origin-HALO), np.minimum(shape, origin+TILE+HALO)
    field = volume[tuple(slice(a, b) for a, b in zip(lo, hi))]
    for label, box in enumerate(ndimage.find_objects(field), start=1):
        if box is None:
            continue
        lower = np.array([s.start for s in box]) + lo
        upper = np.array([s.stop for s in box]) + lo
        if np.any(upper <= origin) or np.any(lower >= origin+TILE):
            continue
        mask = np.pad(field[box] == label, 1)
        skeleton = skeletonize(mask, method='lee')
        points = np.argwhere(skeleton)
        neighbors = points[:, None] + NEIGHBORS
        local_degree = skeleton[tuple(neighbors.transpose(2, 0, 1))].sum(axis=1)
        leaf = points[local_degree == 1]
        global_leaf = leaf + lower - 1
        safe = np.all((global_leaf >= origin) & (global_leaf < origin+TILE), axis=1)
        safe &= np.all((global_leaf >= 5) & (global_leaf < shape-5), axis=1)
        if not safe.any():
            continue
        degree = np.zeros(skeleton.shape, np.uint8)
        degree[tuple(points.T)] = local_degree
        for point, center in zip(leaf[safe], global_leaf[safe]):
            radius = leaf_radius(mask, point)
            if radius > 300:
                continue
            inside, side = terminal_trace(skeleton, degree, point)
            if inside is None or (radius > 180 and not side):
                continue
            delta = (point-inside)*COARSE_SPACING
            off = int(offsets[tuple(center)])
            native = center*POOL + [off//8, off//2 % 4, off%2]
            coordinates.append(native)
            directions.append(delta/np.linalg.norm(delta))
            labels.append(label)
            categories.append(int(radius <= 180) + 2 * side)
    return coordinates, directions, labels, categories


def anchors_from_prediction(volume, offsets):
    global ANCHOR_INPUT
    ANCHOR_INPUT = volume, offsets
    origins = list(product(*(range(0, n, k) for n, k in zip(volume.shape, TILE))))
    accum = ([], [], [], [])
    leaf_radius(np.zeros((1, 1, 1), bool), np.zeros(3, np.int64))
    with mp.get_context('fork').Pool(3) as executor:
        for tile, block in enumerate(executor.imap(skeleton_tile, origins)):
            for values, new in zip(accum, block):
                values.extend(new)
            if tile % 32 == 0:
                print('Skeleton tile', tile, '/', len(origins), 'anchors', len(accum[2]), flush=True)
    ANCHOR_INPUT = None
    return tuple(np.asarray(values) for values in accum)
