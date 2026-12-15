"""Bounded, instance-conditioned K=2/4 sample generation with lazy dense truth."""

import numpy as np
from scipy.ndimage import map_coordinates

from anchor_e11 import POOL, SPACING, anchors_from_prediction, reduce_slab
from candidates_e11 import dense_points
from disk_decode import archive, save
from disk_links import publish, check_done, prediction

STEP = 650.
RADIUS = 350.
GRID_NM = 40.
K_VALUES = (2, 4)


def anchor_index(reader, shape):
    shape = np.asarray(shape)
    assert np.all(shape % POOL == 0)
    coarse = np.zeros(tuple(shape//POOL), np.uint32)
    offsets = np.zeros(coarse.shape, np.uint8)
    for start in range(0, shape[0], 32):
        stop = min(start+32, shape[0])
        block = reader(np.array([start, 0, 0]), np.r_[stop, shape[1:]])
        reduce_slab(np.ascontiguousarray(block, dtype=np.uint32), coarse[start//4:stop//4], offsets[start//4:stop//4])
    arrays = anchors_from_prediction(coarse, offsets)
    return dict(zip(('coordinate', 'direction', 'label', 'kind'), arrays))


def annotate(anchors, truth):
    coords = anchors['coordinate'].astype(int)
    owner = dense_points(truth, coords)
    kept = owner > 0
    return {**{key: value[kept] for key, value in anchors.items()}, 'gt': owner[kept]}


def materialize(prediction_reader, image_reader, truth_reader, shape, center, tangent, instance, owner, k):
    """Create tangent-aligned image/mask inputs and loss masks for one anchor."""
    if k not in K_VALUES:
        raise ValueError('E11 completion only permits K=2,4')
    tangent = np.asarray(tangent, float)
    reference = np.eye(3)[np.argmin(np.abs(tangent))]
    across = np.cross(tangent, reference)
    across /= np.linalg.norm(across)
    up = np.cross(tangent, across)
    longitudinal = np.arange(-560., 2640., GRID_NM)
    transverse = (np.arange(24) - 11.5) * GRID_NM
    d, x, y = np.meshgrid(longitudinal, transverse, transverse, indexing='ij')
    native = np.asarray(center) + (d[..., None]*tangent + x[..., None]*across + y[..., None]*up)/SPACING
    valid = ((native >= 0) & (native <= np.asarray(shape)-1)).all(axis=-1)
    points = np.clip(native, 0, np.asarray(shape)-1)
    lo = np.floor(points.reshape(-1, 3).min(axis=0)).astype(int)
    hi = np.ceil(points.reshape(-1, 3).max(axis=0)).astype(int)+1
    local = np.moveaxis(points - lo, -1, 0)
    pred = map_coordinates(prediction_reader(lo, hi), local, order=0, prefilter=False)
    image = map_coordinates(image_reader(lo, hi).astype(np.float32), local, order=1, prefilter=False)/255.
    truth = map_coordinates(truth_reader(lo, hi), local, order=0, prefilter=False)
    anchor = (pred == instance) & valid
    visible = anchor & (truth > 0) & (d <= 0)
    purity = float(np.mean(truth[visible] == owner)) if visible.any() else 0.
    window = (d >= 0) & (d <= STEP*k) & (x*x + y*y <= RADIUS**2) & valid
    supervise = (pred == 0) & window & (purity >= .90)
    target = supervise & (truth == owner)
    foreign = supervise & (truth > 0) & (truth != owner)
    inputs = np.stack((image, anchor, (pred > 0) & ~anchor & valid, window, valid), axis=0).astype(np.float32)
    return dict(inputs=inputs, target=target, supervise=supervise, foreign=foreign,
                anchor_purity=purity, native_xyz=native.astype(np.float32))


class TrainingSamples:
    """Build a lazy training reader inside an approved per-volume stage or worker."""

    def __init__(self, run, approved, seed):
        import zarr
        from e11_native import scope
        from workflow import check_scope

        check_scope(seed, approved)
        if run.resolve() != scope.RUNS/'full' or not check_done(run, 'completion_samples'):
            raise ValueError('Expected a sealed train_100 completion sample bank')
        self.index = archive(run/'completion_training_index.npz')
        pred, _, _, _ = prediction(run, run/'affinities.h5')
        self.prediction = pred.bridge.ROIReader(self.index['label_lookup'], []).labels
        self.image = zarr.open_array(str(scope.VAL/'data.zarr/img'), mode='r')
        self.truth = zarr.open_array(str(scope.VAL/'data.zarr/seg'), mode='r')

    def __len__(self):
        return len(self.index['gt'])*len(K_VALUES)

    def __getitem__(self, index):
        anchor, step = divmod(index, len(K_VALUES))

        def read_image(lo, hi):
            return self.image[tuple(slice(a,b) for a,b in zip(lo,hi)) + (0,)]

        def read_truth(lo, hi):
            return self.truth[tuple(slice(a,b) for a,b in zip(lo,hi))]

        row = [self.index[k][anchor] for k in ('coordinate', 'direction', 'label', 'gt')]
        return materialize(self.prediction, read_image, read_truth, self.truth.shape, *row, K_VALUES[step])


def make_completion_index(run, raw, truth):
    if check_done(run, 'completion_samples'):
        return
    pred, seg, index, regions = prediction(run, raw)
    volumes = archive(run/'fragment_volumes.npz')['volume']
    nsegs = int(regions.max()) + 1
    final, detached = seg.detach(regions, volumes, nsegs, seg.graph_edges(run/'gasp', len(regions)),
                                 np.empty((0, 2), np.int64))
    lut = pred.raw_lut(index['lookup'], final)
    # Only the prediction slabs are needed. Skip opening the sizable affinity arrays.
    reader = pred.bridge.ROIReader(lut, []).labels
    sealed = run/'completion_anchors.npz'
    if not sealed.exists():
        save(sealed, **anchor_index(reader, truth.shape))
    anchors = archive(sealed)
    path = run/'completion_training_index.npz'
    save(path, **annotate(anchors, truth), label_lookup=lut, steps=np.asarray(K_VALUES))
    publish(run, 'completion_samples', [sealed, path], anchor_segmentation='GASP then fixed B, no A links',
            b_detached_fragments=len(detached), radius_nm=RADIUS, step_nm=STEP, steps=list(K_VALUES),
            generated_on_demand=True, initial_anchors=len(anchors['label']))
