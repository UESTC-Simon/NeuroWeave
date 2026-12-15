"""Read native XYZ crops, using reviewed HDF5 chunk and Zarr readers."""

from functools import lru_cache
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np

from gapnet_contract import (BACKBONE, GASP, OUT, PATCH, RUN, SHAPE, VAL, load,
                             read, row_hash, sha, source, space)

POOL_KEYS = ("p1", "p2", "xyz1_local", "xyz2_local", "min_voxels")


def box(lo, hi):
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def spatial_rows(pool, rows):
    mid = (pool["xyz1_local"][rows].astype(np.int64) + pool["xyz2_local"][rows]) // 2
    return rows[np.lexsort((rows, mid[:, 2] // 48, mid[:, 1] // 64, mid[:, 0] // 32))]


def shard_map(path):
    import h5py

    chunks = Path(str(path) + ".chunks").resolve(strict=True)
    result = []
    with h5py.File(path, "r") as handle:
        aff = handle["main"]
        if not aff.is_virtual or aff.shape != (6, *SHAPE) or aff.dtype != np.float16:
            raise ValueError(f"Unexpected VDS layout: {path}")
        for item in aff.virtual_sources():
            name = (path.parent / item.file_name).resolve(strict=True)
            left, right = item.vspace.get_select_bounds()
            if (name.parent != chunks or item.dset_name != "main" or
                (left[0], right[0]) != (0, 5) or left[2:] != (0, 0) or
                right[2:] != (SHAPE[1] - 1, SHAPE[2] - 1)):
                raise ValueError(f"Invalid VDS source: {name}")
            lo, hi = left[1], right[1] + 1
            with h5py.File(name, "r") as physical:
                d = physical["main"]
                if d.is_virtual or d.shape != (6, hi - lo, *SHAPE[1:]) or d.dtype != np.float16:
                    raise ValueError(f"Invalid physical affinity tile: {name}")
            result.append((lo, hi, name))
    result.sort()
    if (len(result) != 24 or result[0][0] != 0 or result[-1][1] != SHAPE[0] or
        any(a[1] != b[0] for a, b in zip(result, result[1:]))):
        raise ValueError("Affinity shards do not partition native X")
    return result


def volume_paths(seed):
    if seed != 100:
        run, data = source(seed)
        return run / "gasp", run / "affinities.h5", data / "data.zarr/img"
    aff = (RUN / BACKBONE / "grn3/raw/grn3_step5000/test_grn3_step5000/seed100" /
           "raw_x8_ch0-1-2-3-4-5_chunked-raw_cs128x3000x3000.h5")
    return RUN / GASP / "grn3_raw/gasp", aff, VAL / "data.zarr/img"


def provenance(seed):
    gasp, aff, image = volume_paths(seed)
    files = [gasp / "fragment_index.npz", gasp / "variants/inverse_offset/labels/beta_0.675.npy",
             aff, image / ".zarray"]
    if seed != 100:
        run, _ = source(seed)
        files += [run / "affinity_complete.json", run / "candidates_done.json"]
    return {str(f): sha(f) for f in files}


class Volume:
    def __init__(self, seed):
        from affinity_bridge import BlockReader, ROIReader
        from numcodecs import blosc
        import zarr

        self.gasp, aff, image = volume_paths(seed)
        raw = load(self.gasp / "fragment_index.npz", ["lookup"])["lookup"]
        labels = np.load(self.gasp / "variants/inverse_offset/labels/beta_0.675.npy", allow_pickle=False)
        if raw[0] != 0 or len(labels) != raw.max():
            raise ValueError("GASP ID namespace mismatch")
        self.lut = np.zeros(raw.size, dtype=np.uint32)
        fg = raw != 0
        self.lut[fg] = labels[raw[fg] - 1] + 1
        self.shards = ROIReader(self.lut, shard_map(aff))
        self.shards.aff = BlockReader(768 * 2**20)
        self.shards.pred = BlockReader(256 * 2**20)
        blosc.set_nthreads(1)
        self.em = zarr.open_array(str(image), mode="r")
        if self.em.shape != (*SHAPE, 1) or self.em.dtype != np.uint8:
            raise ValueError(f"Unexpected EM axes or dtype: {image}")
        self.chunks = np.asarray(self.em.chunks[:3])
        self.em_chunk = lru_cache(maxsize=24)(self.read_em_chunk)

    def read_em_chunk(self, key):
        origin = np.array(key) * self.chunks
        return self.em[(*box(origin, origin + self.chunks), 0)]

    def image(self, lo, hi):
        dst = np.empty(tuple(hi-lo), np.uint8)
        for key in product(*(range(a, b+1) for a, b in zip(lo//self.chunks, (hi-1)//self.chunks))):
            start = np.array(key)*self.chunks
            a, b = np.maximum(lo, start), np.minimum(hi, start+self.chunks)
            dst[box(a-lo, b-lo)] = self.em_chunk(key)[box(a-start, b-start)]
        return dst

    def labels(self, lo, hi):
        dst = np.empty(tuple(hi-lo), np.uint32)
        for slab in range(lo[0] // 32, (hi[0] - 1) // 32 + 1):
            origin = np.array([slab * 32, 0, 0])
            a, b = lo.copy(), hi.copy()
            a[0], b[0] = max(a[0], origin[0]), min(b[0], origin[0] + 32)
            path = self.gasp / "fragments" / f"slab_{slab:03d}.h5"
            self.shards.pred.copy(path, origin, a, b, dst, lo, lut=self.lut)
        return dst

    def affinities(self, lo, hi):
        return self.shards.affinities(lo, hi)


def crop(reader, first, second, p1, p2, patch=PATCH, shape=SHAPE):
    patch, shape = np.asarray(patch), np.asarray(shape)
    first, second = np.asarray(first, np.int64), np.asarray(second, np.int64)
    if ((first < 0) | (second < 0) | (first >= shape) | (second >= shape)).any() or p1 == p2 or min(p1, p2) == 0:
        raise ValueError("Invalid candidate endpoint or GASP ID")
    origin = (first + second) // 2 - patch // 2
    if (np.minimum(first, second) < origin).any() or (np.maximum(first, second) >= origin + patch).any():
        raise ValueError("Candidate endpoints fall outside native crop")
    lo, hi = np.maximum(origin, 0), np.minimum(origin + patch, shape)
    dst = box(lo - origin, hi - origin)
    em = np.pad(reader.image(lo, hi), tuple(zip(lo - origin, origin + patch - hi)), mode="edge")
    aff = np.zeros((6, *patch), np.float16)
    aff[(slice(None), *dst)] = reader.affinities(lo, hi)
    labels = reader.labels(lo, hi)
    if labels[tuple(first-lo)] != p1 or labels[tuple(second-lo)] != p2:
        raise ValueError("Candidate endpoint is outside its recorded GASP segment")
    masks = np.zeros(tuple(patch), np.uint8)
    masks[dst] = np.select((labels == p1, labels == p2, labels != 0), (1, 2, 4), 0)
    return em, aff, masks


def get_crop(reader, pool, row):
    return crop(reader, *(pool[k][row] for k in ("xyz1_local", "xyz2_local", "p1", "p2")))


def directory(seed):
    return OUT / ("val" if seed == 100 else f"seed{seed}")


def pool_from_cache(seed):
    return load(directory(seed) / "rows.npz")


def verify_outputs(run, receipt, filenames):
    expected = read(run / receipt)["outputs"]
    for name in filenames:
        if sha(run / name) != expected[name]:
            raise ValueError(f"Sealed input digest mismatch: {name}")


def uncached_volumes(seed, rows, pool):
    """Return compact host buffers in caller order, extracting uncached rows spatially."""
    import h5py

    current = pool_from_cache(seed)
    positions = {int(row): i for i, row in enumerate(rows)}
    data = tuple(np.empty((len(rows), *shape), dtype=dtype) for shape, dtype in (
        (PATCH, np.uint8), ((6, *PATCH), np.float16), (PATCH, np.uint8)))
    remaining = set(positions)
    for shard in sorted(directory(seed).glob("patches_*.h5")):
        with h5py.File(shard, "r") as handle:
            shard_rows = handle["rows"][:]
            if handle.attrs["row_hash"] != row_hash(shard_rows):
                raise ValueError(f"Corrupt cache row map: {shard}")
            use = [(src, positions[int(row)]) for src, row in enumerate(shard_rows) if int(row) in remaining]
            if use:
                src, dst = np.asarray(use).T
                for name, target in zip(("em", "aff", "masks"), data):
                    target[dst] = handle[name][src]
                remaining.difference_update(int(shard_rows[i]) for i in src)
    if remaining:
        reader = Volume(seed)
        for index, row in enumerate(current["rows"]):
            if int(row) not in remaining:
                continue
            if index % 128 == 0:
                space()
            for target, values in zip(data, get_crop(reader, pool, int(row))):
                target[positions[int(row)]] = values
        if not remaining.issubset(set(current["rows"].tolist())):
            raise ValueError("Requested patches outside the frozen crop manifest")
    return data


def cache(seed, pool, rows, limit=None):
    import h5py

    from gapnet_contract import SPEC

    out = directory(seed)
    reader = Volume(seed)
    tick = monotonic()
    stored = 0
    for start in range(0, len(rows) if limit is None else min(limit, len(rows)), 16):
        batch = rows[start:start+16]
        destination = out / f"patches_{start:06}.h5"
        if destination.exists():
            stored += len(batch)
            continue
        ceiling = SPEC["max_cache_gib"] * 2**30 // 3
        current = sum(p.stat().st_size for p in out.glob("patches_*.h5"))
        bound = int(len(batch) * np.prod(PATCH) * 15 + 2**20)
        if current + bound > ceiling:
            break
        space(bound)
        values = tuple(np.stack(x) for x in zip(*(get_crop(reader, pool, int(row)) for row in batch)))
        pending = destination.with_suffix(".part")
        try:
            with h5py.File(pending, "w") as f:
                f["rows"] = batch
                f.attrs["row_hash"] = row_hash(batch)
                for name, value in zip(("em", "aff", "masks"), values):
                    f.create_dataset(name, data=value, chunks=(1, *value.shape[1:]), compression="lzf",
                                     shuffle=True, fletcher32=True)
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
        stored += len(batch)
        if start % 256 == 0:
            print(f"cache {seed}: {stored}/{len(rows)} after {monotonic()-tick:.1f}s", flush=True)
    return dict(seed=seed, cached=stored, total=len(rows), seconds=monotonic()-tick,
                bytes=sum(p.stat().st_size for p in out.glob("patches_*.h5")))
