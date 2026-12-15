#!/usr/bin/env python3
"""从 seed101 封存资产导出压缩 XYZ 标签。默认仅读取并在内存测试。
Python 3.11, numpy, h5py, zarr 2.x, numcodecs。无需骨架、网络权重或 GPU。
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

ROOT = Path("/202608/202608/haojiang/NISB")
SHAPE = (3000, 3000, 1350)
SEALS = ("8e0934d45f50d515b45621521536cf51ad72405f6562fe5a8a9e9a3b2d8a62b5",
         "b4e5e6d082cfcbc41af5167d05a3e1b1475b57f7b4e296c64f2c77b0c3f282e8")
LUT_HASH = "2804efba2e90b73009cdb538e8f6ebc665737dde5f2af9bd617d44eb4fe2cb8c"
VOLUME = {"base": "2869ccf46cfc18d9f9dcb557a10bf934b37f162d51ab03e13c8f923aee19459f", "m2": "3959c61ffbde1201bfe6c390e52ac641400ea3f6896fb958ce2e8255e0d845ec"}


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def checked(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 校验失败 {path}")
    return io.BytesIO(data)


class Frozen:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        d = root / "runs/pytc_grn3_frozen_test_20261123/decode"
        self.spatial = d / "fragments"
        self.counts = root / "runs/pytc_ab_frozen_test_20261126/fragment_volumes"
        m = root / "runs/nisb_e13v3_m2_frozen_test_20261212"
        first = json.load(checked(d / "segmentation_fixed_before_first_test_GT.json", SEALS[0]))
        second = json.load(checked(m / "segmentation_fixed_before_test_GT.json", SEALS[1]))
        self.hashes = {v["path"]: v["sha256"] for v in first["files"]}
        self.hashes.update(second["reference_hashes"])
        self.hashes.update(second["hashes"])
        for folder, suffix in ((self.spatial, "h5"), (self.counts, "npz")):
            expected = {folder / f"slab_{i:03d}.{suffix}" for i in range(94)}
            require(set(folder.glob(f"slab_*.{suffix}")) == expected, folder)
        with np.load(self.read(d / "fragment_index.npz"), allow_pickle=False) as index:
            self.lookup = index["lookup"]
            np.testing.assert_array_equal(self.lookup[index["vertices"]], np.arange(1, 101083))
        require(self.lookup[0] == 0 and self.lookup.max() == 101082, "fragment_index")
        if model == "base":
            regions = np.load(self.read(d / "regions_frozen.npy"), allow_pickle=False)
            lut = np.r_[0, regions.astype(np.int64) + 1]
        else:
            with np.load(checked(m / "e13v3_m2_prediction.npz", LUT_HASH), allow_pickle=False) as z:
                lut = z["ab_lut"]
        require(lut.shape == (101083,) and lut[0] == 0 and lut[1:].min() > 0
                and lut.max() <= 65535 and lut.dtype.kind in "iu", "LUT")
        self.lut = lut.astype("<u2")
        self.raw_map = self.lut[self.lookup]

    def read(self, path):
        return checked(path, self.hashes[str(ROOT / path.relative_to(self.root))])

    def slab(self, i, sample=False):
        # NPZ 的 ids 从 0 开始。HDF5 主数据经 lookup 转成从 1 开始的片段编号。
        with np.load(self.read(self.counts / f"slab_{i:03d}.npz"), allow_pickle=False) as z:
            ids, counts = z["ids"], z["counts"]
        with h5py.File(self.read(self.spatial / f"slab_{i:03d}.h5"), "r") as f:
            ds = f["main"]
            require(ds.shape == (min(32, SHAPE[0] - 32*i), *SHAPE[1:]), ds.shape)
            require(ds.dtype == np.dtype("uint32"), ds.dtype)
            raw = ds[:2, 1400:1528, 600:728] if sample else ds[:]
        dense = self.lookup[raw]
        require(np.count_nonzero(raw) == np.count_nonzero(dense), "未登记片段")
        if sample:
            require(np.isin(np.unique(dense[dense > 0]) - 1, ids).all(), i)
        else:
            freq = np.bincount(dense.ravel(), minlength=101083)[1:]
            np.testing.assert_array_equal(np.flatnonzero(freq), ids)
            np.testing.assert_array_equal(freq[ids], counts)
        data = self.raw_map[raw]
        np.testing.assert_array_equal(data, self.lut[dense])
        return data


def create(target, fmt, shape, chunks):
    if fmt == "h5":
        handle = h5py.File(target, "w" if isinstance(target, io.BytesIO) else "x")
        array = handle.create_dataset("main", shape, dtype="<u2", chunks=chunks,
                                      compression="gzip", compression_opts=4, shuffle=True)
    else:
        import zarr
        from numcodecs import Blosc
        require(zarr.__version__.startswith("2."), "需要 zarr 2.x")
        handle = None
        array = zarr.open_array(target, mode="w-", shape=shape, chunks=chunks,
                                dtype="<u2", compressor=Blosc(cname="zstd", clevel=5,
                                                            shuffle=Blosc.BITSHUFFLE))
    array.attrs["axes"] = "xyz"
    array.attrs["voxel_size_nm"] = [9, 9, 20]
    return handle, array


def reopen(target, fmt):
    if fmt == "h5":
        handle = h5py.File(target, "r")
        return handle, handle["main"]
    import zarr
    return None, zarr.open_array(target, mode="r")


def dry(source, fmt):
    # 非连续样本只用于验证读写路径。绝不创建磁盘文件。
    import zarr
    blocks = [source.slab(i, True) for i in (0, 47, 93)]
    sample = np.concatenate(blocks)
    target = io.BytesIO() if fmt == "h5" else zarr.storage.MemoryStore()
    handle, array = create(target, fmt, sample.shape, (2, 64, 64))
    try:
        for i, block in enumerate(blocks):
            array[i*2:i*2+2] = block
    finally:
        if handle is not None:
            handle.close()
    handle, array = reopen(target, fmt)
    try:
        np.testing.assert_array_equal(array[:], sample)
    finally:
        if handle is not None:
            handle.close()
    return dict(dry_run=True, model=source.model, format=fmt, slabs=[0, 47, 93],
                elements=int(sample.size), nonzero=int(np.count_nonzero(sample)),
                equal=True, output_files=0)

def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def artifact_hash(path):
    if path.is_file():
        return file_hash(path)
    # Zarr v2 目录摘要。按相对 POSIX 路径排序，逐行哈希 sha256<两个空格>路径<LF>。
    digest = hashlib.sha256()
    for p in sorted((p for p in path.rglob("*") if p.is_file()),
                    key=lambda p: p.relative_to(path).as_posix()):
        digest.update(f"{file_hash(p)}  {p.relative_to(path).as_posix()}\n".encode())
    return digest.hexdigest()


def export(source, fmt, path):
    require(not path.is_symlink(), path)
    path = path.resolve()
    require(path.parent.is_dir() and not path.exists(), "目标必须是现有目录下的新路径")
    require(path.suffix == "." + fmt, "输出扩展名不匹配")
    require(not path.is_relative_to(Path("/data")), "禁止写入 /data")
    require(not path.is_relative_to(source.root.resolve() / "runs"), "禁止写入历史 runs")
    required = int(np.prod(SHAPE)) * 2 + 8 * 2**30
    require(shutil.disk_usage(path.parent).free >= required, f"可用空间需至少 {required} 字节")
    if fmt == "zarr":
        path.mkdir(exist_ok=False)
    handle, array = create(str(path), fmt, SHAPE, (8, 256, 128))
    try:
        for i in range(94):
            array[32*i:32*(i+1)] = source.slab(i)
    finally:
        if handle is not None:
            handle.close()
    digest = hashlib.sha256()
    handle, array = reopen(str(path), fmt)
    try:
        require(array.shape == SHAPE and array.dtype == np.dtype("<u2"), "输出规格")
        for i in range(94):
            actual = np.ascontiguousarray(array[32*i:32*(i+1)])
            np.testing.assert_array_equal(actual, source.slab(i))
            digest.update(actual)
    finally:
        if handle is not None:
            handle.close()
    require(digest.hexdigest() == VOLUME[source.model], "与原生评测输入摘要不符")
    return dict(dry_run=False, model=source.model, path=str(path), format=fmt,
                shape=SHAPE, elements=int(np.prod(SHAPE)), equal=True,
                volume_sha256_le_u16=digest.hexdigest(), artifact_sha256=artifact_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", choices=["base", "m2"])
    parser.add_argument("--format", choices=["h5", "zarr"])
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="默认，仅做内存自检")
    mode.add_argument("--write", action="store_true", help="仅在收到核验请求且有足够空间时显式启用")
    args = parser.parse_args()
    if args.write:
        if not (args.model and args.format and args.output):
            parser.error("--write 需配合 --model --format --output")
        result = export(Frozen(args.root, args.model), args.format, args.output)
    else:
        if args.output:
            parser.error("自检不接受 --output")
        result = [dry(Frozen(args.root, model), fmt)
                  for model in ([args.model] if args.model else ["base", "m2"])
                  for fmt in ([args.format] if args.format else ["h5", "zarr"])]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

