"""Paths and role checks shared by the Wave 2 entry points."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "preregistration.json").read_text(encoding="utf8"))
ROOT = Path("/202608/202608/haojiang/NISB")
EXP = ROOT / "experiments"
RUN = ROOT / "runs"
OUT = RUN / HERE.name
E11 = "nisb_unseen_volume_pipeline_20261205"
E13 = "nisb_compliant_linker_20261206"
V3 = "nisb_compliant_linker_multivol_20261208"
LONG = "nisb_long_r2r3_unseen_20261208"
PILOT = "pytc_gap_bridge_pilot_20261125"
VIS = "pytc_visual_fusion_20261126"
GASP = "pytc_backbone_gasp_20261108"
BACKBONE = "pytc_backbone_validation_20261108"
PRIOR = "pytc_gain_aware_linking_20261126"
VAL = ROOT / "data/base/val/seed100"
SHAPE = (3000, 3000, 1350)
PATCH = tuple(SPEC["patch_xyz"])
TRAIN = (5, 6)
OPPOSITE = {int(k): v for k, v in SPEC["folds"].items()}


def train_seed(seed):
    if seed not in TRAIN:
        raise PermissionError(f"Invalid fitting seed {seed}")
    return seed


def source(seed):
    train_seed(seed)
    return RUN / E11 / f"seed{seed}/full", ROOT / f"data/train_100/train/seed{seed}"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load(path, keys=None):
    with np.load(path, allow_pickle=False) as handle:
        return {k: handle[k] for k in keys or handle.files}


def space(extra=0):
    free = shutil.disk_usage("/202608").free
    used = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
    if free - extra < SPEC["min_free_gib"] * 2**30 or used + extra > SPEC["max_own_gib"] * 2**30:
        raise OSError(f"Storage limit: free={free}, own={used}, additional={extra}")
    return free


def atomic(path, writer, reserve=0):
    space(reserve)
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with temp.open("wb") as handle:
            writer(handle)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish(path, payload):
    value = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    atomic(path, lambda handle: handle.write(value), len(value))


def save(path, **arrays):
    atomic(path, lambda handle: np.savez_compressed(handle, **arrays),
           sum(value.nbytes for value in arrays.values()) + 65536)


def row_hash(rows):
    return hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()


def source_hashes():
    return {p.name: sha(p) for p in sorted(HERE.iterdir()) if p.suffix in {".py", ".json", ".sh"}
            and p.name not in {"gapnet3d_val_report.json", "status.json"}}


def eligible(size, probability):
    return np.flatnonzero((size >= SPEC["gate"]["min_voxels"]) &
                          (probability >= SPEC["gate"]["base42_min"]))


def role_rule(path, role, seed=None):
    """Fail closed on holdout paths and validation inputs in fitting processes."""
    if any("seed101" in p.lower() or p.lower() == "test" or p.lower().startswith("base_test_") for p in path.parts):
        raise PermissionError(f"Holdout access denied: {path}")
    if role in {"gate", "train", "components", "cross", "crop_train", "meta"}:
        if (path.is_relative_to(VAL) or path.is_relative_to(OUT / "val") or
            path.name.startswith("gapnet3d_val")):
            raise PermissionError(f"Validation payload denied for {role}: {path}")
        if role in {"gate", "train", "components"}:
            other = OPPOSITE[seed]
            if path.is_relative_to(OUT / f"seed{other}") or path.is_relative_to(OUT / f"fold{other}"):
                raise PermissionError(f"Other fold payload denied for {role}: {path}")
    if role in {"cross", "crop_train", "crop_val", "infer_val"}:
        if path.name.endswith("_training_labels.npz"):
            raise PermissionError(f"Supervision denied for {role}: {path}")
    if role in {"crop_val", "infer_val"} and path.is_relative_to(VAL):
        if not path.is_relative_to(VAL / "data.zarr/img"):
            raise PermissionError(f"Validation labels denied for {role}: {path}")


def setup(role, seed=None):
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(EXP / name) for name in (LONG, E13, V3, PILOT, VIS, E11)]
    from long_contract import guard

    if role in {"gate", "train", "components"}:
        run, data = source(seed)
        data_paths = (data / "data.zarr/img",) if role == "train" else ()
        archives = (run,)
    elif role in {"cross", "crop_train"}:
        run, data = source(seed)
        data_paths = (data / "data.zarr/img",)
        archives = (run,)
    elif role == "meta":
        data_paths, archives = (), tuple(source(s)[0] for s in TRAIN)
    elif role in {"crop_val", "infer_val", "val"}:
        data_paths = (VAL if role == "val" else VAL / "data.zarr/img",)
        archives = tuple(RUN / name for name in (
            E13, V3, PRIOR, PILOT, VIS, GASP, BACKBONE, "nisb_residual_budget_20261204",
            "nisb_e10_diagnostics_20261205", "pytc_long_gap_1000nm_20261126",
            "pytc_ab_stack_verify_20261126", "pytc_large_seg_linking_20261126",
            "nisb_non_affinity_20261128", "pytc_ab_frozen_test_20261126",
            "pytc_false_merge_split_20261126/fragment_stats.npz"
        ))
    else:
        raise ValueError(role)
    space()
    OUT.mkdir(exist_ok=True)
    guard(OUT, data_paths, archives)

    def check(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        for candidate in (path, path.resolve()):
            if candidate.is_relative_to(ROOT):
                role_rule(candidate, role, seed)

    sys.addaudithook(check)
