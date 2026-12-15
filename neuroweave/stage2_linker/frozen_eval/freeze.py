"""Verify the selected M2 archive and seal the contract before test inputs."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
import shutil
import uuid

import sitecustomize as access

ROOT = Path(access.ROOT)
RUN = Path(access.RUN)
EXP = Path(access.EXP)
HISTORY = EXP.parent
V3 = HISTORY / "nisb_compliant_linker_multivol_20261208"
E13 = HISTORY / "nisb_compliant_linker_20261206"
SM2 = HISTORY / "pytc_sm2_long_r2r3_test_20261203"
CASE = ROOT / "runs" / V3.name / "seed5/r2r3"
MODEL = CASE / "M2.pkl"
DEPLOYMENT = CASE / "M2_deployment.npz"
CONTRACT = RUN / "frozen_contract.json"
SEAL = RUN / "segmentation_fixed_before_test_GT.json"
SUMMARY = RUN / "test_summary.json"
STARTED = RUN / "test_eval_started.lock"
COMPLETED = RUN / "test_eval_completed.lock"
VARIANT = "e13v3_m2_seed5_r2r3"
TRAINING = "NISB train_100/train/seed5"
POLICY = dict(short=[.92, .95, .98], long=[.93, .97, .99], bridge=.97)
B = dict(t0=.625, slope=.014)
GIB = 2**30


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def record(path):
    return json.loads(read(path))


def utc():
    return datetime.now(UTC).isoformat()


def immutable(path, write):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    try:
        with tmp.open("xb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        tmp.chmod(0o444)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    immutable(path, lambda f: f.write(data))


def sidecar(path):
    data = f"{sha(path)}  {path.name}\n".encode()
    immutable(path.with_suffix(path.suffix + ".sha256"), lambda f: f.write(data))


def verify_sidecar(path):
    assert read(path.with_suffix(path.suffix + ".sha256")).split() == [sha(path), path.name], path


def hashes(paths):
    return {str(p): sha(p) for p in paths}


def verify(items):
    for path, expected in items.items():
        assert sha(path) == expected, path


def disk(extra=0):
    sizes = [p.stat() for parent in (RUN, EXP) for p in parent.rglob("*") if p.is_file()]
    used = max(sum(s.st_size for s in sizes), sum(s.st_blocks * 512 for s in sizes))
    free = shutil.disk_usage("/202608").free
    assert free - extra >= 64 * GIB and used + extra <= 15 * GIB, (free, used, extra)
    return dict(free_bytes=free, isolated_bytes=used)


def stage(stage_name):
    expected = "eval_only" if stage_name == "evaluate" else "deny"
    assert access.ACTIVE and access.STAGE == stage_name and access.PHASE == expected
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" or stage_name == "gpu"
    disk()


def locked_contract():
    verify_sidecar(CONTRACT)
    value = record(CONTRACT)
    assert value["variant"] == VARIANT and value["policy"] == POLICY and value["B"] == B
    assert value["GT_read"] is False and value["test_access"] == "deny"
    verify(value["source_sha256"])
    verify(value["archive_sha256"])
    return value


def main():
    stage("freeze")
    for p in (CONTRACT, SEAL, SUMMARY, STARTED, COMPLETED):
        if p.exists():
            raise FileExistsError(p)
    report_path = CASE / "e13_v3_report.json"
    verify_sidecar(report_path)
    report = record(report_path)
    m2 = report["recipes"]["M2"]
    fit = record(CASE / "M2_fit.json")
    digest = "f8e456ca3c5afa736a558f6574091d313431576fa61b377185298e4603629e2b"
    assert m2["deployment_sha256"] == sha(DEPLOYMENT) == digest
    assert m2["selected_policy"] == POLICY and m2["seeds"] == [5] and m2["with_long_r2r3"] is True
    assert m2["training"] == fit and fit["model_sha256"] == sha(MODEL)
    assert fit["seeds"] == [5] and fit["recipe"] == "M2"
    assert fit["contract_sha256"] == sha(CASE / "contract.json")
    for item in (report, fit):
        assert item["validation_fit_used"] is False and item["test_data_accessed"] is False
    assert round(m2["metrics"]["nerl_percent"], 5) == 66.27488
    assert round(m2["metrics"]["voi"], 5) == 1.67965
    assert m2["physical"]["false_merges"] == 25 and m2["mechanics"]["broken_bridge_count"] == 0
    provider = HISTORY / "nisb_unseen_volume_pipeline_20261205/candidates_e11.py"
    assert sha(provider) == fit["volume_receipts"][0]["bridge_provider_sha256"]
    sources = [EXP / "freeze.py", EXP / "sitecustomize.py", provider]
    for folder, names in (
        (V3, ("common_v3.py", "validate_v3.py", "train_v3.py", "preregistration.json")),
        (E13, ("selection_e13.py", "validate_e13.py", "fit_e13.py", "io_e13.py", "preregistration.json")),
        (SM2, ("sitecustomize.py", "protocol.py", "historical_test.py", "blind_prepare.py", "blind_gpu.py",
               "blind_segment.py", "score_seal.py")),
        (HISTORY / "pytc_ab_frozen_test_20261126", ("evaluate.py", "prediction.py", "segmentation.py", "common.py")),
        (HISTORY / "pytc_ab_stack_verify_20261126", ("run_ab_stack_verify.py",)),
        (HISTORY / "nisb_e13_v2_ablation_20261208", ("models_v2.py",)),
        (HISTORY / "nisb_long_r2r3_unseen_20261208", ("long_contract.py",)),
    ):
        sources.extend(folder / name for name in names)
    archive = [report_path, report_path.with_suffix(".json.sha256"), MODEL, DEPLOYMENT,
               CASE / "M2_fit.json", CASE / "contract.json"]
    publish(CONTRACT, dict(
        schema="nisb/e13v3-m2-frozen-contract/v1", sealed_utc=utc(), variant=VARIANT,
        validation_split="base/val/seed100", test_split="base/test/seed101",
        validation_metrics=m2["metrics"], validation_mechanics=m2["mechanics"], validation_false_merges=25,
        extra_training_data=TRAINING, validation_fit_used=False, test_data_accessed=False,
        GT_read=False, test_access="deny", single_shot_test_eval=True, secondary_test_tuning=False,
        deployment_sha256=digest, model_sha256=fit["model_sha256"], policy=POLICY, B=B,
        short_gate=dict(base42_min=.01, min_voxels=10000), long_visual_gate=dict(distance_nm_gt=500,
            distance_nm_le=800, min_voxels=10000),
        fallback=dict(short="base42 without S, S without M2", long="CPU-only without aligned R2+R3"),
        bridge=dict(candidate_provider=str(provider), label_disjoint=True, protect_all_accepted_legs=True),
        archive_sha256=hashes(archive), source_sha256=hashes(sources), storage=disk(),
    ))
    sidecar(CONTRACT)
    print("Frozen contract SHA-256", sha(CONTRACT), flush=True)


if __name__ == "__main__":
    main()
