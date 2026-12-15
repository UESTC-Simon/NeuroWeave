"""Audit archived prediction inputs, extract S, and seal the only test prediction."""

from concurrent.futures import ProcessPoolExecutor
import fcntl
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
import sitecustomize as access

from engine import OLD_AB, OLD_SM2, PREDICTION, arrays, bridge_builder, historical_test, model, v3_imports
from freeze import B, CONTRACT, EXP, RUN, SEAL, SM2, STARTED, SUMMARY, VARIANT, disk, hashes, immutable
from freeze import locked_contract, publish, record, sha, sidecar, stage, utc, verify, verify_sidecar

AUDIT = RUN / "blind_archive_audit.json"
PREPARED = RUN / "blind_features.json"
VALIDATION = RUN / "val_equivalence.json"
VISUAL = RUN / "short_S.npz"
SHORT = OLD_SM2 / "short.npz"
LONG = OLD_SM2 / "long.npz"
CPU_LONG = OLD_SM2 / "long_features.npz"
M2 = OLD_SM2 / "M2.npz"
R2R3 = OLD_SM2 / "R2_R3.npz"
GEOMETRY = OLD_AB / "prediction_geometry.npz"
CANDIDATES = OLD_AB / "prediction_candidates.npz"
AB_SEAL = OLD_AB / "segmentation_fixed_before_first_test_GT.json"
SM2_SEAL = OLD_SM2 / "segmentation_fixed_before_test_GT.json"
FRAGMENT_VOLUMES = OLD_AB / "fragment_volumes"
BASELINES = (OLD_AB / "final_frag_lut.npy", OLD_SM2 / "sm2_long_r2r3_prediction.npz",
             OLD_SM2 / "sm2_prediction.npz")


def save(path, values):
    disk(sum(np.asarray(v).nbytes for v in values.values()) + 2**20)
    immutable(path, lambda f: np.savez_compressed(f, **values))


def audit(common, pred):
    ab, sm2 = record(AB_SEAL), record(SM2_SEAL)
    for marker in (ab, sm2):
        assert marker["GT_read"] is False and marker["test_access"] == "deny"
    verify_sidecar(SM2_SEAL)
    inputs = {str(path): ab["baseline_artifact_hashes"][path.name]
              for path in (common.AFFINITY, common.DECODE / "regions_frozen.npy",
                           common.DECODE / "fragment_index.npz")}
    inputs[str(BASELINES[0])] = ab["hashes"][BASELINES[0].name]
    for path in (*BASELINES[1:], OLD_SM2 / "frozen_contract.json",
                 OLD_SM2 / "blind_cpu.json", OLD_SM2 / "blind_gpu.json"):
        inputs[str(path)] = sm2["hashes"][path.name]
    cpu, gpu = (record(OLD_SM2 / f"blind_{key}.json") for key in ("cpu", "gpu"))
    assert cpu["GT_read"] is gpu["GT_read"] is False
    for path in (M2, R2R3):
        inputs[str(path)] = gpu["descriptor_sha256"][path.name]
    for path in (SHORT, LONG):
        inputs[str(path)] = cpu["table_hashes"][path.name]
    for path in (GEOMETRY, CANDIDATES):
        inputs[str(path)] = cpu["input_hashes"][str(path)]
    verify(inputs)
    print("Archived input seals match", flush=True)
    fragments = sorted((common.DECODE / "fragments").glob("slab_*.h5"))
    volumes = sorted(FRAGMENT_VOLUMES.glob("slab_*.npz"))
    chunks = sorted((OLD_AB / "score_chunks").glob("part_*.npz"))
    assert len(fragments) == len(volumes) == pred.geom.N_SLABS and len(chunks) > 0
    inputs.update(hashes([AB_SEAL, SM2_SEAL, CPU_LONG, common.DECODE / common.GRAPH,
                          *fragments, *volumes, *chunks]))
    publish(AUDIT, dict(GT_read=False, test_access="deny", contract_sha256=sha(CONTRACT),
                       reference_sha256=inputs, fragment_slabs=len(fragments), score_chunks=len(chunks),
                       storage=disk(), sealed_utc=utc()))
    print("Audited archived GASP, affinities and descriptor inputs", len(inputs), flush=True)


def validation_receipt():
    val = record(VALIDATION)
    assert val["passed"] is True and val["GT_read"] is False and val["contract_sha256"] == sha(CONTRACT)
    assert all(v < 1e-12 for v in val["max_abs_diff"].values())
    assert sha(EXP / "val_smoke.py") == val["source_sha256"]


def short_inputs(pred, geometry, candidates):
    from blind_prepare import short_cache
    from fit_e13 import quadrant
    from io_e13 import VIS

    pool = short_cache(pred, candidates, geometry)
    old = arrays(SHORT)
    for key in pool:
        np.testing.assert_array_equal(pool[key], old[key], err_msg=key)
    np.testing.assert_array_equal(quadrant(pool), old["fold"])
    names = record(OLD_SM2 / "frozen_contract.json")["features"]
    bank = pred.features(pool, geometry)
    for key, expected in (("base42", "foundation/folds_and_baseline.npz"),
                          ("stage1_additional", "foundation/handcrafted_visual_features.npz"),
                          ("M2", "m2/fold_local_features.npz")):
        column = "base42_names" if key == "base42" else "feature_names"
        np.testing.assert_array_equal(names[key], arrays(VIS / expected, [column])[column])
    np.testing.assert_array_equal(bank["names_rich"], names["base42"])
    np.testing.assert_array_equal(bank["X_rich"].shape, (len(pool["p1"]), 42))
    return pool, bank["X_rich"], old["gate"], names


def long_inputs(features, candidates):
    from long_contract import NAMES, eligible

    pool, cpu = arrays(LONG), arrays(CPU_LONG)
    d = candidates["distance_squared_nm"]
    source = np.flatnonzero(~candidates["face_touching"] & (candidates["min_voxels"] >= 10000)
                            & (d > 500**2) & (d <= 1000**2))
    for key in ("p1", "p2", "xyz1", "xyz2", "distance_squared_nm", "min_voxels"):
        np.testing.assert_array_equal(pool[key], candidates[key][source], err_msg=key)
    for key in ("p1", "p2", "xyz1_local", "xyz2_local", "fold"):
        np.testing.assert_array_equal(cpu[key], pool[key], err_msg=key)
    np.testing.assert_array_equal(pool["source"], source)
    np.testing.assert_array_equal(cpu["source_candidate_index"], source)
    rr = arrays(R2R3)
    expected = np.flatnonzero(pool["gate"])
    np.testing.assert_array_equal(rr["rows"], expected)
    shell = eligible(pool)
    assert np.isin(expected, shell).all()
    assert features["long_only"] == cpu["feature_names"].tolist()
    assert tuple(f"{key}:{name}" for key in ("R2", "R3") for name in features[key]) == NAMES
    for key in ("R2", "R3"):
        assert rr[key].shape == (len(expected), len(features[key])) and np.isfinite(rr[key]).all()
    return pool, cpu, rr, shell


def build_s(pred, short, rows, names):
    from blind_prepare import batch_order
    import blind_prepare
    from historical_test import configure_raw

    shards = pred.bridge.shard_map()
    if len(shards) != 24:
        raise ValueError(f"Expected 24 archived affinity shards, found {len(shards)}")
    blind_prepare.FOUNDATION = configure_raw(pred, short, shards)
    blind_prepare.STAGE_NAMES = names
    batches = batch_order(short, rows, 48)
    directory = RUN / "short_S_parts"
    directory.mkdir(exist_ok=True)
    parts = [directory / f"{i:05d}.npz" for i in range(len(batches))]
    pending = [(p, r) for p, r in zip(parts, batches, strict=True) if not p.exists()]
    print("CPU S descriptor rows and batches", len(rows), len(pending), flush=True)
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        iterator = ex.map(blind_prepare.stage_batch, (ids for _, ids in pending))
        for i, ((path, expected), (ids, values)) in enumerate(zip(pending, iterator, strict=True), 1):
            np.testing.assert_array_equal(ids, expected)
            save(path, dict(rows=ids, S=values))
            if i % 10 == 0 or i == len(pending):
                print("CPU S batches", i, "/", len(pending), flush=True)
    data = [arrays(p) for p in parts]
    for item, expected in zip(data, batches, strict=True):
        np.testing.assert_array_equal(item["rows"], expected)
    joined = np.concatenate([item["rows"] for item in data])
    values = np.concatenate([item["S"] for item in data])
    order = np.argsort(joined)
    np.testing.assert_array_equal(joined[order], rows)
    assert values.shape == (len(rows), len(names)) and not np.isinf(values).any()
    save(VISUAL, dict(rows=rows, S=values[order], names=np.asarray(names)))


def test_inputs(pred):
    geometry, candidates = arrays(GEOMETRY), arrays(CANDIDATES)
    short, x, old_short_gate, names = short_inputs(pred, geometry, candidates)
    long, cpu, rr, shell = long_inputs(names, candidates)
    sm2 = arrays(M2)
    np.testing.assert_array_equal(sm2["rows"], np.flatnonzero(old_short_gate))
    assert sm2["M2"].shape == (len(sm2["rows"]), len(names["M2"])) and np.isfinite(sm2["M2"]).all()
    return geometry, short, x, long, cpu, sm2, rr, shell, names


def prepare(pred, models, frozen):
    validation_receipt()
    audit_receipt = record(AUDIT)
    assert audit_receipt["contract_sha256"] == sha(CONTRACT) and audit_receipt["GT_read"] is False
    _, short, x, _, cpu, sm2, rr, shell, names = test_inputs(pred)
    assert models["names"]["long"] == cpu["feature_names"].tolist()
    config = frozen["short_gate"]
    probability = models["short"].base.predict_proba(x)[:, 1]
    assert np.isfinite(probability).all()
    gate = np.flatnonzero((short["min_voxels"] >= config["min_voxels"]) & (probability >= config["base42_min"]))
    reuse = np.intersect1d(gate, sm2["rows"], assume_unique=True)
    coverage = dict(short_gate=int(len(gate)), short_M2_reused=int(len(reuse)),
                    short_M2_S_fallback=int(len(gate) - len(reuse)), long_visual_gate=int(len(shell)),
                    long_R2_R3_reused=int(len(rr["rows"])), long_CPU_fallback=int(len(shell) - len(rr["rows"])))
    print("Frozen blind descriptor coverage", coverage, flush=True)
    if not VISUAL.exists():
        build_s(pred, short, gate, names["stage1_additional"])
    s = arrays(VISUAL)
    np.testing.assert_array_equal(s["rows"], gate)
    np.testing.assert_array_equal(s["names"], names["stage1_additional"])
    coverage["short_S_cpu_extracted"] = int(len(s["rows"]))
    coverage["short_S_base_fallback"] = 0
    publish(PREPARED, dict(GT_read=False, test_access="deny", contract_sha256=sha(CONTRACT),
                           audit_sha256=sha(AUDIT), validation_sha256=sha(VALIDATION),
                           visual_sha256=sha(VISUAL), source_sha256=sha(__file__), coverage=coverage,
                           gpu_jobs=[], gpu_cards=0, storage=disk(), sealed_utc=utc()))


def segment(common, pred, seg, index, labels, models, frozen):
    from fit_e13 import ShortFeatures, quadrant, spread
    from historical_test import fragment_volumes
    from selection_e13 import Decisions, Policy, tier_mask
    from validate_v3 import predict

    validation_receipt()
    prepared = record(PREPARED)
    verify({str(CONTRACT): prepared["contract_sha256"], str(AUDIT): prepared["audit_sha256"],
            str(VALIDATION): prepared["validation_sha256"], str(VISUAL): prepared["visual_sha256"],
            str(Path(__file__)): prepared["source_sha256"]})
    assert prepared["GT_read"] is False and prepared["test_access"] == "deny"
    geometry, short, x, long, cpu, sm2, rr, _, _ = test_inputs(pred)
    hc = arrays(VISUAL)
    hc_values, hc_available = spread(len(x), [(hc["rows"], hc["S"])], 49)
    m2_values, m2_available = spread(len(x), [(sm2["rows"], sm2["M2"])], 198)
    data = ShortFeatures(x, hc_values, m2_values, hc_available, m2_available, short["min_voxels"], quadrant(short))
    data.check()
    voxel_counts = geometry["voxel_counts"]
    routes = bridge_builder()(short, voxel_counts)
    assert len(routes["X"]) > 0
    probabilities, short_coverage = predict(models, data, cpu, routes, rr)
    for key, field in (("gated", "short_gate"), ("with_S", "short_S_cpu_extracted"),
                       ("with_M2", "short_M2_reused"), ("missing_S", "short_S_base_fallback"),
                       ("missing_M2_after_S", "short_M2_S_fallback")):
        assert short_coverage[key] == prepared["coverage"][field]
    policy = Policy(tuple(frozen["policy"]["short"]), tuple(frozen["policy"]["long"]), frozen["policy"]["bridge"])
    selector = Decisions(short, long, routes, probabilities)
    mask, score, chain, counts = selector.apply(policy)
    selected = np.flatnonzero(mask)
    fields = {k: np.concatenate((short[k], long[k]), axis=0)
              for k in ("p1", "p2", "xyz1_local", "xyz2_local", "distance_squared_nm")}
    ordered = selected[np.lexsort((fields["p2"][selected], fields["p1"][selected], -score[selected]))]
    pairs = np.column_stack([fields[key][ordered] for key in ("p1", "p2")])
    coordinates = np.concatenate([fields[key][ordered] for key in ("xyz1_local", "xyz2_local")]).astype(np.int32)
    endpoints = np.column_stack(np.split(seg.read_fragments(common.DECODE, coordinates, index["lookup"]), 2))
    assert (endpoints > 0).all()
    np.testing.assert_array_equal(labels[endpoints - 1], pairs)

    volume = fragment_volumes(len(labels))
    n = len(voxel_counts)
    np.testing.assert_array_equal(np.bincount(labels, weights=volume, minlength=n), voxel_counts)
    roots, _, redundant = seg.segment_roots(n, pairs)
    a = roots[labels]
    assert seg.B_PARAMS == B
    seg.protect_bridge_unit_test()
    graph = seg.graph_edges(common.DECODE, len(labels))
    ab, detached = seg.detach(a, volume, n, graph, endpoints - 1)
    np.testing.assert_array_equal(ab[endpoints[:, 0] - 1], ab[endpoints[:, 1] - 1])
    short_selected = np.flatnonzero(tier_mask(probabilities["short"], short["min_voxels"], policy.short))
    long_selected = np.flatnonzero(tier_mask(probabilities["long"], long["min_voxels"], policy.long))
    short_ordered = np.isin(ordered, short_selected)
    long_ordered = ordered >= len(short["p1"])
    branch = np.select([short_ordered, long_ordered], [0, 1], default=2).astype(np.uint8)
    assert np.all(branch[1:] >= branch[:-1])
    for route in routes["legs"][chain]:
        ids = route[route >= 0]
        ends = endpoints[np.isin(ordered, ids)].ravel()
        assert len(ends) == 2 * len(ids) and len(np.unique(ab[ends - 1])) == 1
    assert all(np.isfinite(p).all() for p in probabilities.values())
    counts.update(short_covered=short_coverage, bridge_candidates=len(routes["X"]),
                  bridge_added_legs=int((branch == 2).sum()), executed_merges=int(len(pairs) - redundant),
                  redundant_links=int(redundant), broken_bridges=0, nan_inf_probabilities=0,
                  detached_fragments=int(len(detached)), detached_voxels=int(volume[detached].sum()),
                  fragment_voxel_total=int(volume.sum()), fragment_volume_elementwise_match=True)
    save(PREDICTION, dict(a_lut=np.r_[0, a], ab_lut=np.r_[0, ab], pairs=pairs, endpoints=endpoints,
                          roots=roots, short_selected=short_selected, long_selected=long_selected,
                          bridge_selected=chain, edge_branch=branch, ordered_rows=ordered,
                          bridge_legs=routes["legs"][chain], bridge_sequence=routes["sequence"][chain],
                          distance_squared_nm=fields["distance_squared_nm"][ordered]))
    reference = record(AUDIT)["reference_sha256"]
    source = hashes(sorted(EXP.glob("*.py")) + [EXP / "run.sh"])
    own = hashes([CONTRACT, VALIDATION, AUDIT, PREPARED, VISUAL, PREDICTION])
    publish(SEAL, dict(schema="nisb/e13v3-m2-blind-prediction/v1", split="base/test/seed101", variant=VARIANT,
                       GT_read=False, test_access="deny", sealed_utc=utc(), hashes=own,
                       reference_hashes=reference, code_sha256=source, counts=counts, policy=frozen["policy"], B=B,
                       edge_branch=dict(short=0, long=1, bridge=2), coverage=prepared["coverage"],
                       gpu_cards=0, gpu_jobs=[], storage=disk(), representation="1-based fragment LUT, background 0"))
    sidecar(SEAL)
    print("Prediction sealed", sha(SEAL), counts, flush=True)


def main():
    current = access.STAGE
    stage(current)
    assert current in ("audit", "prepare", "segment")
    with (RUN / "blind_phase.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in (SEAL, STARTED, SUMMARY):
            if path.exists():
                raise FileExistsError(path)
        frozen = locked_contract()
        if current == "audit":
            common, pred, _, _, _ = historical_test()()
            audit(common, pred)
            return
        v3_imports()
        common, pred, seg, index, labels = historical_test()()
        models = model()
        if current == "prepare":
            prepare(pred, models, frozen)
        else:
            segment(common, pred, seg, index, labels, models, frozen)
        assert access.GT_OPENS == 0


if __name__ == "__main__":
    main()
