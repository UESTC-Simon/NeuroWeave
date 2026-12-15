"""Check the blind seal and score one read of the official skeleton graph."""

import hashlib
from pathlib import Path
import pickle

import numpy as np
import sitecustomize as access

from engine import OLD_AB, OLD_SM2, PREDICTION, arrays, historical_test
from freeze import COMPLETED, CONTRACT, EXP, SEAL, STARTED, SUMMARY, TRAINING, VARIANT
from freeze import disk, locked_contract, publish, record, sha, sidecar, stage, utc, verify, verify_sidecar

REFERENCES = ("grn3_gasp", "frozen_a_to_b", "sm2_long_r2r3", "sm2")
EXPECTED = ((62.47886, 1.83460), (63.74946, 1.76204), (63.72717, 1.69249), (63.92818, 1.69684))
DRAW_COUNT = 2000
DRAW_SEED = 20261126
NEURONS = 416
NODES = 791035


def absent():
    for p in (STARTED, COMPLETED, SUMMARY, SUMMARY.with_suffix(".json.sha256")):
        if p.exists():
            raise FileExistsError(p)


def precheck(current):
    absent()
    stage(current)
    frozen = locked_contract()
    verify_sidecar(SEAL)
    sealed = record(SEAL)
    assert sealed["GT_read"] is False and sealed["test_access"] == "deny" and sealed["variant"] == VARIANT
    assert sealed["policy"] == frozen["policy"] and sealed["B"] == frozen["B"]
    assert sealed["counts"]["broken_bridges"] == sealed["counts"]["nan_inf_probabilities"] == 0
    assert sealed["counts"]["fragment_volume_elementwise_match"] is True
    assert str(PREDICTION) in sealed["hashes"] and str(CONTRACT) in sealed["hashes"]
    assert sealed["code_sha256"][str(EXP / "evaluate.py")] == sha(__file__)
    verify(sealed["code_sha256"])
    verify(sealed["hashes"])
    files = [OLD_AB / "final_frag_lut.npy", OLD_SM2 / "sm2_long_r2r3_prediction.npz",
             OLD_SM2 / "sm2_prediction.npz"]
    references = sealed["reference_hashes"]
    if current == "evaluate":
        verify(references)
    else:
        verify({str(p): references[str(p)] for p in files})

    common, _, seg, index, regions = historical_test()()
    from score_seal import evaluator

    score = evaluator(common)
    assert score.SEED == DRAW_SEED and tuple(score.BASE) == ("nerl_percent", "voi", "voi_split", "voi_merge")
    artifact = arrays(PREDICTION)
    official = record(OLD_AB / "test_summary.json")
    sm2 = record(OLD_SM2 / "test_summary.json")["results"]
    centers = dict(grn3_gasp=official["baseline"], frozen_a_to_b=official["official_a_to_b"],
                   sm2_long_r2r3=sm2["sm2_long_r2r3"]["metrics"], sm2=sm2["sm2"]["metrics"])
    for key, expected in zip(REFERENCES, EXPECTED, strict=True):
        assert tuple(round(centers[key][m], 5) for m in ("nerl_percent", "voi")) == expected
    archived = dict(frozen_a_to_b=np.load(files[0], allow_pickle=False),
                    sm2_long_r2r3=arrays(files[1], ["ab_lut"])["ab_lut"],
                    sm2=arrays(files[2], ["ab_lut"])["ab_lut"])
    base = np.r_[0, regions]
    for lut in (*archived.values(), artifact["a_lut"], artifact["ab_lut"]):
        assert lut.shape == base.shape and lut[0] == 0 and np.issubdtype(lut.dtype, np.integer)
    projection = np.load(common.DECODE / "node_labels_frozen.npy", allow_pickle=False)
    assert projection.shape == (NODES,) and projection.dtype == np.uint64
    x, y = artifact["endpoints"].T
    np.testing.assert_array_equal(base[artifact["endpoints"]], artifact["pairs"])
    np.testing.assert_array_equal(artifact["a_lut"][x], artifact["a_lut"][y])
    np.testing.assert_array_equal(artifact["ab_lut"][x], artifact["ab_lut"][y])
    np.testing.assert_array_equal(artifact["a_lut"][1:], artifact["roots"][regions])
    roots, _, redundant = seg.segment_roots(len(artifact["roots"]), artifact["pairs"])
    np.testing.assert_array_equal(roots, artifact["roots"])
    assert redundant == sealed["counts"]["redundant_links"]
    assert len(x) == sealed["counts"]["physical_legs_and_direct"]
    expected_counts = [sealed["counts"][k] for k in ("short", "long", "bridge_added_legs")]
    np.testing.assert_array_equal(np.bincount(artifact["edge_branch"], minlength=3), expected_counts)
    assert len(artifact["bridge_selected"]) == sealed["counts"]["bridge"]
    assert score.ownership(np.array([1, 2]), np.array([3, 3]))[3] == {1, 2}
    assert access.GT_OPENS == 0
    return sealed, common, seg, index, score, artifact, base, projection, archived, centers


def branch_counts(score, seg, artifact, gt, labels):
    # The three branch slices are contiguous in the frozen physical replay order.
    # Reuse the historical merge classifier and subtract cumulative counts.
    n = len(artifact["roots"])
    branches = artifact["edge_branch"]
    result = {}
    previous = dict(tp=0, fp=0, unknown=0, redundant=0)
    for number, name in enumerate(("short", "long", "bridge")):
        pairs = artifact["pairs"][branches <= number]
        roots, _, _ = seg.segment_roots(n, pairs)
        cumulative = score.merge_breakdown(dict(roots=roots, pairs=pairs), gt, labels)
        result[name] = {k: cumulative[k] - previous[k] for k in cumulative}
        assert sum(result[name].values()) == int((branches == number).sum())
        assert min(result[name].values()) >= 0
        previous = cumulative
    result["total"] = previous
    return result


def interval(values, names):
    bounds = np.quantile(values, [.025, .975], axis=0).T
    return {name: ci.tolist() for name, ci in zip(names, bounds, strict=True)}


def evaluate(inputs):
    sealed, common, seg, index, score, artifact, base, projection, archived, centers = inputs
    rng = np.random.default_rng(DRAW_SEED)
    weights = np.asarray([np.bincount(rng.integers(1, NEURONS + 1, NEURONS), minlength=NEURONS + 1)
                          for _ in range(DRAW_COUNT)])
    assert weights.shape == (DRAW_COUNT, NEURONS + 1)
    weight_digest = hashlib.sha256(weights.astype("<i8").tobytes()).hexdigest()
    storage = disk(2**20)
    absent()
    seal_hash = sha(SEAL)
    publish(STARTED, dict(utc=utc(), seal_sha256=seal_hash, phase="eval_only", intended_gt_opens=1))
    with Path(access.SKELETON).open("rb") as source:
        metrics = score.Metrics(pickle.load(source))
    assert access.GT_OPENS == 1

    fragment = seg.read_fragments(common.DECODE, metrics.points, index["lookup"])
    labeled = base[fragment]
    np.testing.assert_array_equal(labeled.astype(np.uint64), projection)
    predictions = dict(grn3_gasp=labeled, **{k: lut[fragment] for k, lut in archived.items()},
                       a_only=artifact["a_lut"][fragment], a_to_b=artifact["ab_lut"][fragment])
    names = tuple(score.BASE)
    points, draws = {}, {}
    for key, labels in predictions.items():
        parts = metrics.parts(labels)
        center = metrics.score(parts)
        if key in centers:
            for name in names:
                np.testing.assert_allclose(center[name], centers[key][name], atol=1e-9, rtol=0)
        points[key] = center
        draws[key] = np.array([metrics.values(parts, w) for w in weights])
        assert draws[key].shape == (DRAW_COUNT, len(names)) and np.isfinite(draws[key]).all()
        print("Bootstrap complete", key, flush=True)
    breakdown = branch_counts(score, seg, artifact, metrics.gt, labeled)
    total = breakdown["total"]
    assert total["tp"] + total["fp"] + total["unknown"] == sealed["counts"]["executed_merges"]
    assert total["redundant"] == sealed["counts"]["redundant_links"]
    result = {}
    for key in ("a_only", "a_to_b"):
        paired = {}
        for ref in REFERENCES:
            ci = interval(draws[key] - draws[ref], names)
            paired[ref] = {m: dict(delta=points[key][m] - points[ref][m], ci95=ci[m]) for m in names}
        result[key] = dict(metrics=points[key], ci95=interval(draws[key], names),
                           merge_breakdown=breakdown, paired=paired)
    result["a_to_b"]["b_diagnostics"] = score.fm_repair(metrics.gt, predictions["a_only"], predictions["a_to_b"])
    payload = dict(schema="nisb/e13v3-m2-single-shot/v1", variant=VARIANT, split="base/test/seed101",
                   completed_utc=utc(), neurons=NEURONS, nodes=NODES, GT_read=True,
                   read_only_GT_opens=access.GT_OPENS, test_trials=1, test_used_for_selection=False,
                   validation_fit_used=False, extra_training_data=TRAINING, single_shot_test_eval=True,
                   secondary_test_tuning=False, seal_sha256=seal_hash, model_contract_sha256=sha(CONTRACT),
                   prediction_sha256=sealed["hashes"][str(PREDICTION)], results=result, reference_metrics=centers,
                   baseline_node_projection_bitwise=True, all_accepted_physical_legs_protected=True,
                   merge_breakdown_unit="physical A edges, in execution order; B preserves them",
                   blind_counts=sealed["counts"], descriptor_coverage=sealed["coverage"],
                   bootstrap=dict(unit="neuron", draws=DRAW_COUNT, seed=DRAW_SEED, neuron_weights_sha256=weight_digest,
                                  nerl_purity="fixed from the full test prediction",
                                  voi="reweighted prediction/GT contingency counts"),
                   gpu_cards=0, gpu_jobs=[], storage_before_gt=storage)
    publish(SUMMARY, payload)
    sidecar(SUMMARY)
    publish(COMPLETED, dict(utc=utc(), seal_sha256=seal_hash, summary_sha256=sha(SUMMARY), GT_opens=1))
    print("Sealed test evaluation complete", sha(SUMMARY), flush=True)


def main():
    phase = access.STAGE
    assert phase in ("preflight", "evaluate")
    inputs = precheck(phase)
    if phase == "preflight":
        print("Sealed evaluation preflight complete; GT opens", access.GT_OPENS, flush=True)
        return
    evaluate(inputs)


if __name__ == "__main__":
    main()
