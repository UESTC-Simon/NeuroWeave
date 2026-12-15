"""Replay registered Wave 2 variants with the original E13 physical evaluator."""

import fcntl
import pickle
from time import monotonic

import numpy as np
from scipy.special import expit

from gapnet_contract import E13, EXP, OUT, RUN, SPEC, TRAIN, V3, load, publish, read, save, setup, sha, source_hashes
from gapnet_data import POOL_KEYS, directory, pool_from_cache
from gapnet_fusion import component_head, matrix, predict_components


def baseline_models(key):
    if key == "E13_seed5":
        out = RUN / E13
        path = out / "training_models.pkl"
        proof = read(out / "training_sealed.json")
        if proof["fitted_without_validation"] is not True or proof["model_sha256"] != sha(path):
            raise ValueError("Invalid frozen E13 fit")
    else:
        out = RUN / V3 / "seed5-6/cpu_long"
        proof = read(out / "M0_fit.json")
        path = out / "M0.pkl"
        if (proof["seeds"] != [5, 6] or proof["recipe"] != "M0" or proof["validation_fit_used"] or
            proof["test_data_accessed"] or proof["model_sha256"] != sha(path) or
            proof["contract_sha256"] != sha(out / "contract.json")):
            raise ValueError("Invalid frozen E13-v3 M0 fit")
    return pickle.loads(path.read_bytes()), sha(path)


def replay(d, short, routes, p, truth, x, gate_rows, references, scopes, key, metadata):
    from selection_e13 import Calibration, Decisions, rank
    from validate_e13 import PhysicalReplay, ranking_report
    from validate_v3 import paired, stability

    out = directory(100)
    report_path = out / f"{key}_report.json"
    npz = out / f"{key}_deployment.npz"
    if report_path.exists():
        old = read(report_path)
        if old["deployment_sha256"] != sha(npz) or old["inputs"] != metadata:
            raise ValueError(f"Prior result has different evidence: {key}")
        data = load(npz, ["draws"])
        return old, (old["metrics"], data["draws"])
    start = monotonic()
    selector = Decisions(short, d.q, routes, p)
    physical_replay = PhysicalReplay(d.g, selector)
    calibration = Calibration(physical_replay, scopes)
    policy, progression = calibration.select("full")
    held = stability(calibration, policy)
    physical, labels, mechanics = physical_replay(policy)
    score = d.measure(labels)
    if mechanics["broken_bridge_count"] or physical["nerl_percent"] != score[0]["nerl_percent"]:
        raise ValueError(f"Physical replay failed consistency checks: {key}")
    edge, _, bridge, _ = selector.apply(policy)
    save(npz, labels=labels, draws=score[1], selected_edge_mask=edge, bridge_rows=bridge, **p)
    gate = np.isin(np.arange(len(truth)), gate_rows)
    report = dict(inputs=metadata, metrics=score[0], physical=physical, mechanics=mechanics, policy=policy.record(),
                  selection_progression=progression, four_fold_stability=held,
                  gate_short_ranking=rank(p["short"], truth, gate),
                  gate_short_by_quadrant={str(q): rank(p["short"], truth, gate & (x.blocks == q)) for q in range(4)},
                  ranking=ranking_report(d, p, x, truth, routes),
                  paired={name: dict(paired(score, ref), false_merge_delta=physical["false_merges"]-fm)
                          for name, (ref, fm) in references.items()},
                  deployment_sha256=sha(npz), elapsed_seconds=monotonic()-start)
    publish(out / f"{key}_threshold_grid.json",
            dict(grid=[dict(policy=k.record(), **v) for k, v in calibration.cache.items()]))
    publish(report_path, report)
    return report, score


def validate():
    from fit_e13 import HistGradientBoostingClassifier, LogisticRegression, StandardScaler
    from io_e13 import BOOT, LONG, historical_imports, recipe_digest
    from selection_e13 import InducedScore
    from validate_e13 import restore_e1, short_assets
    from validate_v3 import predict

    def blocked(*_args, **_kwargs):
        raise PermissionError("Validation cannot fit any estimator or scaler")

    for cls in (HistGradientBoostingClassifier, LogisticRegression, StandardScaler):
        cls.fit = blocked
        if hasattr(cls, "partial_fit"):
            cls.partial_fit = blocked
    historical_imports()
    from candidates_e11 import bridges
    from physical_m2 import Decode

    fusion_path = OUT / "fusion.json"
    fusion = read(fusion_path)
    if fusion["code"] != source_hashes() or fusion["validation_fit_used"] or fusion["test_data_accessed"]:
        raise ValueError("Invalid frozen Wave 2 fusion")
    out = directory(100)
    rows = load(out / "val_gate.npz", ["rows"])["rows"]
    gaps, evidence = [], {}
    for seed in TRAIN:
        path = out / f"gap_from_{seed}.npz"
        gap = load(path)
        sealed = read(OUT / f"fold{seed}" / "sealed.json")
        np.testing.assert_array_equal(gap["rows"], rows)
        if (gap["fit_seed"].item() != seed or gap["target_seed"].item() != 100 or
            gap["checkpoint_sha256"].item() != sealed["checkpoint_sha256"]):
            raise ValueError("Invalid validation checkpoint provenance")
        gaps.append(gap["probability"])
        evidence[str(seed)] = sha(path)
    p_gap = np.mean(gaps, axis=0)
    d = Decode()
    np.testing.assert_array_equal(d.counts, load(BOOT, ["counts"])["counts"])
    short, x, truth = short_assets(d)
    cached = pool_from_cache(100)
    for name in POOL_KEYS:
        np.testing.assert_array_equal(cached[name], short[name])
    long = load(LONG / "long_features.npz")
    for key in ("p1", "p2"):
        np.testing.assert_array_equal(long[key], d.q[key])
    np.testing.assert_array_equal(long["source_candidate_index"], d.q["source"])
    routes = bridges(short, d.g.geom["voxel_counts"])
    val = d.val
    block = 2 * (val.xyz[:, 0] >= 1500) + (val.xyz[:, 1] >= 1500)
    scopes = {key: InducedScore(val.gt, val.edges, val.xyz, val.weights, subset)
              for q in range(4) for key, subset in ((f"without_{q}", block != q), (f"only_{q}", block == q))}
    e1_labels, e1, e1_sha = restore_e1(d)
    e13 = read(RUN / E13 / "frozen_linker.json")
    archive = RUN / E13 / "val_deployment.npz"
    if e13["recipe_sha256"] != recipe_digest() or e13["val_deployment_sha256"] != sha(archive):
        raise ValueError("Frozen E13 replay receipt differs")
    archived = load(archive, ["labels", "e13_draws", "historical_draws"])
    refs = {"E1": (d.measure(e1_labels), e1["physical"]["false_merges"])}
    np.testing.assert_array_equal(archived["historical_draws"], refs["E1"][0][1])
    covered = x.hc_available[rows] & x.m2_available[rows]
    cover = rows[covered]
    heads = [component_head(seed)[0] for seed in TRAIN]
    stages = [predict_components(h, x.x[cover], x.hc[cover], x.m2[cover]) for h in heads]
    s, m = np.mean(stages, axis=0)
    z = matrix(s, m, p_gap[covered])
    results = {}
    for context in ("E13_seed5", "E13_v3_M0_seed5_seed6"):
        models, model_sha = baseline_models(context)
        probabilities, coverage = predict(models, x, long, routes, None)
        meta = dict(baseline_sha256=model_sha, fusion_sha256=sha(fusion_path), gap_predictions=evidence,
                    val_gate_sha256=sha(out / "val_gate.npz"), bootstrap_sha256=sha(BOOT),
                    e13_recipe_sha256=recipe_digest(), e1_sha256=e1_sha)
        baseline, baseline_score = replay(d, short, routes, probabilities, truth, x, rows, refs,
                                          scopes, context, meta)
        if context == "E13_seed5":
            np.testing.assert_array_equal(baseline_score[1], archived["e13_draws"])
            deployment = load(out / f"{context}_deployment.npz", ["labels"])["labels"]
            np.testing.assert_array_equal(deployment, archived["labels"])
            refs["E13"] = (baseline_score, baseline["physical"]["false_merges"])
        matching = dict(refs, matched_baseline=(baseline_score, baseline["physical"]["false_merges"]))
        variants = {}
        for name in SPEC["variants"]:
            p = probabilities["short"].copy()
            if name == "gap_only":
                p[:] = 0
                p[rows] = p_gap
            else:
                coef = fusion["coefficients"][name]
                p[cover] = expit(coef[0] + z @ coef[1:])
            variants[name] = replay(d, short, routes, dict(probabilities, short=p), truth, x, rows,
                                    matching, scopes, context + "_" + name, meta)[0]
        results[context] = dict(baseline=baseline, variants=variants, baseline_coverage=coverage)
    publish(OUT / "gapnet3d_val_report.json", dict(
        split=SPEC["validation_split"], gate_n=len(rows), complete_fusion_n=len(cover),
        test_data_accessed=False, validation_fit_used=False, bootstrap_replicates=len(d.counts),
        fusion=fusion, results=results, e1_metrics=refs["E1"][0][0], e1_physical=e1["physical"]))


def main():
    setup("val")
    with (OUT / "val.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()


if __name__ == "__main__":
    main()
