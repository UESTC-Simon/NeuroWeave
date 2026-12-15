"""Fit the three-logit fusion on cross-volume predictions and known train labels."""

import pickle

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from gapnet_contract import (OPPOSITE, OUT, SPEC, TRAIN, load, publish, read, row_hash,
                             setup, sha, source, source_hashes)
from gapnet_data import directory, verify_outputs


def matrix(s, m, gap):
    values = np.column_stack((s, m, gap)).astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Fusion requires finite probability triples")
    return logit(np.clip(values, 1e-6, 1-1e-6))


def fit(targets, y):
    if {int(k) for k in targets} != {5, 6} or any(k != train for k, train in
        ((OPPOSITE[k], v[0]) for k, v in targets.items())):
        raise PermissionError("Fusion requires both true cross-volume folds")
    arrays = [targets[s][1] for s in TRAIN]
    x = np.concatenate(arrays)
    target = np.concatenate([y[s] for s in TRAIN]) == 1
    if len(set(target.tolist())) != 2 or not all(len(a) for a in arrays):
        raise ValueError("Insufficient cross-volume supervision")
    regularization = 1.0
    lr = LogisticRegression(C=regularization, max_iter=1000, tol=1e-8).fit(x, target)

    def objective(coef):
        z = coef[0] + x @ coef[1:]
        residual = expit(z) - target
        loss = np.logaddexp(0, z).sum() - target @ z + np.dot(coef[1:], coef[1:]) / (2 * regularization)
        grad = np.r_[residual.sum(), x.T @ residual + coef[1:] / regularization]
        return loss, grad

    constrained = minimize(objective, np.zeros(4), jac=True, method="L-BFGS-B",
                           bounds=[(None, None), (0, None), (0, None), (0, None)],
                           options={"maxiter": 1000, "ftol": 1e-12})
    if not constrained.success:
        raise RuntimeError(constrained.message)
    return dict(logit_fusion=np.r_[lr.intercept_, lr.coef_[0]].tolist(),
                monotone_fusion=constrained.x.tolist())


def component_head(seed):
    out = directory(seed)
    receipt = read(out / "components.json")
    checkpoint = out / "components.pkl"
    if receipt["seed"] != seed or receipt["model_sha256"] != sha(checkpoint) or receipt["code"] != source_hashes():
        raise ValueError("S/M2 component checkpoint provenance differs")
    return pickle.loads(checkpoint.read_bytes()), receipt


def predict_components(head, x, hc, m2):
    s, probes = head
    a = s.predict_proba(np.column_stack((x, hc)))[:, 1]
    b = np.mean([m.predict_proba(m2)[:, 1] for m in probes], axis=0)
    return a, b


def main():
    setup("meta")
    path = OUT / "fusion.json"
    if path.exists():
        if read(path)["code"] != source_hashes():
            raise ValueError("Frozen fusion recipe changed")
        return
    targets, evidence, y = {}, {}, {}
    for target in TRAIN:
        seed = OPPOSITE[target]
        run, _ = source(target)
        verify_outputs(run, "candidates_done.json", ["short_pool.npz"])
        verify_outputs(run, "visual_descriptors.json", ["short_vision.npz"])
        verify_outputs(run, "e11_training_tables.json", ["short_training_labels.npz"])
        path_gap = directory(target) / f"gap_from_{seed}.npz"
        gap = load(path_gap)
        rows = gap["rows"]
        gate = load(directory(target) / "cross_gate.npz")
        np.testing.assert_array_equal(gate["rows"], rows)
        checkpoint = OUT / f"fold{seed}" / "sealed.json"
        frozen = read(checkpoint)
        if (gap["fit_seed"].item() != seed or gap["target_seed"].item() != target or
            gate["fit_seed"].item() != seed or frozen["contract"]["seed"] != seed or
            frozen["checkpoint_sha256"] != gap["checkpoint_sha256"].item()):
            raise ValueError("GapNet OOF provenance differs")
        x = load(run / "short_pool.npz", ["X"])["X"]
        vision = load(run / "short_vision.npz", ["rows", "hc", "M2"])
        target_y = load(run / "short_training_labels.npz", ["y"])["y"]
        order = np.argsort(vision["rows"])
        idx = np.searchsorted(vision["rows"][order], rows)
        if (idx >= len(order)).any() or not np.array_equal(vision["rows"][order[idx]], rows):
            raise ValueError("Incomplete cross-volume S/M2 coverage")
        keep = np.isin(target_y[rows], (1, 2))
        head, receipt = component_head(seed)
        f = order[idx[keep]]
        s, m = predict_components(head, x[rows[keep]], vision["hc"][f], vision["M2"][f])
        targets[target] = (seed, matrix(s, m, gap["probability"][keep]))
        y[target] = target_y[rows[keep]]
        evidence[target] = dict(fit_seed=seed, target_seed=target, gate_rows=len(rows),
                                known_rows=int(keep.sum()), positives=int((y[target] == 1).sum()),
                                gap_sha256=sha(path_gap), fold_sha256=sha(checkpoint),
                                component_sha256=receipt["model_sha256"], rows_sha256=row_hash(rows[keep]))
    models = fit(targets, y)
    publish(path, dict(coefficients=models, folds=evidence, code=source_hashes(),
                       seed=SPEC["seed"], validation_fit_used=False, test_data_accessed=False))


if __name__ == "__main__":
    main()
