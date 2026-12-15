"""Match the frozen seed100 scores, decisions and A→B prediction on CPU."""

import numpy as np

from engine import bridge_builder, model, v3_imports
from freeze import CONTRACT, DEPLOYMENT, RUN, locked_contract, publish, sha, stage


def main():
    stage("val")
    frozen = locked_contract()
    setup = v3_imports()
    from io_e13 import LONG
    from long_contract import load, read_validation_bank
    from selection_e13 import Decisions, Policy
    from validate_e13 import PhysicalReplay, short_assets
    from validate_v3 import predict

    models = model()
    sealed = load(DEPLOYMENT)
    setup("val", RUN, (5,))
    bridges = bridge_builder()
    from physical_m2 import Decode

    d = Decode()
    short, features, _ = short_assets(d)
    long = load(LONG / "long_features.npz")
    for k in ("p1", "p2"):
        np.testing.assert_array_equal(long[k], d.q[k])
    np.testing.assert_array_equal(long["source_candidate_index"], d.q["source"])
    routes = bridges(short, d.g.geom["voxel_counts"])
    scores, coverage = predict(models, features, long, routes, read_validation_bank())
    differences = {}
    for k, value in scores.items():
        np.testing.assert_array_equal(value, sealed[k])
        differences[k] = float(np.max(np.abs(value - sealed[k]), initial=0))
    policy = Policy(tuple(frozen["policy"]["short"]), tuple(frozen["policy"]["long"]), frozen["policy"]["bridge"])
    selector = Decisions(short, d.q, routes, scores)
    selected, _, bridge, _ = selector.apply(policy)
    np.testing.assert_array_equal(selected, sealed["selected_edge_mask"])
    np.testing.assert_array_equal(bridge, sealed["bridge_rows"])
    physical, labels, mechanics = PhysicalReplay(d.g, selector)(policy)
    np.testing.assert_array_equal(labels, sealed["labels"])
    assert mechanics == frozen["validation_mechanics"]
    assert physical["nerl_percent"] == frozen["validation_metrics"]["nerl_percent"]
    assert physical["voi"] == frozen["validation_metrics"]["voi"]
    assert physical["false_merges"] == frozen["validation_false_merges"]
    publish(RUN / "val_equivalence.json", dict(split="base/val/seed100", passed=True, cpu_only=True,
            GT_read=False, test_access="deny", contract_sha256=sha(CONTRACT), source_sha256=sha(__file__),
            max_abs_diff=differences, short_coverage=coverage, physical=physical, mechanics=mechanics))
    print("Validation equivalence", physical["nerl_percent"], physical["voi"], differences, flush=True)


if __name__ == "__main__":
    main()
