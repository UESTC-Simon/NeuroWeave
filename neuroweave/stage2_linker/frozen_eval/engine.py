"""Load shared historical prediction code under the freeze's active guard."""

import pickle
import sys
from types import SimpleNamespace

import numpy as np
import sitecustomize as access

from freeze import HISTORY, MODEL, ROOT, RUN, SM2, V3

OLD_SM2 = ROOT / "runs" / SM2.name
OLD_AB = ROOT / "runs/pytc_ab_frozen_test_20261126"
OLD_GRN = ROOT / "runs/pytc_grn3_frozen_test_20261123"
PREDICTION = RUN / "e13v3_m2_prediction.npz"


def v3_imports():
    sys.path.insert(0, str(V3))
    from common_v3 import setup
    from io_e13 import historical_imports

    historical_imports()
    return setup


def bridge_builder():
    # The bridge provider imports E7 helpers whose configuration uses pathlib.
    # Keep the original audit hook installed for every import and file access.
    values = vars(access).copy()
    values.update(ROOT=ROOT, VAL=ROOT / "data/base/val/seed100", RUNS=RUN)
    sys.modules["sitecustomize"] = SimpleNamespace(**values)
    try:
        from candidates_e11 import bridges
    finally:
        sys.modules["sitecustomize"] = access
    return bridges


def historical_test():
    access.OLD_OUTPUT = str(OLD_GRN)
    sys.path.insert(0, str(SM2))
    from historical_test import setup

    return setup


def model():
    return pickle.loads(MODEL.read_bytes())


def arrays(path, keys=None):
    with np.load(path, allow_pickle=False) as handle:
        return {k: handle[k] for k in (keys or handle.files)}
