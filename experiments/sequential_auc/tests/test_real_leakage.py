import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sauc import real as R


def test_features_ignore_future_loads():
    rng = np.random.default_rng(0)
    x = rng.lognormal(size=(40 * R.WEEK, 3))
    t = np.array([35 * R.WEEK + 5, 36 * R.WEEK + 17])
    a = R.build(x, t, "ECL")
    for k, tt in enumerate(t):
        x2 = x.copy()
        x2[tt - R.HORIZON + 1:] *= rng.uniform(0.5, 3.0, size=x2[tt - R.HORIZON + 1:].shape)
        b = R.build(x2, t[k:k + 1], "ECL")
        for name, blk in a["blocks"].items():
            assert np.allclose(blk[k], b["blocks"][name][0]), name
        assert np.allclose(a["q"][k], b["q"][0])


def test_customer_sets_disjoint():
    for n in (300, 321):
        a, b = R.customer_sets(n)
        assert np.intersect1d(a, b).size == 0 and len(set(a)) == 36 and len(set(b)) == 36
