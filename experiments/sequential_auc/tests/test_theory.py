import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sauc import exact as E
from sauc import labels as L
from sauc.pairs import PairAccumulator


def mc_concordance(scorer, p, burn, T, G=40000, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.random((burn + T, G)) < p
    ev = np.arange(burn, burn + T)
    S = L.SCORERS[scorer](Y, None, ev)
    acc = PairAccumulator(T, np.zeros(G, dtype=int))
    acc.add_naive(Y[ev], S)
    num, den = acc.num.sum(), acc.den.sum()
    v = num / den
    se = np.sqrt(v * (1 - v) / den) * 3
    return v, se


def test_reference_values():
    assert abs(E.rolling(12, 13, 0.03) - 0.277479) < 1e-6
    assert abs(E.beta(60, 13, 0.03) - 0.061026) < 1e-6


@pytest.mark.parametrize("p,T", [(0.03, 13), (0.10, 26), (0.30, 13)])
def test_rolling_mc(p, T):
    v, se = mc_concordance("roll12", p, 60, T)
    assert abs(v - E.rolling(12, T, p)) < 4 * se + 1e-3


@pytest.mark.parametrize("p,T", [(0.03, 13), (0.10, 13)])
def test_beta_mc(p, T):
    v, se = mc_concordance("beta", p, 60, T)
    assert abs(v - E.beta(60, T, p)) < 4 * se + 1e-3


def test_sign_flip_symmetry():
    v1, _ = mc_concordance("roll12", 0.1, 60, 13, seed=3)
    v2, _ = mc_concordance("anti12", 0.1, 60, 13, seed=3)
    assert abs(v1 + v2 - 1) < 1e-12


def test_large_history_limit():
    assert abs(E.beta(1000, 13, 0.03) - E.beta_large_history(13, 0.03)) < 2e-3


def test_no_future_in_scorers():
    rng = np.random.default_rng(1)
    Y = rng.random((80, 50)) < 0.2
    t = np.arange(60, 80)
    for name in ["roll4", "roll12", "roll26", "beta", "ewma90", "multi", "last"]:
        a = L.SCORERS[name](Y, None, t)
        for k, tt in enumerate(t):
            Y2 = Y.copy()
            Y2[tt:] = ~Y2[tt:]
            b = L.SCORERS[name](Y2, None, np.array([tt]))
            assert np.allclose(a[k], b[0]), name


def test_rhr_unbiased_iid():
    rng = np.random.default_rng(7)
    vals = []
    for _ in range(6):
        out = L.run_replicate(L.PROCESSES["S1_p10"](), rng, 600, 60, 13, ["roll12", "beta"],
                              truth=False, surrogates=("pool",), block_lags=())
        vals.append(out[("roll12", "rhr_pool")].value())
    assert abs(np.mean(vals) - 0.5) < 0.01


def test_elr_soft_with_observed_labels_equals_naive():
    from sauc.pairs import PairAccumulator
    rng = np.random.default_rng(3)
    T, G = 12, 50
    y = rng.random((T, G)) < 0.2
    s = rng.random((T, G))
    a = PairAccumulator(T, np.arange(G))
    a.add_naive(y, s)
    b = PairAccumulator(T, np.arange(G))
    for i in range(T):
        j = np.arange(i + 1, T)
        b.add_soft(i, y[i].astype(float), s[i], y[j], s[j], j)
    assert np.allclose(a.num, b.num) and np.allclose(a.den, b.den)


def test_elr_oracle_matches_cross_replica_truth_under_persistence():
    from sauc import labels as L
    proc = L.PROCESSES["S4_pos"]()
    rng = np.random.default_rng(11)
    names = ["roll12", "beta"]
    num = {(n, e): 0.0 for n in names for e in ("elr_oracle", "truthB")}
    den = dict(num)
    for _ in range(6):
        out = L.run_replicate(proc, rng, 400, 60, 26, names, surrogates=(), block_lags=(),
                              elr=("oracle",))
        for n in names:
            for e in ("elr_oracle", "truthB"):
                num[(n, e)] += out[(n, e)].num.sum()
                den[(n, e)] += out[(n, e)].den.sum()
    for n in names:
        v = {e: num[(n, e)] / den[(n, e)] for e in ("elr_oracle", "truthB")}
        assert abs(v["elr_oracle"] - v["truthB"]) < 0.02, (n, v)
