from functools import lru_cache

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import binom


def _pmf(n, p):
    return binom.pmf(np.arange(n + 1), n, p)


def rolling_gap(g, m, p):
    if g > m:
        return 0.5
    fa, fb = _pmf(g - 1, p), _pmf(g, p)
    p0 = float(np.sum(fa * fb[: g]))
    p1 = float(np.sum(fa * fb[1: g + 1]))
    return 0.5 - 0.25 * (p0 + p1)


def rolling(m, T, p, min_gap=2):
    gaps = np.arange(min_gap, T)
    w = T - gaps
    c = np.array([rolling_gap(int(g), m, p) for g in gaps])
    return float(np.sum(w * c) / np.sum(w))


def rolling_rare_limit(m, T, min_gap=2):
    gaps = np.arange(min_gap, T)
    w = T - gaps
    return 0.5 - 0.25 * float(np.sum(w[gaps <= m]) / np.sum(w))


def beta_pair(n, g, p, a=1.0, b=1.0):
    fu, fa = _pmf(n, p), _pmf(g - 1, p)
    u = np.arange(n + 1)[:, None]
    A = np.arange(g)[None, :]
    w = fu[:, None] * fa[None, :]
    si = (u + a) / (n + a + b)

    def late(y):
        return (u + a + y + A) / (n + g + a + b)

    d1 = si - late(1)
    d0 = late(0) - si
    tol = 1e-12
    h1 = np.where(d1 > tol, 1.0, np.where(d1 < -tol, 0.0, 0.5))
    h0 = np.where(d0 > tol, 1.0, np.where(d0 < -tol, 0.0, 0.5))
    return 0.5 * float(np.sum(w * h1) + np.sum(w * h0))


def beta(burn_in, T, p, a=1.0, b=1.0, min_gap=2):
    num = 0.0
    den = 0
    for i in range(T):
        for j in range(i + min_gap, T):
            num += beta_pair(burn_in + i, j - i, p, a, b)
            den += 1
    return num / den


def beta_large_history_gap(g, p):
    fa = _pmf(g - 1, p)
    A = np.arange(g)
    return 0.5 * float(np.sum(fa[A < g * p - 1]) + np.sum(fa[A > g * p]))


def beta_large_history(T, p, min_gap=2):
    gaps = np.arange(min_gap, T)
    w = T - gaps
    c = np.array([beta_large_history_gap(int(g), p) for g in gaps])
    return float(np.sum(w * c) / np.sum(w))


def expanding_clt_rate(T, p):
    return 0.5 - (4.0 / 3.0) / np.sqrt(2 * np.pi * p * (1 - p) * T)


def beta_binomial_logpmf(k, n, a, b):
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            + betaln(k + a, n - k + b) - betaln(a, b))


def mixture_concordance(fn, alpha, beta_, n_nodes=64, **kw):
    x, wq = np.polynomial.legendre.leggauss(n_nodes)
    ps = 0.5 * (x + 1)
    wq = 0.5 * wq
    from scipy.stats import beta as beta_dist
    dens = beta_dist.pdf(ps, alpha, beta_)
    disc = 2 * ps * (1 - ps)
    vals = np.array([fn(p=float(p), **kw) for p in ps])
    weight = wq * dens * disc
    return float(np.sum(weight * vals) / np.sum(weight))


@lru_cache(maxsize=None)
def brier_rolling(m, p):
    return p * (1 - p) + p * (1 - p) / m


def brier_beta(n, p, a=1.0, b=1.0):
    u = np.arange(n + 1)
    s = (u + a) / (n + a + b)
    return p * (1 - p) + float(np.sum(_pmf(n, p) * (s - p) ** 2))
