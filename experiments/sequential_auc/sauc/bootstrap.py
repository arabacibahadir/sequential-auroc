import numpy as np


def _ratio(num, den, W, V=None):
    if V is None:
        return (W @ num.sum((1, 2))) / (W @ den.sum((1, 2)))
    n = np.einsum("bc,bi,cij,bj->b", W, V, num, V, optimize=True)
    d = np.einsum("bc,bi,cij,bj->b", W, V, den, V, optimize=True)
    return n / d


def week_multiplicity(rng, T, B, block):
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None]) % T
    idx = idx.reshape(B, -1)[:, :T]
    V = np.zeros((B, T))
    np.add.at(V, (np.repeat(np.arange(B), T), idx.ravel()), 1.0)
    return V


def intervals(num, den, rng, B=500, block=4, level=0.95):
    C, T, _ = num.shape
    a = (1 - level) / 2
    est = num.sum() / den.sum()
    W = rng.multinomial(C, np.full(C, 1 / C), size=B).astype(float)
    ones_c = np.ones((B, C))
    V = week_multiplicity(rng, T, B, block)
    ones_t = np.ones((B, T))
    s_c = _ratio(num, den, W)
    s_tw = _ratio(num, den, W, V)
    s_t = _ratio(num, den, ones_c, V)
    out = {}
    out["cluster"] = np.nanquantile(s_c, [a, 1 - a])
    out["twoway"] = np.nanquantile(s_tw, [a, 1 - a])
    se = np.sqrt(np.nanvar(s_c) + np.nanvar(s_t))
    out["owen"] = np.array([est - 1.96 * se, est + 1.96 * se])
    _ = ones_t
    return est, out
