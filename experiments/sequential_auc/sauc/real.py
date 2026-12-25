from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DATA = Path(__file__).resolve().parents[3] / "experiments" / "calendar_null"
WEEKDAY_OFFSET = {"ECL": 5, "Ausgrid": 3, "London": 1, "Ausgrid3": 3, "London2": 1}
CONFIRM = Path(__file__).resolve().parents[1] / "data" / "confirm"
WINDOW, HORIZON, WEEK, QUANT = 720, 24, 168, 0.97
THR_BLOCK = 0
LAGS = (0, 1, 2, 3, 6, 12, 23, 24, 25, 47, 48, 72, 96, 120, 144)


def load(name):
    src = CONFIRM if name in ("Ausgrid3", "London2") else DATA
    cube = np.load(src / f"{name}.npy")
    return cube.reshape(-1, cube.shape[2])


def customer_sets(total, size=36):
    a = np.linspace(0, total - 1, size, dtype=int)
    rest = np.setdiff1d(np.arange(total), a)
    b = rest[np.linspace(0, len(rest) - 1, size, dtype=int)]
    assert len(np.unique(a)) == size and len(np.unique(b)) == size
    assert np.intersect1d(a, b).size == 0
    return a, b


def window_stats(x, s):
    s = np.asarray(s)
    if THR_BLOCK:
        s = (s // THR_BLOCK) * THR_BLOCK
    q = np.empty((len(s), x.shape[1]))
    m = np.empty_like(q)
    sd = np.empty_like(q)
    for k0 in range(0, len(s), 1024):
        ss = s[k0:k0 + 1024]
        idx = ss[:, None] - np.arange(WINDOW)[None, ::-1]
        w = x[idx]
        q[k0:k0 + 1024] = np.quantile(w, QUANT, axis=1)
        m[k0:k0 + 1024] = w.mean(1)
        sd[k0:k0 + 1024] = w.std(1, ddof=1)
    return q, m, sd


def build(x, t, name, m_list=(4, 8, 12, 26), lag_control=16, strict=True):
    t = np.asarray(t)
    s = t - HORIZON
    q, mu, sd = window_stats(x, s)
    sd_safe = np.maximum(sd, 1e-6)
    active = (q > 0) & (sd > 0)
    y = x[t] > q if strict else x[t] >= q
    n, C = q.shape
    hour = np.eye(24, dtype=np.float32)[t % 24]
    dow = np.eye(7, dtype=np.float32)[(t // 24 + WEEKDAY_OFFSET[name]) % 7]
    cal = np.broadcast_to(np.hstack([hour, dow])[:, None, :], (n, C, 31))
    norm = lambda v: (v - mu) / sd_safe
    lagged = np.stack([norm(x[s - k]) for k in LAGS], -1)
    lastday = np.stack([norm(x[s - k]) for k in range(24)], -1)
    loadb = np.concatenate([lagged, np.stack([lastday.mean(-1), lastday.std(-1), lastday.max(-1)], -1)], -1)
    blocks = {"cal": cal, "load": loadb, "qpos": ((q - mu) / sd_safe)[..., None]}

    def rate(ks):
        v = np.stack([x[t - k * WEEK] for k in ks], -1)
        exc = v > q[..., None] if strict else v >= q[..., None]
        return np.stack([exc.mean(-1), ((v - q[..., None]) / sd_safe[..., None]).mean(-1)], -1)

    for mm in m_list:
        blocks[f"rate{mm}"] = rate(range(1, mm + 1))
    blocks[f"lag{lag_control}"] = rate(range(lag_control + 1, lag_control + 13))
    daily = np.stack([x[t - 24 * k] for k in range(1, 31)], -1)
    dexc = daily > q[..., None] if strict else daily >= q[..., None]
    wk = np.stack([x[t - k * WEEK] for k in range(1, 13)], -1)
    blocks["daily"] = np.stack([dexc.mean(-1), wk.std(-1) / sd_safe], -1)
    for k in blocks:
        blocks[k] = np.clip(np.asarray(blocks[k], dtype=np.float32), -12, 12)
    return dict(y=y, active=active, q=q, blocks=blocks)


FEATURE_SETS = {
    "F0": ["cal"],
    "F1": ["cal", "load"],
    "F2": ["cal", "load", "qpos"],
    "F3m4": ["cal", "load", "qpos", "rate4"],
    "F3m8": ["cal", "load", "qpos", "rate8"],
    "F3m12": ["cal", "load", "qpos", "rate12"],
    "F3m26": ["cal", "load", "qpos", "rate26"],
    "F4": ["cal", "load", "qpos", "rate12", "daily"],
    "F7": ["cal", "load", "qpos", "LAG"],
}


def design(task, fs, lag_control):
    names = [f"lag{lag_control}" if b == "LAG" else b for b in FEATURE_SETS[fs]]
    X = np.concatenate([task["blocks"][b] for b in names], -1)
    return X.reshape(-1, X.shape[-1])


def week_hours(weeks):
    weeks = np.asarray(weeks)
    return (weeks[:, None] * WEEK + np.arange(WEEK)[None, :]).ravel()
