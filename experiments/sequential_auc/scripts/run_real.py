import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import platform
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sauc import real as R
from sauc.pairs import PairAccumulator

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CONFIG = {
    "ECL": dict(eval_weeks=(69, 109), train_weeks=(28, 68), m_list=(4, 8, 12, 26), lag=16,
                shifts=(13, 52), block_shift=52),
    "Ausgrid": dict(eval_weeks=(64, 104), train_weeks=(28, 63), m_list=(4, 8, 12, 26), lag=16,
                    shifts=(13, 52), block_shift=52),
    "London": dict(eval_weeks=(36, 52), train_weeks=(20, 35), m_list=(4, 8, 12), lag=8,
                   shifts=(13,), block_shift=13),
    "Ausgrid3": dict(eval_weeks=(113, 153), train_weeks=(77, 112), m_list=(4, 8, 12, 26), lag=16,
                     shifts=(13, 52), block_shift=52),
    "London2": dict(eval_weeks=(36, 52), train_weeks=(20, 35), m_list=(4, 8, 12), lag=8,
                    shifts=(13,), block_shift=13),
}
NAIVE_FS = ["F0", "F1", "F2", "F3m4", "F3m8", "F3m12", "F3m26", "F4", "F7"]
RHR_FS = ["F1", "F2", "F3m4", "F3m12", "F4", "F7"]
KINDS = ["lr", "hgb", "mlp"]


def make_model(kind, seed):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed)
    return make_pipeline(StandardScaler(), MLPClassifier((37, 17), batch_size=1024, max_iter=30,
                                                         random_state=seed, alpha=1e-4))


def null_loads(x, train_weeks, rng):
    n_weeks = x.shape[0] // R.WEEK
    cube = x[: n_weeks * R.WEEK].reshape(n_weeks, R.WEEK, -1)
    pool = cube[train_weeks[0]:train_weeks[1]]

    def draw(k):
        pick = rng.integers(len(pool), size=(k, R.WEEK, cube.shape[2]))
        return np.take_along_axis(pool, pick, axis=0)

    return draw(n_weeks).reshape(-1, cube.shape[2]), draw


def persist_loads(x, train_weeks, rng, rho):
    n_weeks = x.shape[0] // R.WEEK
    cube = x[: n_weeks * R.WEEK].reshape(n_weeks, R.WEEK, -1)
    pool = cube[train_weeks[0]:train_weeks[1]]
    P = len(pool)

    def chain(prev, k):
        idx = np.empty((k,) + pool.shape[1:], dtype=int)
        for t in range(k):
            nxt = prev + 1
            ok = (rng.random(prev.shape) < rho) & (nxt < P)
            prev = np.where(ok, nxt, rng.integers(P, size=prev.shape))
            idx[t] = prev
        return idx

    idx = chain(rng.integers(P, size=pool.shape[1:]), n_weeks)

    def draw_from(prev, k):
        return np.take_along_axis(pool, chain(prev, k), axis=0).reshape(-1, cube.shape[2])

    return np.take_along_axis(pool, idx, axis=0).reshape(-1, cube.shape[2]), idx, draw_from


def label_scorers(x, t_rows, strict, name, n_weeks_back=None):
    t_rows = np.asarray(t_rows)
    first = (R.WINDOW + R.HORIZON + R.WEEK - 1) // R.WEEK + 1
    max_back = min(int(t_rows.max() // R.WEEK) - first, 52)
    back = np.arange(1, max_back + 1)
    hrs = (t_rows[:, None] - back[None, :] * R.WEEK)
    valid = hrs >= first * R.WEEK
    uniq = np.unique(hrs[valid])
    q, _, _ = R.window_stats(x, uniq - R.HORIZON)
    lab = x[uniq] > q if strict else x[uniq] >= q
    pos = np.searchsorted(uniq, np.where(valid, hrs, uniq[0]))
    L = lab[pos] * valid[..., None]
    v = valid[..., None].astype(float)
    f12 = L[:, :12].sum(1) / np.maximum(v[:, :12].sum(1), 1)
    beta = (L.sum(1) + 1) / (v.sum(1) + 2)
    w = 0.9 ** np.arange(L.shape[1])[None, :, None] * v
    ewma = (L * w).sum(1) / np.maximum(w.sum(1), 1e-9)
    return {"lab_freq12": f12, "lab_beta": beta, "lab_ewma": ewma}


class Scorer:
    def __init__(self, models, name, cfg, strict):
        self.models, self.name, self.cfg, self.strict = models, name, cfg, strict

    def __call__(self, x, weeks, fs_list):
        hours = R.week_hours(weeks)
        task = R.build(x, hours, self.name, self.cfg["m_list"], self.cfg["lag"], self.strict)
        n, C = task["y"].shape
        out = {}
        for key, mdl in self.models.items():
            kind, fs, seed = key
            if fs not in fs_list:
                continue
            X = R.design(task, fs, self.cfg["lag"])
            out[f"{kind}_{fs}" + ("" if seed == 101 else f"_s{seed}")] = \
                mdl.predict_proba(X)[:, 1].reshape(n, C)
        out.update(label_scorers(x, hours, self.strict, self.name))
        return task["y"], task["active"], out


def to_units(a, n_w):
    return a.reshape(n_w, R.WEEK * a.shape[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--set", default="A")
    ap.add_argument("--strict", type=int, default=1)
    ap.add_argument("--no-rhr", action="store_true")
    ap.add_argument("--null", type=int, default=None)
    ap.add_argument("--persist", type=float, default=None,
                    help="with --null: persistent known generator with continuation prob RHO")
    ap.add_argument("--rhr-lite", action="store_true", help="RHR pool + shift13 only, no block")
    ap.add_argument("--quant", type=float, default=None, help="E7: threshold quantile (default 0.97)")
    ap.add_argument("--thr-block", type=int, default=0, help="E7: freeze threshold in blocks of H hours")
    ap.add_argument("--elr", action="store_true",
                    help="naive + early-label replica (ELR) only, no RHR; saves arrays for E1")
    a = ap.parse_args()
    if a.elr and not a.rhr_lite:
        a.no_rhr = True
    if a.quant is not None:
        R.QUANT = a.quant
    R.THR_BLOCK = a.thr_block
    cfg = CONFIG[a.dataset]
    tag = f"{a.dataset}_{a.set}_{'gt' if a.strict else 'ge'}" + (f"_null{a.null}" if a.null is not None else "") + (f"_p{a.persist:g}" if a.persist is not None else "") + ("_elr" if a.elr else "") + ("_lite" if a.rhr_lite else "") \
        + (f"_q{round(a.quant * 100)}" if a.quant is not None else "") + (f"_blk{a.thr_block}" if a.thr_block else "")
    out_dir = ROOT / "results" / "real" / tag
    if (out_dir / "run.json").exists():
        print("exists", tag)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rng = np.random.default_rng(20261220 + (a.null or 0) + (7 if a.elr else 0))
    x_all = R.load(a.dataset)
    set_a, set_b = R.customer_sets(x_all.shape[1])
    cols = set_a if a.set == "A" else set_b
    x = x_all[:, cols].astype(float)
    assert np.isfinite(x).all(), "non-finite loads in the evaluated customer set"
    draw = None
    if a.null is not None:
        if a.persist is not None:
            x, src_idx, draw_from = persist_loads(x, cfg["train_weeks"], rng, a.persist)
        else:
            x, draw = null_loads(x, cfg["train_weeks"], rng)
    C = x.shape[1]
    tw = np.arange(*cfg["train_weeks"])
    ew = np.arange(*cfg["eval_weeks"])
    E = len(ew)
    assert tw.max() < ew.min() - 1 and ew.max() * R.WEEK + R.WEEK <= x.shape[0]

    train = R.build(x, R.week_hours(tw), a.dataset, cfg["m_list"], cfg["lag"], bool(a.strict))
    keep = train["active"].ravel()
    ytr = train["y"].ravel()[keep]
    models = {}
    fit_log = []
    for kind in KINDS:
        fs_here = NAIVE_FS if kind != "mlp" else ["F1", "F2", "F3m4", "F3m8", "F3m12", "F3m26", "F4", "F7"]
        if a.null is not None:
            fs_here = RHR_FS
        for fs in fs_here:
            if fs.startswith("F3m") and int(fs[3:]) not in cfg["m_list"]:
                continue
            seeds = [101, 202, 303] if (kind == "mlp" and fs in ("F2", "F3m12") and a.null is None) else [101]
            for seed in seeds:
                t0 = time.time()
                X = R.design(train, fs, cfg["lag"])[keep]
                models[(kind, fs, seed)] = make_model(kind, seed).fit(X, ytr)
                fit_log.append(dict(kind=kind, fs=fs, seed=seed, seconds=round(time.time() - t0, 1)))
    print(tag, "fitted", len(models), f"{time.time() - t_start:.0f}s", flush=True)
    scorer = Scorer(models, a.dataset, cfg, bool(a.strict))

    y, act, S = scorer(x, ew, NAIVE_FS)
    names = list(S)
    yu, au = to_units(y, E), to_units(act, E)
    Su = {n: to_units(S[n], E) for n in names}
    cluster = np.tile(np.arange(C), R.WEEK)
    accs = {}
    for n in names:
        acc = PairAccumulator(E, cluster)
        acc.add_naive(yu, Su[n], au)
        accs[(n, "naive")] = acc
    brier = [dict(scorer=n, brier=float(np.mean(((S[n] - y) ** 2)[act])),
                  logloss=float(-np.mean((y * np.log(np.clip(S[n], 1e-6, 1)) +
                                          (1 - y) * np.log(np.clip(1 - S[n], 1e-6, 1)))[act])))
             for n in names]
    rhr_names = [n for n in names if n.startswith("lab_") or
                 (n.split("_")[1] in RHR_FS and len(n.split("_")) == 2)]

    def rescore(worlds, est):
        acc = {n: PairAccumulator(E, cluster) for n in rhr_names}
        for i, x2, late_w in worlds:
            if len(late_w) == 0:
                continue
            y2, a2, S2 = scorer(x2, ew[late_w], RHR_FS)
            y2u, a2u = to_units(y2, len(late_w)), to_units(a2, len(late_w))
            for n in rhr_names:
                acc[n].add(i, yu[i], Su[n][i], y2u, to_units(S2[n], len(late_w)), late_w, au[i], a2u)
        for n in rhr_names:
            accs[(n, est)] = acc[n]

    reach = 14

    def single_worlds(source):
        for i in range(E):
            late = np.arange(i + 2, min(E, i + reach + 1))
            x2 = x.copy()
            hi = R.week_hours([ew[i]])
            for c in range(C):
                x2[hi, c] = x[R.week_hours([source(i, c)]), c]
            yield i, x2, late

    if not a.no_rhr:
        for L in ((13,) if a.rhr_lite else cfg["shifts"]):
            rescore(single_worlds(lambda i, c, L=L: ew[i] - L), f"rhr_shift{L}")
            print(tag, f"rhr_shift{L}", f"{time.time() - t_start:.0f}s", flush=True)
        rescore(single_worlds(lambda i, c: int(rng.integers(tw[0], tw[-1] + 1))), "rhr_pool")
        print(tag, "rhr_pool", f"{time.time() - t_start:.0f}s", flush=True)

        def block_worlds(L):
            for i in range(E):
                for j in range(i + 2, min(E, i + reach + 1)):
                    x2 = x.copy()
                    src = R.week_hours(np.arange(ew[i], ew[j] - 1) - L)
                    dst = R.week_hours(np.arange(ew[i], ew[j] - 1))
                    x2[dst] = x[src]
                    yield i, x2, np.array([j])

        if not a.rhr_lite:
            rescore(block_worlds(cfg["block_shift"]), f"rhrblock_shift{cfg['block_shift']}")
            print(tag, "rhrblock", f"{time.time() - t_start:.0f}s", flush=True)

    if a.elr:
        other = set_b if a.set == "A" else set_a
        xo = x_all[:, other].astype(float)
        xo = xo[:, np.isfinite(xo).all(0)]
        if a.null is not None:
            if a.persist is not None:
                xo, _, _ = persist_loads(xo, cfg["train_weeks"], np.random.default_rng(99 + a.null), a.persist)
            else:
                xo, _ = null_loads(xo, cfg["train_weeks"], np.random.default_rng(99 + a.null))
        tr_o = R.build(xo, R.week_hours(tw), a.dataset, cfg["m_list"], cfg["lag"], bool(a.strict))
        keep_o = tr_o["active"].ravel()
        ev_task = R.build(x, R.week_hours(ew), a.dataset, cfg["m_list"], cfg["lag"], bool(a.strict))
        q_nu = {}
        for kind, fs in [("lr", "F2"), ("hgb", "F2"), ("lr", "F4"), ("hgb", "F4")]:
            if f"{kind}_{fs}" in Su:
                q_nu[f"in_{kind}{fs}"] = Su[f"{kind}_{fs}"]
            mdl = make_model(kind, 404).fit(R.design(tr_o, fs, cfg["lag"])[keep_o],
                                            tr_o["y"].ravel()[keep_o])
            qx = mdl.predict_proba(R.design(ev_task, fs, cfg["lag"]))[:, 1].reshape(-1, C)
            q_nu[f"xf_{kind}{fs}"] = to_units(qx, E)
        trf = np.where(train["active"], train["y"], np.nan).reshape(len(tw), R.WEEK * C)
        q_nu["pool"] = np.broadcast_to(np.nan_to_num(np.nanmean(trf, 0), nan=0.0), yu.shape)
        for nu, q in q_nu.items():
            for n in names:
                acc = PairAccumulator(E, cluster)
                for i in range(E):
                    j = np.arange(i + 2, E)
                    acc.add_soft(i, q[i], Su[n][i], yu[j], Su[n][j], j, au[i], au[j])
                accs[(n, "elr_" + nu)] = acc
        np.savez_compressed(out_dir / "arrays.npz", y=yu, act=au, cluster=cluster,
                            **{f"q_{k}": v.astype(np.float32) for k, v in q_nu.items()},
                            **{f"s_{n}": Su[n].astype(np.float32) for n in names})
        print(tag, "elr", f"{time.time() - t_start:.0f}s", flush=True)

    if a.null is not None:
        def truth_worlds():
            for i in range(E):
                late = np.arange(i + 2, min(E, i + reach + 1))
                x2 = x.copy()
                if a.persist is not None:
                    fresh = draw_from(src_idx[ew[i] - 1], len(ew) - i)
                else:
                    fresh = draw(len(ew) - i)
                x2[ew[i] * R.WEEK: ew[-1] * R.WEEK + R.WEEK] = fresh.reshape(-1, C)
                yield i, x2, late
        rescore(truth_worlds(), "truthB")

    rows = []
    tens = {}
    for (n, est), acc in accs.items():
        rows.append(dict(scorer=n, estimator=est, value=acc.value(), den=acc.den.sum(),
                         value_le14=acc.value(gap_hi=reach)))
        tens[f"{n}|{est}|num"] = acc.num.astype(np.float32)
        tens[f"{n}|{est}|den"] = acc.den.astype(np.float32)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(brier).to_csv(out_dir / "brier.csv", index=False)
    pd.DataFrame(fit_log).to_csv(out_dir / "fit_log.csv", index=False)
    np.savez_compressed(out_dir / "tensors.npz", **tens)
    info = dict(command=" ".join(sys.argv), dataset=a.dataset, set=a.set, strict=a.strict,
                null=a.null, customers=cols.tolist(), train_weeks=cfg["train_weeks"],
                eval_weeks=cfg["eval_weeks"], seconds=round(time.time() - t_start, 1),
                max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1),
                python=platform.python_version(), active_share=float(act.mean()),
                event_rate=float(y[act].mean()))
    (out_dir / "run.json").write_text(json.dumps(info, indent=1))
    print(tag, "done", info["seconds"], flush=True)


if __name__ == "__main__":
    main()
