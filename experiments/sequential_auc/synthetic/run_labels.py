import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sauc import labels as L
from sauc.pairs import replay

OUT = ROOT / "results" / os.environ.get("SAUC_LABELS_OUT", "synthetic_labels")
NAMES = ["roll4", "roll12", "roll26", "beta", "ewma90", "multi", "last", "anti12", "oracle", "lrq"]
MEMORY = {"roll4": 4, "roll12": 12, "roll26": 26, "multi": 26, "last": 1}


def hist_features(Y, t):
    return np.stack([L._rolling(Y, t, 4), L._rolling(Y, t, 12), L._rolling(Y, t, 26),
                     Y[np.asarray(t) - 1].astype(float)], axis=-1)


def install_lrq(proc, rng, burn):
    P, Y, _ = L.simulate(proc, rng, 2000, burn)
    t = np.arange(26, burn)
    X = hist_features(Y, t).reshape(-1, 4)
    y = Y[t].ravel()
    model = LogisticRegression(C=10.0, max_iter=500).fit(X, y)
    w, b = model.coef_[0], model.intercept_[0]

    def lrq(Yh, Ph, tt):
        f = hist_features(Yh, tt)
        return 1 / (1 + np.exp(-(f @ w + b)))

    L.SCORERS["lrq"] = lrq


def boot_ci(acc, rng, B=400):
    num = acc.num.sum((1, 2))
    den = acc.den.sum((1, 2))
    W = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), size=B)
    stat = (W @ num) / (W @ den)
    return np.quantile(stat, [0.025, 0.975])


def run_config(cfg, R, G, seed):
    proc = L.PROCESSES[cfg["process"]]()
    rows = []
    rng = np.random.default_rng(seed)
    for r in range(R):
        install_lrq(proc, rng, cfg["burn"])
        out = L.run_replicate(proc, rng, G, cfg["burn"], cfg["T"], NAMES, min_gap=2)
        brier = out.pop("_brier")
        for (name, est), val in out.items():
            row = dict(config=cfg["id"], rep=r, scorer=name, estimator=est)
            if isinstance(val, float):
                row.update(value=val, num=np.nan, den=np.nan)
            else:
                row.update(value=val.value(), num=val.num.sum(), den=val.den.sum())
                if est in ("naive", "rhr_pool", "rhr_oracle", "elr_pool", "elr_markov", "elr_lrq", "dr_markov", "dr_lrq"):
                    lo, hi = boot_ci(val, rng)
                    row.update(ci_lo=lo, ci_hi=hi)
                if est == "naive" and name in MEMORY:
                    n, d = val.masked(gap_lo=MEMORY[name] + 1)
                    row_d = dict(config=cfg["id"], rep=r, scorer=name, estimator="disjoint",
                                 value=n.sum() / d.sum() if d.sum() > 0 else np.nan,
                                 num=n.sum(), den=d.sum())
                    rows.append(row_d)
            row["brier"] = brier.get(name, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


CONFIGS = [
    ("S1_p03_T13", "S1_p03", 13), ("S1_p03_T26", "S1_p03", 26), ("S1_p03_T52", "S1_p03", 52),
    ("S1_p10_T26", "S1_p10", 26), ("S1_p30_T26", "S1_p30", 26),
    ("S2_T26", "S2_hetero", 26), ("S3_T26", "S3_beta", 26),
    ("S4pos_T26", "S4_pos", 26), ("S4neg_T26", "S4_neg", 26),
    ("S5_T26", "S5_logar", 26), ("S6_T26", "S6_season", 26), ("S6_T52", "S6_season", 52),
    ("S7_T26", "S7_regime", 26),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    R, G = (4, 300) if a.quick else (40, 400)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(k, c, R, G, a.quick) for k, c in enumerate(CONFIGS)
            if a.quick or not (OUT / f"{c[0]}.csv").exists()]
    if a.quick:
        for j in jobs:
            _job(j)
        return
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(_job, jobs):
            print(row, flush=True)
            with open(OUT / "runtime.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")


def _job(job):
    k, (cid, proc, T), R, G, quick = job
    cfg = dict(id=cid, process=proc, T=T, burn=60)
    t0 = time.time()
    df = run_config(cfg, R, G, seed=1000 + k)
    sec = time.time() - t0
    if quick:
        print(cid, f"{sec:.1f}s")
        print(df.groupby(["scorer", "estimator"]).value.mean().unstack().round(3))
    else:
        df.to_csv(OUT / f"{cid}.csv", index=False)
    return dict(config=cid, R=R, G=G, seconds=round(sec, 1))


if __name__ == "__main__":
    main()
