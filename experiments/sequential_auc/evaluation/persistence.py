import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary" / "real_persistence.csv"
LAGS = (1, 2, 3, 4, 8, 12)
NUIS = ("pool", "xf_lrF2", "xf_hgbF2", "xf_lrF4", "xf_hgbF4")


def sums(y, act, q, cluster, k):
    r = (y.astype(float) - q)
    m = (act[:-k] & act[k:]).astype(float)
    a, b = r[:-k] * m, r[k:] * m
    C = cluster.max() + 1
    f = lambda v: np.bincount(cluster, weights=v.sum(0), minlength=C)
    return f(a * b), f(a * a), f(b * b)


def main(tags, out=None):
    out = out or OUT
    rng = np.random.default_rng(31)
    rows = []
    for tag in tags:
        path = ROOT / "results" / "real" / tag / "arrays.npz"
        if not path.exists():
            continue
        z = np.load(path)
        y, act, cl = z["y"], z["act"].astype(bool), z["cluster"]
        C = cl.max() + 1
        W = rng.multinomial(C, np.full(C, 1 / C), size=2000)
        for nu in NUIS:
            if f"q_{nu}" not in z:
                continue
            q = z[f"q_{nu}"].astype(float)
            for k in LAGS:
                if k >= y.shape[0]:
                    continue
                xy, xx, yy = sums(y, act, q, cl, k)
                est = xy.sum() / np.sqrt(xx.sum() * yy.sum())
                bs = (W @ xy) / np.sqrt((W @ xx) * (W @ yy))
                lo, hi = np.quantile(bs, [0.025, 0.975])
                rows.append(dict(tag=tag, nuisance=nu, lag=k, rho=est, lo=lo, hi=hi))
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        print(df.pivot_table(index=["tag", "nuisance"], columns="lag", values="rho").round(3))
    return df


if __name__ == "__main__":
    default = [f"{d}_A_gt_elr" for d in ("ECL", "Ausgrid", "London")] + \
              [f"{d}_A_gt_null1_elr" for d in ("ECL", "Ausgrid", "London")]
    args = sys.argv[1:]
    main(args or default, None if not args else OUT.with_name(OUT.stem + "_extra.csv"))
