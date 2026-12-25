import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary" / "e9_feedback.csv"
TAGS = {"Ausgrid": "Ausgrid_A_gt_elr", "London": "London_A_gt_elr", "ECL": "ECL_A_gt_elr",
        "Ausgrid3": "Ausgrid3_A_gt_elr", "London2": "London2_A_gt_elr"}


def logit(p):
    p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def corr_parts(a, b, m, cl, C):
    def dm(v):
        n = np.maximum(m.sum(0), 1)
        return (v - (v * m).sum(0) / n) * m
    a, b = dm(a), dm(b)
    f = lambda v: np.bincount(cl, v.sum(0), minlength=C)
    return f(a * b), f(a * a), f(b * b)


def main():
    rng = np.random.default_rng(909)
    rows = []
    for ds, tag in TAGS.items():
        path = ROOT / "results" / "real" / tag / "arrays.npz"
        if not path.exists():
            continue
        z = np.load(path)
        y, act, cl = z["y"].astype(float), z["act"].astype(bool), z["cluster"]
        C = cl.max() + 1
        W = rng.multinomial(C, np.full(C, 1 / C), size=2000)
        for kind in ("lr", "hgb", "mlp"):
            d = logit(z[f"s_{kind}_F3m12"]) - logit(z[f"s_{kind}_F2"])
            for k in (0, 1, 2, 4, 8):
                if k == 0:
                    a, b, m = d, y, act
                else:
                    a, b, m = d[k:], y[:-k], act[k:] & act[:-k]
                xy, xx, yy = corr_parts(a, b, m.astype(float), cl, C)
                est = xy.sum() / np.sqrt(xx.sum() * yy.sum())
                bs = (W @ xy) / np.sqrt((W @ xx) * (W @ yy))
                rows.append(dict(dataset=ds, kind=kind, lag=k, corr=est,
                                 lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200):
        print(df.pivot_table(index=["dataset", "kind"], columns="lag", values="corr").round(3))


if __name__ == "__main__":
    sys.exit(main())
