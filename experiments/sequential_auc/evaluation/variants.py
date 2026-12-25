import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from confirm import evaluate

OUT = ROOT / "results" / "summary"
MEM = {"Ausgrid": (4, 8, 12, 26), "London": (4, 8, 12), "ECL": (4, 8, 12, 26)}
VARIANTS = {"q97 (primary)": "", "q95": "_q95", "q99": "_q99", "frozen 720 h": "_blk720"}


def e7():
    rng = np.random.default_rng(20261222)
    rows = []
    for ds, ms in MEM.items():
        for name, suf in VARIANTS.items():
            k1, k2, k3 = [], [], []
            tag = f"{ds}_A_gt_elr{suf}"
            evaluate(ds, tag, ms, rng, k1, k2, k3)
            z = np.load(ROOT / "results" / "real" / tag / "arrays.npz")
            pos = float(z["y"][z["act"].astype(bool)].mean())
            a, b = pd.DataFrame(k1), pd.DataFrame(k2)
            for kind in ("lr", "hgb", "mlp"):
                qa = a[(a.kind == kind) & (a.m1 == 4)].iloc[0]
                qb = a[(a.kind == kind) & (a.m1 == 8)].iloc[0]
                c = b[b.kind == kind].iloc[0]
                rows.append(dict(dataset=ds, variant=name, kind=kind, pos_rate=pos,
                                 Q48=qa.Q, Q48_lo=qa.lo, Q48_hi=qa.hi, Q812=qb.Q, Q812_lo=qb.lo, Q812_hi=qb.hi,
                                 auc_diff=c.auc_diff, auc_lo=c.auc_lo, auc_hi=c.auc_hi,
                                 ll_diff=c.logloss_diff, ll_lo=c.ll_lo, ll_hi=c.ll_hi))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e7_variants.csv", index=False)
    return df


def e9():
    per = pd.read_csv(OUT / "real_persistence.csv")
    cov = pd.read_csv(OUT / "elr_band_coverage.csv")
    k2 = pd.read_csv(OUT / "e7_variants.csv")
    rows = []
    for ds in MEM:
        p = per[(per.tag == f"{ds}_A_gt_elr") & (per.nuisance == "pool")].set_index("lag").rho
        g = cov[cov.dataset == ds].groupby("rho")[["truth", "naive"]].mean()
        real = k2[(k2.dataset == ds) & (k2.variant == "q97 (primary)")]
        rows.append(dict(dataset=ds, rho_lag1=p[1], rho_lag4=p[4], rho_lag12=p[12],
                         real_naive_auc_diff=real.auc_diff.mean(), real_ll_diff=real.ll_diff.mean(),
                         real_Q48=real.Q48.mean(),
                         iid_truth=g.loc[0.0, "truth"], iid_naive=g.loc[0.0, "naive"],
                         persist_truth=g.loc[0.7, "truth"], persist_naive=g.loc[0.7, "naive"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e9_ecl.csv", index=False)
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    a = e7()
    print(a.round(4).to_string(), "\n")
    print(e9().round(4).to_string())
