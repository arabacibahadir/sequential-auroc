import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary"
OUT.mkdir(parents=True, exist_ok=True)


def load(kind):
    d = ROOT / "results" / f"synthetic_{kind}"
    files = [f for f in d.rglob("*.csv")]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def truth_table(df):
    t = df[df.estimator.isin(["truthB", "naive"])].groupby(["config", "scorer", "estimator"])[["num", "den"]].sum()
    t = (t.num / t.den).unstack("estimator").rename(columns={"truthB": "theta_B", "naive": "theta_A"})
    return t


def estimator_table(df, truth, estimators):
    d = df[df.estimator.isin(estimators)].merge(truth.reset_index(), on=["config", "scorer"])
    d["err"] = d.value - d.theta_B
    g = d.groupby(["config", "scorer", "estimator"])
    res = g.agg(mean=("value", "mean"), theta_B=("theta_B", "first"), theta_A=("theta_A", "first"),
                bias=("err", "mean"), sd=("value", "std"), n=("value", "size"))
    res["abs_bias"] = res.bias.abs()
    res["rmse"] = np.sqrt(res.bias ** 2 + res.sd ** 2)
    res["mc_se"] = res.sd / np.sqrt(res.n)
    return res.reset_index()


def coverage(df, truth, methods):
    rows = []
    d = df.merge(truth.reset_index(), on=["config", "scorer"])
    for m in methods:
        lo, hi = f"{m}_lo", f"{m}_hi"
        if lo not in d:
            continue
        e = d.dropna(subset=[lo])
        for (cfg, est), grp in e.groupby(["config", "estimator"]):
            tgt = grp.theta_A if est == "naive" else grp.theta_B
            covB = ((grp[lo] <= grp.theta_B) & (grp.theta_B <= grp[hi])).mean()
            covT = ((grp[lo] <= tgt) & (tgt <= grp[hi])).mean()
            rows.append(dict(config=cfg, estimator=est, method=m, coverage_own_target=covT,
                             coverage_theta_B=covB, n=len(grp), width=(grp[hi] - grp[lo]).mean()))
    return pd.DataFrame(rows)


def ranking(df, truth, estimators, min_diff=0.02):
    rows = []
    for cfg, tcfg in truth.reset_index().groupby("config"):
        tb = tcfg.set_index("scorer").theta_B
        for a, b in combinations(tb.index, 2):
            diff = tb[a] - tb[b]
            if abs(diff) < min_diff or np.isnan(diff):
                continue
            for est in estimators:
                va = df[(df.config == cfg) & (df.scorer == a) & (df.estimator == est)].set_index("rep").value
                vb = df[(df.config == cfg) & (df.scorer == b) & (df.estimator == est)].set_index("rep").value
                dd = (va - vb).dropna()
                if dd.empty:
                    continue
                rows.append(dict(config=cfg, a=a, b=b, true_diff=diff, estimator=est,
                                 correct=(np.sign(dd) == np.sign(diff)).mean(),
                                 reversed=(np.sign(dd) == -np.sign(diff)).mean()))
    r = pd.DataFrame(rows)
    s = r.groupby(["config", "estimator"]).agg(pairs=("a", "size"), recovery=("correct", "mean"),
                                               false_reversal=("reversed", "mean")).reset_index()
    return r, s


def main():
    for kind, ests, cis in [
        ("labels", ["naive", "disjoint", "rhr_oracle", "rhr_pool", "rhr_shift26", "rhrblock_shift26",
                    "replay_oracle"], ["ci"]),
        ("loads", ["naive", "disjoint", "gap14plus", "rhr_oracle", "rhr_pool", "rhr_shift52",
                   "rhrblock_shift52", "replay_oracle"], ["cluster", "twoway", "owen"]),
    ]:
        df = load(kind)
        if kind == "labels":
            df = df.rename(columns={"ci_lo": "cluster_lo", "ci_hi": "cluster_hi"})
            cis = ["cluster"]
        truth = truth_table(df)
        truth.to_csv(OUT / f"synthetic_{kind}_truth.csv")
        est = estimator_table(df, truth, ests)
        est.to_csv(OUT / f"synthetic_{kind}_estimators.csv", index=False)
        cov = coverage(df, truth, cis)
        cov.to_csv(OUT / f"synthetic_{kind}_coverage.csv", index=False)
        rk, rks = ranking(df, truth, [e for e in ests if e != "gap14plus"])
        rk.to_csv(OUT / f"synthetic_{kind}_ranking_pairs.csv", index=False)
        rks.to_csv(OUT / f"synthetic_{kind}_ranking.csv", index=False)
        piv = est.pivot_table(index="estimator", columns="config", values="abs_bias", aggfunc="mean")
        print(f"== {kind}: mean |bias| vs theta_B over scorers")
        print(piv.round(4).to_string())
        print(rks.pivot(index="estimator", columns="config", values="false_reversal").round(3).to_string())
        if not cov.empty:
            print(cov.round(3).to_string())
        if "brier" in df:
            b = df[df.estimator == "naive"].groupby(["config", "scorer"]).brier.mean().unstack(0)
            b.to_csv(OUT / f"synthetic_{kind}_brier.csv")


if __name__ == "__main__" and len(sys.argv) == 1:
    sys.exit(main())


def contrasts():
    rows = []
    for kind, ref, ests in [("labels", "last", ["naive", "rhr_pool", "rhr_shift26", "rhrblock_shift26"]),
                            ("loads", "lr_F2", ["naive", "rhr_pool", "rhr_shift52", "rhrblock_shift52"])]:
        df = load(kind)
        truth = truth_table(df).reset_index()
        tb = truth.set_index(["config", "scorer"]).theta_B
        for est in ests:
            d = df[df.estimator == est].pivot_table(index=["config", "rep"], columns="scorer", values="value")
            for cfg in d.index.get_level_values(0).unique():
                dc = d.loc[cfg]
                for s in dc.columns:
                    if s == ref:
                        continue
                    est_c = dc[s] - dc[ref]
                    true_c = tb[(cfg, s)] - tb[(cfg, ref)]
                    rows.append(dict(kind=kind, config=cfg, scorer=s, estimator=est, true_contrast=true_c,
                                     mean_est=est_c.mean(), bias=est_c.mean() - true_c,
                                     sign_ok=(np.sign(est_c) == np.sign(true_c)).mean()))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "synthetic_contrasts.csv", index=False)
    s = r.assign(abs_bias=r.bias.abs()).pivot_table(index=["kind", "estimator"], columns="config",
                                                    values="abs_bias", aggfunc="mean")
    s.to_csv(OUT / "synthetic_contrasts_summary.csv")
    print(s.round(4).to_string())


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "contrasts":
    contrasts()
