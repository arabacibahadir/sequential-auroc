import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from analyze_real import draws, gap_index, ratio_draws

OUT = ROOT / "results" / "summary"
REAL = ROOT / "results" / "real"
REACH = 14


def synthetic_labels():
    d = ROOT / "results" / "synthetic_labels_v2"
    files = sorted(d.glob("*.csv"))
    if not files:
        return None
    df = pd.concat(pd.read_csv(f) for f in files)
    df = df[df.estimator != "disjoint"]
    m = df.groupby(["config", "scorer", "estimator"]).value.mean().unstack()
    bias = m.sub(m["truthB"], axis=0)
    tab = bias.abs().groupby(level=0).mean()
    tab.to_csv(OUT / "elr_synthetic_labels.csv")
    rows = []
    for cfg, g in m.groupby(level=0):
        g = g.droplevel(0)
        t = g["truthB"]
        for est in g.columns:
            ok = tot = 0
            for a in g.index:
                for b in g.index:
                    if a < b and abs(t[a] - t[b]) >= 0.02:
                        tot += 1
                        ok += np.sign(g.loc[a, est] - g.loc[b, est]) == np.sign(t[a] - t[b])
            rows.append(dict(config=cfg, estimator=est, pairs=tot, recovered=ok / tot if tot else np.nan))
    rk = pd.DataFrame(rows).pivot(index="config", columns="estimator", values="recovered")
    rk.to_csv(OUT / "elr_synthetic_labels_ranking.csv")
    cov = df[df.ci_lo.notna()].merge(
        df[df.estimator == "truthB"].groupby(["config", "scorer"]).value.mean().rename("tB").reset_index(),
        on=["config", "scorer"])
    cov["hit"] = (cov.ci_lo <= cov.tB) & (cov.tB <= cov.ci_hi)
    cv = cov.groupby(["config", "estimator"]).hit.mean().unstack()
    cv.to_csv(OUT / "elr_synthetic_labels_coverage.csv")
    return tab, rk, cv


def synthetic_loads():
    d = ROOT / "results" / "synthetic_loads_v2"
    files = sorted(d.glob("*/rep*.csv"))
    if not files:
        return None
    df = pd.concat(pd.read_csv(f) for f in files)
    df = df[~df.estimator.str.contains("@") & ~df.estimator.isin(["disjoint", "gap14plus"])]
    m = df.groupby(["config", "rep", "scorer", "estimator"]).value.mean().unstack()
    lvl = m.sub(m["truthB"], axis=0).abs().groupby(level=0).mean()
    lvl.to_csv(OUT / "elr_synthetic_loads.csv")
    ref = m.xs("lr_F2", level="scorer")
    con = m.sub(ref.reindex(m.index.droplevel("scorer")).set_axis(m.index), axis=0)
    cerr = con.sub(con["truthB"], axis=0)
    cerr = cerr[cerr.index.get_level_values("scorer") != "lr_F2"]
    ctab = cerr.groupby(level=["config", "scorer"]).mean().abs().groupby(level=0).mean()
    ctab.to_csv(OUT / "elr_synthetic_contrasts.csv")
    return lvl, ctab


def real_contrasts(rng):
    rows = []
    for tag in ["Ausgrid_A_gt_elr", "ECL_A_gt_elr", "London_A_gt_elr"]:
        d = REAL / tag
        if not (d / "run.json").exists():
            continue
        z = np.load(d / "tensors.npz")
        info = json.loads((d / "run.json").read_text())
        E = info["eval_weeks"][1] - info["eval_weeks"][0]
        C = len(info["customers"])
        ests = sorted({k.split("|")[1] for k in z.files})
        W, V = draws(rng, C, E, False)
        for kind in ("lr", "hgb", "mlp"):
            for fs in ("F3m4", "F3m12", "F4", "F7"):
                for est in ests:
                    ka, kb = f"{kind}_{fs}|{est}", f"{kind}_F2|{est}"
                    if f"{ka}|num" not in z.files:
                        continue
                    ea, da = ratio_draws(z, ka, W, V, 2, REACH)
                    eb, db = ratio_draws(z, kb, W, V, 2, REACH)
                    rows.append(dict(tag=tag.replace("_elr", ""), kind=kind, fs=fs, estimator=est,
                                     value=ea, ref=eb, contrast=ea - eb,
                                     lo=np.nanquantile(da - db, .025), hi=np.nanquantile(da - db, .975)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "elr_real_contrasts.csv", index=False)
    return df


def real_null():
    rows = []
    for p in sorted(REAL.glob("*_null*_elr")):
        if not (p / "run.json").exists():
            continue
        z = np.load(p / "tensors.npz")
        for k in sorted({k.rsplit("|", 1)[0] for k in z.files}):
            s, est = k.split("|")
            num, den = z[f"{k}|num"].astype(float), z[f"{k}|den"].astype(float)
            G = gap_index(num.shape[1])
            msk = (G >= 2) & (G <= REACH)
            rows.append(dict(dataset=p.name.split("_")[0], scorer=s, estimator=est,
                             value=(num * msk).sum() / (den * msk).sum()))
    if not rows:
        return None
    piv = pd.DataFrame(rows).pivot_table(index=["dataset", "scorer"], columns="estimator", values="value")
    piv.to_csv(OUT / "elr_real_null.csv")
    return piv


if __name__ == "__main__":
    rng = np.random.default_rng(77)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for f in (synthetic_labels, synthetic_loads, real_null):
        r = f()
        if r is not None:
            for t in (r if isinstance(r, tuple) else (r,)):
                print(t.round(3), "\n")
    c = real_contrasts(rng)
    if len(c):
        print(c[c.fs == "F3m12"].pivot_table(index=["tag", "kind"], columns="estimator",
                                             values="contrast").round(4))


def band():
    e = pd.read_csv(OUT / "elr_real_contrasts.csv")
    r = pd.read_csv(OUT / "real_rhr_contrasts.csv")
    r = r[(r.interval == "cluster") & (r.kind != "label")]
    keep_e = e.estimator.str.startswith("elr_xf_")
    keep_r = r.estimator.str.match(r"rhr_(pool|shift\d+)$")
    cols = ["tag", "kind", "fs", "estimator", "contrast", "lo", "hi"]
    allc = pd.concat([e[keep_e][cols], r[keep_r][cols]])
    allc = allc[allc.fs == "F3m12"]
    naive = r[(r.estimator == "naive") & (r.fs == "F3m12")].set_index(["tag", "kind"])
    rows = []
    for (tag, kind), g in allc.groupby(["tag", "kind"]):
        n = naive.loc[(tag, kind)]
        rows.append(dict(tag=tag, kind=kind, naive=n.contrast, naive_lo=n.lo, naive_hi=n.hi,
                         band_lo=g.contrast.min(), band_hi=g.contrast.max(),
                         ci_lo=g.lo.min(), ci_hi=g.hi.max(), n_estimators=len(g),
                         naive_outside_ci=bool(n.hi < g.lo.min())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "elr_real_band.csv", index=False)
    return out


if __name__ == "__main__":
    print(band().round(4).to_string())


BAND = ["rhr_pool", "rhr_shift13", "elr_xf_lrF2", "elr_xf_hgbF2", "elr_xf_lrF4", "elr_xf_hgbF4"]


def band_coverage():
    rows = []
    for p in sorted(REAL.glob("*_null*_p*_elr_lite")):
        if not (p / "run.json").exists():
            continue
        z = np.load(p / "tensors.npz")
        ds, seed, rho = p.name.split("_")[0], p.name.split("_")[3], p.name.split("_")[4][1:]

        def val(s, e):
            k = f"{s}|{e}"
            if f"{k}|num" not in z.files:
                return np.nan
            num, den = z[f"{k}|num"].astype(float), z[f"{k}|den"].astype(float)
            G = gap_index(num.shape[1])
            m = (G >= 2) & (G <= REACH)
            return (num * m).sum() / (den * m).sum()

        for kind in ("lr", "hgb", "mlp"):
            c = {e: val(f"{kind}_F3m12", e) - val(f"{kind}_F2", e)
                 for e in BAND + ["naive", "truthB", "elr_pool"]}
            mem = np.array([c[e] for e in BAND])
            rows.append(dict(dataset=ds, seed=seed, rho=float(rho), kind=kind, truth=c["truthB"],
                             naive=c["naive"], band_lo=np.nanmin(mem), band_hi=np.nanmax(mem),
                             covered=bool(np.nanmin(mem) <= c["truthB"] <= np.nanmax(mem)),
                             naive_below_band=bool(c["naive"] < np.nanmin(mem)),
                             **{f"err_{e}": c[e] - c["truthB"] for e in BAND + ["naive", "elr_pool"]}))
    df = pd.DataFrame(rows)
    if len(df):
        df["width"] = df.band_hi - df.band_lo
        df.to_csv(OUT / "elr_band_coverage.csv", index=False)
    return df


if __name__ == "__main__":
    bc = band_coverage()
    if len(bc):
        print(bc.groupby("rho")[["covered", "naive_below_band", "width"]].mean().round(3))
        print(bc.groupby("rho")[[c for c in bc.columns if c.startswith("err_")]].agg(
            lambda v: np.mean(np.abs(v))).round(4).T)
