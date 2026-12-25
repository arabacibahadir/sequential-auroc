import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sauc.bootstrap import week_multiplicity

REAL = ROOT / "results" / "real"
OUT = ROOT / "results" / "summary"
OUT.mkdir(parents=True, exist_ok=True)
B = 2000
REACH = 14


def load_run(tag):
    d = REAL / tag
    if not (d / "run.json").exists():
        return None
    z = np.load(d / "tensors.npz")
    info = json.loads((d / "run.json").read_text())
    return z, info


def gap_index(E):
    i, j = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    return j - i


def draws(rng, C, E, twoway):
    W = rng.multinomial(C, np.full(C, 1 / C), size=B).astype(float)
    V = week_multiplicity(rng, E, B, 4) if twoway else np.ones((B, E))
    return W, V


def gap_ratios(z, key, W, V, E):
    num, den = z[f"{key}|num"].astype(float), z[f"{key}|den"].astype(float)
    G = gap_index(E)
    out = np.full((B + 1, E), np.nan)
    for b in range(B + 1):
        if b == 0:
            Mn, Md = num.sum(0), den.sum(0)
        else:
            Mn = np.tensordot(W[b - 1], num, 1) * np.outer(V[b - 1], V[b - 1])
            Md = np.tensordot(W[b - 1], den, 1) * np.outer(V[b - 1], V[b - 1])
        sn = np.bincount(G[G > 0], Mn[G > 0], minlength=E)
        sd = np.bincount(G[G > 0], Md[G > 0], minlength=E)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[b] = sn / sd
    return out


def ratio_draws(z, key, W, V, gap_lo=2, gap_hi=None):
    num, den = z[f"{key}|num"].astype(float), z[f"{key}|den"].astype(float)
    E = num.shape[1]
    G = gap_index(E)
    m = (G >= gap_lo) & (G <= (gap_hi or E))
    num, den = num * m, den * m
    est = num.sum() / den.sum()
    n = np.einsum("bc,bi,cij,bj->b", W, V, num, V, optimize=True)
    d = np.einsum("bc,bi,cij,bj->b", W, V, den, V, optimize=True)
    return est, n / d


def memory_test(rng):
    rows, prof = [], []
    for ds, ms in [("Ausgrid", (4, 8, 12, 26)), ("ECL", (4, 8, 12, 26)), ("London", (4, 8, 12))]:
        for tag in [f"{ds}_A_gt", f"{ds}_B_gt", f"{ds}_A_ge"]:
            r = load_run(tag)
            if r is None:
                continue
            z, info = r
            E = info["eval_weeks"][1] - info["eval_weeks"][0]
            C = len(info["customers"])
            for twoway in (False, True):
                W, V = draws(rng, C, E, twoway)
                for kind in ("lr", "hgb", "mlp"):
                    base = gap_ratios(z, f"{kind}_F2|naive", W, V, E)
                    curves = {m: gap_ratios(z, f"{kind}_F3m{m}|naive", W, V, E) - base for m in ms}
                    if not twoway:
                        for m, c in curves.items():
                            for g in range(2, E):
                                prof.append(dict(tag=tag, kind=kind, memory=m, gap=g, diff=c[0, g],
                                                 lo=np.nanquantile(c[1:, g], .025), hi=np.nanquantile(c[1:, g], .975)))
                    for k1, m1 in enumerate(ms):
                        for m2 in ms[k1 + 1:]:
                            if m2 >= E - 1:
                                continue
                            dlt = curves[m2] - curves[m1]
                            inner = np.nanmean(dlt[:, m1 + 1:m2 + 1], 1)
                            outer = np.nanmean(dlt[:, m2 + 1:E], 1)
                            q = inner - outer
                            rows.append(dict(tag=tag, kind=kind, m1=m1, m2=m2,
                                             interval="twoway" if twoway else "cluster",
                                             Q=q[0], lo=np.nanquantile(q[1:], .025), hi=np.nanquantile(q[1:], .975),
                                             inner=inner[0], outer=outer[0]))
    pd.DataFrame(rows).to_csv(OUT / "real_memory_Q.csv", index=False)
    pd.DataFrame(prof).to_csv(OUT / "real_memory_profiles.csv", index=False)
    return pd.DataFrame(rows)


def rhr_table(rng):
    rows = []
    for tag in ["Ausgrid_A_gt", "ECL_A_gt", "London_A_gt"]:
        r = load_run(tag)
        if r is None:
            continue
        z, info = r
        E = info["eval_weeks"][1] - info["eval_weeks"][0]
        C = len(info["customers"])
        ests = sorted({k.split("|")[1] for k in z.files})
        for twoway in (False, True):
            W, V = draws(rng, C, E, twoway)
            for kind in ("lr", "hgb", "mlp"):
                for fs in ("F3m4", "F3m12", "F4", "F7"):
                    for est in ests:
                        ka, kb = f"{kind}_{fs}|{est}", f"{kind}_F2|{est}"
                        if f"{ka}|num" not in z.files or f"{kb}|num" not in z.files:
                            continue
                        ea, da = ratio_draws(z, ka, W, V, 2, REACH)
                        eb, db = ratio_draws(z, kb, W, V, 2, REACH)
                        diff = da - db
                        rows.append(dict(tag=tag, kind=kind, fs=fs, estimator=est,
                                         interval="twoway" if twoway else "cluster",
                                         value=ea, ref=eb, contrast=ea - eb,
                                         lo=np.nanquantile(diff, .025), hi=np.nanquantile(diff, .975)))
            if twoway:
                continue
            for s in ("lab_freq12", "lab_beta", "lab_ewma"):
                for est in ests:
                    k = f"{s}|{est}"
                    if f"{k}|num" in z.files:
                        e, d = ratio_draws(z, k, W, V, 2, REACH)
                        rows.append(dict(tag=tag, kind="label", fs=s, estimator=est, interval="cluster",
                                         value=e, lo=np.nanquantile(d, .025), hi=np.nanquantile(d, .975)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "real_rhr_contrasts.csv", index=False)
    return df


def null_table():
    rows = []
    for tag in sorted(p.name for p in REAL.iterdir() if "null" in p.name and not p.name.endswith("_elr")):
        r = load_run(tag)
        if r is None:
            continue
        z, info = r
        keys = sorted({k.rsplit("|", 1)[0] for k in z.files})
        for k in keys:
            s, est = k.split("|")
            num, den = z[f"{k}|num"].astype(float), z[f"{k}|den"].astype(float)
            E = num.shape[1]
            G = gap_index(E)
            m = (G >= 2) & (G <= REACH)
            rows.append(dict(tag=tag, scorer=s, estimator=est, num=(num * m).sum(), den=(den * m).sum()))
    df = pd.DataFrame(rows)
    df["dataset"] = df.tag.str.split("_").str[0]
    agg = df.groupby(["dataset", "scorer", "estimator"])[["num", "den"]].sum()
    agg["value"] = agg.num / agg.den
    piv = agg.value.unstack("estimator")
    piv.to_csv(OUT / "real_null_validation.csv")
    return piv


def brier_table():
    rows = []
    for p in REAL.iterdir():
        f = p / "brier.csv"
        if f.exists():
            b = pd.read_csv(f)
            b["tag"] = p.name
            rows.append(b)
    df = pd.concat(rows)
    df.to_csv(OUT / "real_brier.csv", index=False)
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    pd.set_option("display.width", 250)
    q = memory_test(rng)
    print(q.round(4).to_string())
    print(rhr_table(rng).round(4).to_string())
    print(null_table().round(4).to_string())
    brier_table()
