import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from analyze_real import B, draws, gap_ratios, ratio_draws

OUT = ROOT / "results" / "summary"
REAL = ROOT / "results" / "real"
RUNS = {"Ausgrid3": ("Ausgrid3_A_gt_elr", (4, 8, 12, 26)), "London2": ("London2_A_gt_elr", (4, 8, 12))}
KINDS = ("lr", "hgb", "mlp")


def logloss_rows(y, act, s, cluster):
    p = np.clip(s.astype(float), 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)) * act
    C = cluster.max() + 1
    return (np.bincount(cluster, ll.sum(0), minlength=C), np.bincount(cluster, act.sum(0), minlength=C))


def evaluate(ds, tag, ms, rng, k1, k2, k3):
    if True:
        d = REAL / tag
        z = np.load(d / "tensors.npz")
        info = json.loads((d / "run.json").read_text())
        E = info["eval_weeks"][1] - info["eval_weeks"][0]
        C = len(info["customers"])
        W, V = draws(rng, C, E, False)
        arr = np.load(d / "arrays.npz")
        y, act, cl = arr["y"].astype(float), arr["act"].astype(float), arr["cluster"]
        for kind in KINDS:
            base = gap_ratios(z, f"{kind}_F2|naive", W, V, E)
            curves = {m: gap_ratios(z, f"{kind}_F3m{m}|naive", W, V, E) - base for m in ms}
            for m1, m2 in [(4, 8), (8, 12)]:
                dlt = curves[m2] - curves[m1]
                inner = np.nanmean(dlt[:, m1 + 1:m2 + 1], 1)
                outer = np.nanmean(dlt[:, m2 + 1:E], 1)
                q = inner - outer
                k1.append(dict(dataset=ds, kind=kind, m1=m1, m2=m2, Q=q[0],
                               lo=np.nanquantile(q[1:], .025), hi=np.nanquantile(q[1:], .975)))
            ea, da = ratio_draws(z, f"{kind}_F3m12|naive", W, V, 2, 14)
            eb, db = ratio_draws(z, f"{kind}_F2|naive", W, V, 2, 14)
            la, na = logloss_rows(y, act, arr[f"s_{kind}_F3m12"], cl)
            lb, nb = logloss_rows(y, act, arr[f"s_{kind}_F2"], cl)
            ll_diff = la.sum() / na.sum() - lb.sum() / nb.sum()
            ll_bs = (W @ la) / (W @ na) - (W @ lb) / (W @ nb)
            k2.append(dict(dataset=ds, kind=kind, auc_F3m12=ea, auc_F2=eb, auc_diff=ea - eb,
                           auc_lo=np.nanquantile(da - db, .025), auc_hi=np.nanquantile(da - db, .975),
                           logloss_diff=ll_diff, ll_lo=np.quantile(ll_bs, .025), ll_hi=np.quantile(ll_bs, .975)))
            for est in sorted({k.split("|")[1] for k in z.files if k.startswith(f"{kind}_F3m12|elr_xf")}):
                e1, _ = ratio_draws(z, f"{kind}_F3m12|{est}", W[:1], V[:1], 2, 14)
                e2, _ = ratio_draws(z, f"{kind}_F2|{est}", W[:1], V[:1], 2, 14)
                k3.append(dict(dataset=ds, kind=kind, estimator=est, diff=e1 - e2))


def extras():
    rng = np.random.default_rng(20261223)
    prof, tw = [], []
    for ds, (tag, ms) in RUNS.items():
        z = np.load(REAL / tag / "tensors.npz")
        info = json.loads((REAL / tag / "run.json").read_text())
        E = info["eval_weeks"][1] - info["eval_weeks"][0]
        C = len(info["customers"])
        for twoway in (False, True):
            W, V = draws(rng, C, E, twoway)
            for kind in KINDS:
                base = gap_ratios(z, f"{kind}_F2|naive", W, V, E)
                curves = {m: gap_ratios(z, f"{kind}_F3m{m}|naive", W, V, E) - base for m in ms}
                if not twoway:
                    for m, c in curves.items():
                        for g in range(2, E):
                            prof.append(dict(dataset=ds, kind=kind, memory=m, gap=g, diff=c[0, g],
                                             lo=np.nanquantile(c[1:, g], .025), hi=np.nanquantile(c[1:, g], .975)))
                    continue
                for m1, m2 in [(4, 8), (8, 12)]:
                    dlt = curves[m2] - curves[m1]
                    q = np.nanmean(dlt[:, m1 + 1:m2 + 1], 1) - np.nanmean(dlt[:, m2 + 1:E], 1)
                    tw.append(dict(dataset=ds, kind=kind, m1=m1, m2=m2, Q=q[0],
                                   lo=np.nanquantile(q[1:], .025), hi=np.nanquantile(q[1:], .975)))
    pd.DataFrame(prof).to_csv(OUT / "confirm_profiles.csv", index=False)
    t = pd.DataFrame(tw)
    t.to_csv(OUT / "confirm_K1_twoway.csv", index=False)
    print(t.round(4).to_string())


def main():
    rng = np.random.default_rng(20261221)
    k1, k2, k3 = [], [], []
    for ds, (tag, ms) in RUNS.items():
        evaluate(ds, tag, ms, rng, k1, k2, k3)
    K1, K2, K3 = pd.DataFrame(k1), pd.DataFrame(k2), pd.DataFrame(k3)
    for n, df in [("K1", K1), ("K2", K2), ("K3", K3)]:
        df.to_csv(OUT / f"confirm_{n}.csv", index=False)
    pd.set_option("display.width", 220)
    print(K1.round(4).to_string(), "\n")
    print(K2.round(4).to_string(), "\n")
    print(K3.pivot_table(index=["dataset", "kind"], columns="estimator", values="diff").round(4), "\n")
    for ds in RUNS:
        a = K1[K1.dataset == ds]
        fam_ok = a.groupby("kind").apply(lambda g: bool(((g.Q < 0) & (g.hi < 0)).all()), include_groups=False)
        b = K2[K2.dataset == ds]
        k2_ok = (b.auc_hi < 0) & (b.logloss_diff < 0)
        print(f"{ds}: K1 families passing {int(fam_ok.sum())}/3 -> {'SUPPORTED' if fam_ok.sum() >= 2 else 'NOT SUPPORTED'}; "
              f"K2 families passing {int(k2_ok.sum())}/3 -> {'SUPPORTED' if k2_ok.sum() >= 2 else 'NOT SUPPORTED'}")
    _ = B


if __name__ == "__main__":
    if sys.argv[1:] == ["--extras"]:
        extras()
    else:
        main()
