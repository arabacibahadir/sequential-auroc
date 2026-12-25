import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sauc import exact as E

OUT = ROOT / "results" / "theory"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for p in [0.01, 0.03, 0.10, 0.30, 0.50]:
    for T in [13, 26, 52, 104]:
        for m in [1, 4, 8, 12, 26, 52]:
            rows.append(dict(scorer="rolling", p=p, T=T, memory=m, burn=max(m, 0),
                             theta_A=E.rolling(m, T, p), rare_limit=E.rolling_rare_limit(m, T)))
        for burn in [0, 12, 60, 260]:
            if T <= 52:
                rows.append(dict(scorer="beta11", p=p, T=T, memory=np.inf, burn=burn,
                                 theta_A=E.beta(burn, T, p)))
        rows.append(dict(scorer="beta_inf_history", p=p, T=T, memory=np.inf, burn=np.inf,
                         theta_A=E.beta_large_history(T, p)))
pd.DataFrame(rows).to_csv(OUT / "closed_form.csv", index=False)

asy = []
for p in [0.03, 0.10]:
    for T in [13, 26, 52, 104, 208, 416, 832]:
        asy.append(dict(p=p, T=T, rolling12=E.rolling(12, T, p),
                        rolling12_bias_times_T=(E.rolling(12, T, p) - 0.5) * T,
                        beta_inf=E.beta_large_history(T, p),
                        beta_inf_bias_times_sqrtT=(E.beta_large_history(T, p) - 0.5) * np.sqrt(T),
                        clt_approx=E.expanding_clt_rate(T, p)))
pd.DataFrame(asy).to_csv(OUT / "asymptotics.csv", index=False)

bv = []
for p in [0.03, 0.10]:
    bv.append(dict(p=p, scorer="rolling12", burn=12, brier=E.brier_rolling(12, p),
                   theta_A=E.rolling(12, 13, p)))
    for burn in [0, 12, 60, 260]:
        bv.append(dict(p=p, scorer="beta11", burn=burn, brier=np.mean([E.brier_beta(burn + i, p) for i in range(13)]),
                       theta_A=E.beta(burn, 13, p)))
pd.DataFrame(bv).to_csv(OUT / "brier_vs_auc.csv", index=False)
print(pd.DataFrame(asy).round(4).to_string())
print(pd.DataFrame(bv).round(5).to_string())
