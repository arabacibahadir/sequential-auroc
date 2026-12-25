import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sauc.exact import beta, beta_pair

rows = []
for p in (0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
    for g in (2, 3, 4, 6, 8, 12, 26, 52):
        c = np.array([beta_pair(n, g, p) for n in range(0, 301)])
        inc = np.flatnonzero(np.diff(c) > 1e-12)
        rows.append(dict(p=p, g=g, c0=c[0], c300=c[-1], n_increases=len(inc),
                         first_increase=int(inc[0]) if len(inc) else -1,
                         max_increase=float(np.diff(c).max())))
df = pd.DataFrame(rows)
out = ROOT / "results" / "theory" / "e8_scan.csv"
df.to_csv(out, index=False)
print(df[df.n_increases > 0].head(30).to_string())
print("cells with any increase:", (df.n_increases > 0).sum(), "of", len(df))
for p in (0.03, 0.1, 0.3):
    v = [beta(n, 13, p) for n in range(0, 121, 4)]
    print(p, "theta_A monotone decreasing:", bool(np.all(np.diff(v) <= 1e-12)), np.round(v[:6], 4))

rows = []
for p in (0.03, 0.1, 0.3):
    v = np.array([beta(n, 13, p) for n in range(0, 201)])
    d = np.diff(v)
    up = np.flatnonzero(d > 1e-12)
    rows.append(dict(p=p, increases=len(up), first=int(up[0]) if len(up) else -1,
                     largest_increase=float(d.max()), at=int(d.argmax()),
                     theta_0=v[0], theta_60=v[60], theta_200=v[200],
                     max_over_n_ge_60=float(v[60:].max()), min_over_n_le_12=float(v[:13].min())))
fine = pd.DataFrame(rows)
fine.to_csv(ROOT / "results" / "theory" / "e8_aggregate.csv", index=False)
print(fine.round(5).to_string())
