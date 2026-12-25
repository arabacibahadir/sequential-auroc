import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CN = ROOT.parent / "calendar_null"
OUT = ROOT / "data" / "confirm"


def ausgrid():
    z = zipfile.ZipFile(CN / "aus.zip")
    years = []
    for year, fmt in [("2010-2011", "%d-%b-%y"), ("2011-2012", "%d/%m/%Y"), ("2012-2013", "%d/%m/%Y")]:
        df = pd.read_csv(z.open(f"Solar home {year}.csv"), skiprows=1, encoding="latin1", low_memory=False)
        df = df[df["Consumption Category"] == "GC"].copy()
        df.date = pd.to_datetime(df.date, format=fmt)
        assert not df.duplicated(["Customer", "date"]).any()
        df = df.set_index(["date", "Customer"]).iloc[:, 3:51]
        cust = sorted(df.index.get_level_values("Customer").unique())
        assert cust == list(range(1, 301)), (year, len(cust))
        years.append(df.unstack().to_numpy().reshape(-1, 48, 300))
    au = np.concatenate(years)
    first_two = np.concatenate(years[:2])
    assert len(first_two) == 731
    valid = np.isfinite(first_two).all((0, 1))
    au = au[:, :, valid]
    au = au.reshape(len(au), 24, 2, -1).sum(2)
    old = np.load(CN / "Ausgrid.npy")
    assert old.shape == (731, 24, valid.sum()) and np.allclose(old, au[:731])
    bad = ~np.isfinite(au).all((0, 1))
    return au, dict(days=len(au), customers=int(valid.sum()),
                    nonfinite_customers=np.flatnonzero(bad).tolist())


def london():
    t = pq.read_table(OUT / "london_part2.parquet").to_pandas()
    start = pd.to_datetime(t.start.str[:10])
    n = ((pd.Timestamp("2013-01-01") - start).dt.days * 48).to_numpy()
    rows = []
    for k in range(len(t)):
        a = np.asarray(t.target.iloc[k], dtype=float)
        if n[k] < 0 or len(a) < n[k] + 17520:
            continue
        w = a[n[k]:n[k] + 17520]
        if np.isfinite(w).all():
            rows.append((int(t.item_id.iloc[k][1:]), w))
    rows.sort(key=lambda r: r[0])
    rows = rows[:300]
    assert len(rows) == 300, len(rows)
    uk = np.stack([w for _, w in rows], 1).reshape(365, 24, 2, -1).sum(2)
    return uk, dict(days=365, customers=300, qualifying_ids=[r[0] for r in rows][:5] + ["..."],
                    first_id=rows[0][0], last_id=rows[-1][0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = {}
    for name, f in [("Ausgrid3", ausgrid), ("London2", london)]:
        x, info = f()
        np.save(OUT / f"{name}.npy", x)
        info.update(shape=list(x.shape), zero_share=float(np.mean(x == 0)))
        log[name] = info
        print(name, info, flush=True)
    (OUT / "prepare_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    sys.exit(main())
