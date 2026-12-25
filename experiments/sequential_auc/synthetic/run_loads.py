import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sauc import loads as LD
from sauc.bootstrap import intervals

OUT = ROOT / "results" / os.environ.get("SAUC_LOADS_OUT", "synthetic_loads")
CI_EST = ("naive", "rhr_pool", "rhr_shift52", "rhrblock_shift52", "truthB",
          "elr_pool", "elr_lrF2")


def job(args):
    cfg, rep = args
    path = OUT / cfg / f"rep{rep:03d}.csv"
    if path.exists():
        return None
    rng = np.random.default_rng(zlib.crc32(f"{cfg}:{rep}".encode()))
    t0 = time.time()
    out, brier = LD.run_replicate(LD.LOAD_PROCESSES[cfg](), rng)
    rows = []
    for (name, est), acc in out.items():
        row = dict(config=cfg, rep=rep, scorer=name, estimator=est, brier=brier.get(name))
        if isinstance(acc, float):
            row["value"] = acc
            rows.append(row)
            continue
        row.update(value=acc.value(), num=acc.num.sum(), den=acc.den.sum())
        if est in CI_EST:
            _, ci = intervals(acc.num, acc.den, rng, B=400)
            for k, (lo, hi) in ci.items():
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
        if est == "naive":
            for g_lo, tag in [(LD.MEMORY.get(name, 2) + 1, "disjoint"), (14, "gap14plus")]:
                n, d = acc.masked(gap_lo=max(g_lo, LD.K_WEEKS + 2))
                rows.append(dict(config=cfg, rep=rep, scorer=name, estimator=tag,
                                 value=n.sum() / d.sum() if d.sum() else np.nan,
                                 num=n.sum(), den=d.sum()))
        if est in ("naive", "truthB", "rhr_pool"):
            for gap, (n, d) in acc.by_gap().items():
                rows.append(dict(config=cfg, rep=rep, scorer=name, estimator=f"{est}@g{gap}",
                                 num=n, den=d, value=n / d if d else np.nan))
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return dict(config=cfg, rep=rep, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--configs", nargs="*", default=list(LD.LOAD_PROCESSES))
    a = ap.parse_args()
    jobs = [(c, r) for c in a.configs for r in range(a.reps)]
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(job, jobs):
            if row:
                with open(OUT / "runtime.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
