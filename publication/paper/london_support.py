from pathlib import Path
import sys
import warnings
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "experiments/sequential_auc"
sys.path.insert(0, str(ROOT))
from sauc.bootstrap import week_multiplicity


def main():
    path = ROOT / "results/real/London2_A_gt_elr/tensors.npz"
    with np.load(path) as z:
        arrays = {m: [z[f"hgb_F3m{m}|naive|{key}"].astype(float)
                      for key in ("num", "den")] for m in (4, 8, 12)}
    customers = arrays[8][0].shape[0]
    seed = 20261223
    size = 2000

    def draw(rng, weeks, two_way=True):
        w = rng.multinomial(customers, np.ones(customers)/customers, size)
        v = week_multiplicity(rng, weeks, size, 4) if two_way else None
        return w, v

    def contrasts(w, v, m1, m2):
        def curve(m):
            n, d = [np.array([((w @ x.diagonal(g, 1, 2))*v[:,g:]*v[:,:-g]).sum(1)
                              for g in range(m1+1, 16)]) for x in arrays[m]]
            with np.errstate(invalid="ignore"):
                return n/d
        delta = curve(m2)-curve(m1)
        split = m2-m1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice")
            return np.nanmean(delta[:split],0)-np.nanmean(delta[split:],0)

    def report(label, q):
        print(label, np.isfinite(q).sum(), "of", len(q), np.nanquantile(q,[.025,.975]))

    rng = np.random.default_rng(seed)
    for weeks in (40,16):
        draw(rng,weeks,False)
        w,v = draw(rng,weeks)
    for m in (4,8):
        report(f"Q({m},{m+4})",contrasts(w,v,m,m+4))
    rng = np.random.default_rng(seed)
    report("Q(8,12) post hoc",np.concatenate([contrasts(*draw(rng,16),8,12) for _ in range(50)]))


if __name__ == "__main__":
    main()
