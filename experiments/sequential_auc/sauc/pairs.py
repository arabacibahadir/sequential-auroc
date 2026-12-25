import numpy as np


def h(x):
    return (x > 0) + 0.5 * (x == 0)


class PairAccumulator:
    def __init__(self, n_time, cluster, min_gap=2, max_gap=None):
        self.T = n_time
        self.cluster = np.asarray(cluster)
        self.C = int(self.cluster.max()) + 1
        self.min_gap = min_gap
        self.max_gap = max_gap if max_gap is not None else n_time
        self.num = np.zeros((self.C, n_time, n_time))
        self.den = np.zeros((self.C, n_time, n_time))

    def add(self, i, y_i, s_i, y_late, s_late, j_index, a_i=None, a_late=None):
        j_index = np.asarray(j_index)
        keep = (j_index - i >= self.min_gap) & (j_index - i <= self.max_gap)
        j_index = j_index[keep]
        if j_index.size == 0:
            return
        yl = y_late[keep]
        sl = s_late[keep]
        act = np.ones(yl.shape, dtype=bool)
        if a_late is not None:
            act &= np.asarray(a_late)[keep].astype(bool)
        if a_i is not None:
            act &= np.asarray(a_i)[None, :].astype(bool)
        yi = y_i[None, :].astype(bool)
        yl = yl.astype(bool)
        early_pos = yi & ~yl & act
        late_pos = ~yi & yl & act
        d = s_i[None, :] - sl
        k = early_pos * h(d) + late_pos * h(-d)
        dd = (early_pos | late_pos).astype(float)
        for row, j in enumerate(j_index):
            self.num[:, i, j] += np.bincount(self.cluster, weights=k[row], minlength=self.C)
            self.den[:, i, j] += np.bincount(self.cluster, weights=dd[row], minlength=self.C)

    def add_soft(self, i, q_i, s_i, y_late, s_late, j_index, a_i=None, a_late=None):
        j_index = np.asarray(j_index)
        keep = (j_index - i >= self.min_gap) & (j_index - i <= self.max_gap)
        j_index = j_index[keep]
        if j_index.size == 0:
            return
        yl = y_late[keep].astype(bool)
        sl = s_late[keep]
        act = np.ones(yl.shape)
        if a_late is not None:
            act *= np.asarray(a_late)[keep].astype(float)
        if a_i is not None:
            act *= np.asarray(a_i)[None, :].astype(float)
        q = np.asarray(q_i, dtype=float)[None, :]
        w_early = q * (~yl) * act
        w_late = (1 - q) * yl * act
        d = s_i[None, :] - sl
        k = w_early * h(d) + w_late * h(-d)
        dd = w_early + w_late
        for row, j in enumerate(j_index):
            self.num[:, i, j] += np.bincount(self.cluster, weights=k[row], minlength=self.C)
            self.den[:, i, j] += np.bincount(self.cluster, weights=dd[row], minlength=self.C)

    def add_naive(self, y, s, active=None):
        for i in range(self.T):
            j = np.arange(i + 1, self.T)
            if active is None:
                self.add(i, y[i], s[i], y[j], s[j], j)
            else:
                self.add(i, y[i], s[i], y[j], s[j], j, active[i], active[j])

    def value(self, gap_lo=None, gap_hi=None):
        num, den = self.masked(gap_lo, gap_hi)
        d = den.sum()
        return num.sum() / d if d > 0 else np.nan

    def masked(self, gap_lo=None, gap_hi=None):
        i, j = np.meshgrid(np.arange(self.T), np.arange(self.T), indexing="ij")
        g = j - i
        m = np.ones_like(g, dtype=bool)
        if gap_lo is not None:
            m &= g >= gap_lo
        if gap_hi is not None:
            m &= g <= gap_hi
        return self.num * m, self.den * m

    def by_gap(self):
        i, j = np.meshgrid(np.arange(self.T), np.arange(self.T), indexing="ij")
        g = (j - i).ravel()
        n = self.num.sum(0).ravel()
        d = self.den.sum(0).ravel()
        out = {}
        for gap in range(self.min_gap, self.T):
            sel = g == gap
            out[gap] = (n[sel].sum(), d[sel].sum())
        return out


def replay(q, s, cluster, min_gap=2):
    T = q.shape[0]
    num = 0.0
    den = 0.0
    for i in range(T):
        for j in range(i + min_gap, T):
            a = q[i] * (1 - q[j])
            b = q[j] * (1 - q[i])
            c = h(s[i] - s[j])
            num += np.sum(a * c + b * (1 - c))
            den += np.sum(a + b)
    return num / den
