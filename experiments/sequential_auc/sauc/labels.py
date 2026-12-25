import copy

import numpy as np

from .pairs import PairAccumulator, h, replay


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


class Process:
    name = "base"

    def recompute(self, Y, P):
        return P

    def init(self, rng, G):
        raise NotImplementedError

    def step(self, rng, state, t):
        raise NotImplementedError


class IID(Process):

    def __init__(self, p=None, levels=None, beta=None, name="S1"):
        self.p, self.levels, self.beta, self.name = p, levels, beta, name

    def init(self, rng, G):
        if self.levels is not None:
            pg = rng.choice(self.levels, size=G)
        elif self.beta is not None:
            pg = rng.beta(*self.beta, size=G)
        else:
            pg = np.full(G, self.p)
        return {"p": pg}

    def step(self, rng, state, t):
        p = state["p"]
        return p, rng.random(p.shape) < p, state


class Markov(Process):

    def __init__(self, a, b, name="S4"):
        self.a, self.b, self.name = a, b, name

    def init(self, rng, G):
        pi = self.a / (1 - self.b + self.a)
        return {"prev": rng.random(G) < pi}

    def step(self, rng, state, t):
        p = np.where(state["prev"], self.b, self.a)
        y = rng.random(p.shape) < p
        return p, y, {"prev": y}

    def recompute(self, Y, P):
        P2 = P.copy()
        P2[1:] = np.where(Y[:-1], self.b, self.a)
        return P2


class LogisticAR(Process):

    def __init__(self, mu=-3.4, b1=1.0, b4=2.0, name="S5"):
        self.mu, self.b1, self.b4, self.name = mu, b1, b4, name

    def init(self, rng, G):
        return {"hist": np.zeros((4, G), dtype=bool)}

    def step(self, rng, state, t):
        hist = state["hist"]
        p = expit(self.mu + self.b1 * hist[-1] + self.b4 * hist.mean(0))
        y = rng.random(p.shape) < p
        return p, y, {"hist": np.vstack([hist[1:], y[None]])}

    def recompute(self, Y, P):
        Z = np.vstack([np.zeros((4, Y.shape[1]), dtype=bool), Y])
        last = Z[3:-1]
        mean4 = np.stack([Z[k:k + len(Y)] for k in range(4)]).mean(0)
        return expit(self.mu + self.b1 * last + self.b4 * mean4)


class Seasonal(Process):

    def __init__(self, mu=-3.2, amp=1.2, period=52, name="S6"):
        self.mu, self.amp, self.period, self.name = mu, amp, period, name

    def init(self, rng, G):
        return {"phase": rng.uniform(0, 2 * np.pi, G)}

    def step(self, rng, state, t):
        p = expit(self.mu + self.amp * np.sin(2 * np.pi * t / self.period + state["phase"]))
        return p, rng.random(p.shape) < p, state


class Regime(Process):

    def __init__(self, lo=0.02, hi=0.15, stay=0.95, name="S7"):
        self.lo, self.hi, self.stay, self.name = lo, hi, stay, name

    def init(self, rng, G):
        return {"z": rng.random(G) < 0.5, "belief": np.full(G, 0.5)}

    def step(self, rng, state, t):
        z = state["z"]
        switch = rng.random(z.shape) > self.stay
        z = np.where(switch, ~z, z)
        b = state["belief"]
        prior = self.stay * b + (1 - self.stay) * (1 - b)
        p = prior * self.hi + (1 - prior) * self.lo
        y = rng.random(z.shape) < np.where(z, self.hi, self.lo)
        like_hi = np.where(y, self.hi, 1 - self.hi)
        like_lo = np.where(y, self.lo, 1 - self.lo)
        post = prior * like_hi / (prior * like_hi + (1 - prior) * like_lo)
        return p, y, {"z": z, "belief": post}

    def recompute(self, Y, P):
        b = np.full(Y.shape[1], 0.5)
        out = np.empty(Y.shape)
        for k in range(len(Y)):
            prior = self.stay * b + (1 - self.stay) * (1 - b)
            out[k] = prior * self.hi + (1 - prior) * self.lo
            lh = np.where(Y[k], self.hi, 1 - self.hi)
            ll = np.where(Y[k], self.lo, 1 - self.lo)
            b = prior * lh / (prior * lh + (1 - prior) * ll)
        return out


PROCESSES = {
    "S1_p03": lambda: IID(p=0.03, name="S1_p03"),
    "S1_p10": lambda: IID(p=0.10, name="S1_p10"),
    "S1_p30": lambda: IID(p=0.30, name="S1_p30"),
    "S2_hetero": lambda: IID(levels=[0.01, 0.03, 0.10, 0.30], name="S2_hetero"),
    "S3_beta": lambda: IID(beta=(0.6, 12.0), name="S3_beta"),
    "S4_pos": lambda: Markov(0.03, 0.30, name="S4_pos"),
    "S4_neg": lambda: Markov(0.06, 0.005, name="S4_neg"),
    "S5_logar": lambda: LogisticAR(name="S5_logar"),
    "S6_season": lambda: Seasonal(name="S6_season"),
    "S7_regime": lambda: Regime(name="S7_regime"),
}


def simulate(proc, rng, G, L, state=None, t0=0):
    if state is None:
        state = proc.init(rng, G)
    P = np.empty((L, G))
    Y = np.empty((L, G), dtype=bool)
    states = []
    for k in range(L):
        states.append(copy.deepcopy(state))
        P[k], Y[k], state = proc.step(rng, state, t0 + k)
    return P, Y, states


def _rolling(Y, times, m):
    c = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, 0)])
    t = np.asarray(times)
    return (c[t] - c[np.maximum(t - m, 0)]) / m


def _beta(Y, times, a=1.0, b=1.0):
    c = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, 0)])
    t = np.asarray(times)
    return (c[t] + a) / (t[:, None] + a + b)


def _ewma(Y, times, lam, init=0.05):
    out = np.empty((Y.shape[0] + 1, Y.shape[1]))
    out[0] = init
    for k in range(Y.shape[0]):
        out[k + 1] = lam * out[k] + (1 - lam) * Y[k]
    return out[np.asarray(times)]


SCORERS = {
    "roll4": lambda Y, P, t: _rolling(Y, t, 4),
    "roll12": lambda Y, P, t: _rolling(Y, t, 12),
    "roll26": lambda Y, P, t: _rolling(Y, t, 26),
    "beta": lambda Y, P, t: _beta(Y, t),
    "ewma90": lambda Y, P, t: _ewma(Y, t, 0.9),
    "multi": lambda Y, P, t: _rolling(Y, t, 4) + 0.5 * _rolling(Y, t, 26),
    "last": lambda Y, P, t: Y[np.asarray(t) - 1].astype(float),
    "anti12": lambda Y, P, t: -_rolling(Y, t, 12),
    "oracle": lambda Y, P, t: P[np.asarray(t)],
}


def scores(Y, P, times, names):
    return {n: SCORERS[n](Y, P, times) for n in names}


def run_replicate(proc, rng, G, burn, T, names, min_gap=2, truth=True,
                  surrogates=("oracle", "pool", "shift26"), block_lags=(26,),
                  elr=("oracle", "pool", "markov", "lrq")):
    L = burn + T
    P, Y, states = simulate(proc, rng, G, L)
    ev = np.arange(burn, L)
    cluster = np.arange(G)
    S = scores(Y, P, ev, names)
    out = {}
    for n in names:
        acc = PairAccumulator(T, cluster, min_gap)
        acc.add_naive(Y[ev], S[n])
        out[(n, "naive")] = acc
    tr = np.arange(26, burn)
    q_nu = {}
    for nu in elr:
        if nu == "oracle":
            q_nu[nu] = P[ev]
        elif nu == "pool":
            q_nu[nu] = np.broadcast_to(Y[tr].mean(0), (T, G))
        elif nu == "markov":
            prev, cur = Y[tr - 1].ravel(), Y[tr].ravel()
            a_hat = (cur[~prev].sum() + 0.5) / ((~prev).sum() + 1.0)
            b_hat = (cur[prev].sum() + 0.5) / (prev.sum() + 1.0)
            q_nu[nu] = np.where(Y[ev - 1], b_hat, a_hat)
        elif nu == "lrq" and "lrq" in SCORERS:
            q_nu[nu] = SCORERS["lrq"](Y, P, ev)
    cross = {(nu, n): PairAccumulator(T, cluster, min_gap) for nu in q_nu for n in names}
    for sur in surrogates:
        accs = {n: PairAccumulator(T, cluster, min_gap) for n in names}
        for i in range(T):
            ti = burn + i
            Y2 = Y.copy()
            if sur == "oracle":
                Y2[ti] = rng.random(G) < P[ti]
            elif sur == "pool":
                k = rng.integers(26, burn, size=G)
                Y2[ti] = Y[k, np.arange(G)]
            elif sur.startswith("shift"):
                lag = int(sur[5:])
                Y2[ti] = Y[ti - lag]
            late_t = np.arange(ti + min_gap, L)
            if late_t.size == 0:
                continue
            S2 = scores(Y2, proc.recompute(Y2, P), late_t, names)
            for n in names:
                accs[n].add(i, Y[ti], S[n][i], Y[late_t], S2[n], late_t - burn)
                if sur == "pool":
                    for nu in q_nu:
                        cross[(nu, n)].add_soft(i, q_nu[nu][i], S[n][i], Y[late_t], S2[n],
                                                late_t - burn)
        for n in names:
            out[(n, "rhr_" + sur)] = accs[n]
    for lag in block_lags:
        accs = {n: PairAccumulator(T, cluster, min_gap) for n in names}
        for i in range(T):
            ti = burn + i
            for tj in range(ti + min_gap, L):
                Y2 = Y.copy()
                Y2[ti:tj - 1] = Y[ti - lag:tj - 1 - lag]
                S2 = scores(Y2, proc.recompute(Y2, P), np.array([tj]), names)
                for n in names:
                    accs[n].add(i, Y[ti], S[n][i], Y[[tj]], S2[n], np.array([tj - burn]))
        for n in names:
            out[(n, f"rhrblock_shift{lag}")] = accs[n]
    for n in names:
        out[(n, "replay_oracle")] = replay(P[ev], S[n], cluster, min_gap)
    if truth:
        accs = {n: PairAccumulator(T, cluster, min_gap) for n in names}
        for i in range(T):
            ti = burn + i
            if ti + min_gap >= L:
                continue
            Pc, Yc, _ = simulate(proc, rng, G, L - ti, state=copy.deepcopy(states[ti]), t0=ti)
            Yw = np.vstack([Y[:ti], Yc])
            Pw = np.vstack([P[:ti], Pc])
            late_t = np.arange(ti + min_gap, L)
            S2 = scores(Yw, Pw, late_t, names)
            for n in names:
                accs[n].add(i, Y[ti], S[n][i], Yw[late_t], S2[n], late_t - burn)
        for n in names:
            out[(n, "truthB")] = accs[n]
    for nu, q in q_nu.items():
        for n in names:
            acc = PairAccumulator(T, cluster, min_gap)
            for i in range(T):
                j = np.arange(i + min_gap, T)
                acc.add_soft(i, q[i], S[n][i], Y[ev][j], S[n][j], j)
            out[(n, "elr_" + nu)] = acc
            if (n, "rhr_pool") in out:
                dr = PairAccumulator(T, cluster, min_gap)
                r, c = out[(n, "rhr_pool")], cross[(nu, n)]
                dr.num = acc.num + r.num - c.num
                dr.den = acc.den + r.den - c.den
                out[(n, "dr_" + nu)] = dr
    out["_brier"] = {n: float(np.mean((S[n] - Y[ev]) ** 2)) if n not in ("anti12",) else np.nan
                     for n in names}
    return out
