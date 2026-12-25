import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .pairs import PairAccumulator, replay

K_WEEKS, QUANT, LAG_CONTROL = 4, 0.97, 26


class LoadProcess:
    def __init__(self, name, C=36, H=24, rho=0.0, sigma=0.45, season=False, shock=0.0):
        self.name, self.C, self.H, self.rho, self.sigma = name, C, H, rho, sigma
        self.season, self.shock = season, shock

    def params(self, rng):
        h = np.arange(self.H)
        mu = (rng.normal(0, 0.3, (self.C, 1))
              + rng.uniform(0.3, 0.9, (self.C, 1)) * np.sin(2 * np.pi * h / self.H + rng.uniform(0, 6.3, (self.C, 1))))
        amp = rng.uniform(0.1, 0.4, self.C) if self.season else np.zeros(self.C)
        phase = rng.uniform(0, 2 * np.pi, self.C)
        return dict(mu=mu, amp=amp, phase=phase)

    def mean(self, par, t):
        return par["mu"] + (par["amp"] * np.sin(2 * np.pi * t / 52 + par["phase"]))[:, None]

    def simulate(self, rng, par, n_weeks, e_prev=None, t0=0):
        e = np.empty((n_weeks, self.C, self.H))
        w = rng.normal(0, self.shock, n_weeks) if self.shock > 0 else np.zeros(n_weeks)
        prev = (rng.normal(0, self.sigma, (self.C, self.H)) if e_prev is None else e_prev)
        s = np.sqrt(1 - self.rho ** 2) * self.sigma
        for k in range(n_weeks):
            prev = self.rho * prev + s * rng.normal(size=(self.C, self.H))
            e[k] = prev
        logx = np.stack([self.mean(par, t0 + k) for k in range(n_weeks)]) + w[:, None, None] + e
        return logx, e

    def cond_prob(self, par, t, e_prev, logq):
        m = self.mean(par, t) + self.rho * e_prev
        sd = np.sqrt((1 - self.rho ** 2) * self.sigma ** 2 + self.shock ** 2)
        return 1 - ndtr((logq[:, None] - m) / sd)


def thresholds(logx, weeks):
    out = np.empty((len(weeks), logx.shape[1]))
    for k, t in enumerate(weeks):
        win = logx[t - K_WEEKS:t].transpose(1, 0, 2).reshape(logx.shape[1], -1)
        out[k] = np.quantile(win, QUANT, axis=1)
    return out


def features(logx, weeks, logq, m_list=(4, 12)):
    n = len(weeks)
    C, H = logx.shape[1], logx.shape[2]
    win_mean = np.stack([logx[t - K_WEEKS:t].mean((0, 2)) for t in weeks])
    win_sd = np.stack([logx[t - K_WEEKS:t].std((0, 2)) for t in weeks]) + 1e-6
    q = logq[:, :, None]
    sd = win_sd[:, :, None]
    lag1 = (np.stack([logx[t - 1] for t in weeks]) - q) / sd
    lag2 = (np.stack([logx[t - 2] for t in weeks]) - q) / sd
    hour = np.broadcast_to(np.eye(H)[None, None], (n, C, H, H))
    qpos = np.broadcast_to(((logq - win_mean) / win_sd)[:, :, None], (n, C, H))
    out = {"hour": hour, "lag": np.stack([lag1, lag2], -1), "qpos": qpos[..., None]}
    for m in m_list:
        past = np.stack([logx[t - m:t] for t in weeks])
        out[f"rate{m}"] = np.stack([(past > q[:, None]).mean(1),
                                    ((past - q[:, None]) / sd[:, None]).mean(1)], -1)
        lagged = np.stack([logx[t - LAG_CONTROL - m:t - LAG_CONTROL] for t in weeks])
        out[f"lagrate{m}"] = np.stack([(lagged > q[:, None]).mean(1),
                                       ((lagged - q[:, None]) / sd[:, None]).mean(1)], -1)
    return out


MODELS = {
    "lr_F1": ("lr", ["hour", "lag"]),
    "lr_F2": ("lr", ["hour", "lag", "qpos"]),
    "lr_F3m4": ("lr", ["hour", "lag", "qpos", "rate4"]),
    "lr_F3m12": ("lr", ["hour", "lag", "qpos", "rate12"]),
    "lr_F7m12": ("lr", ["hour", "lag", "qpos", "lagrate12"]),
    "hgb_F2": ("hgb", ["hour", "lag", "qpos"]),
    "hgb_F3m12": ("hgb", ["hour", "lag", "qpos", "rate12"]),
}
MEMORY = {"lr_F1": 2, "lr_F2": 2, "lr_F3m4": 4, "lr_F3m12": 12, "lr_F7m12": 2,
          "hgb_F2": 2, "hgb_F3m12": 12}


def design(feat, blocks):
    return np.concatenate([feat[b] for b in blocks], -1)


class World:

    def __init__(self, proc, par, logx, e):
        self.proc, self.par, self.logx, self.e = proc, par, logx, e

    def score(self, weeks, models, oracle=True):
        weeks = np.asarray(weeks)
        logq = thresholds(self.logx, weeks)
        feat = features(self.logx, weeks, logq)
        y = self.logx[weeks] > logq[:, :, None]
        out = {}
        for name, mdl in models.items():
            X = design(feat, MODELS[name][1])
            out[name] = mdl.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1].reshape(y.shape)
        if oracle:
            out["oracle"] = np.stack([self.proc.cond_prob(self.par, t, self.e[t - 1], logq[k])
                                      for k, t in enumerate(weeks)])
        return y, out


def fit_models(world, train_weeks, rng):
    weeks = np.asarray(train_weeks)
    logq = thresholds(world.logx, weeks)
    feat = features(world.logx, weeks, logq)
    y = (world.logx[weeks] > logq[:, :, None]).ravel()
    models = {}
    for name, (kind, blocks) in MODELS.items():
        X = design(feat, blocks)
        X = X.reshape(-1, X.shape[-1])
        if kind == "lr":
            models[name] = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        else:
            models[name] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                                          random_state=int(rng.integers(1e9))).fit(X, y)
    return models


def run_replicate(proc, rng, T=26, n_train=46, burn=56, lags=(52,), block_lags=(52,)):
    par = proc.params(rng)
    total = burn + n_train + 2 + T
    logx, e = proc.simulate(rng, par, total)
    world = World(proc, par, logx, e)
    train = np.arange(burn, burn + n_train)
    ev = np.arange(total - T, total)
    models = fit_models(world, train, rng)
    y, S = world.score(ev, models)
    names = list(S)
    C, H = proc.C, proc.H
    cluster = np.repeat(np.arange(C), H)
    flat = lambda a: a.reshape(a.shape[0], -1)
    yf = flat(y)
    Sf = {n: flat(S[n]) for n in names}
    out = {}
    for n in names:
        acc = PairAccumulator(T, cluster)
        acc.add_naive(yf, Sf[n])
        out[(n, "naive")] = acc
        out[(n, "replay_oracle")] = replay(flat(S["oracle"]), Sf[n], cluster)

    def edited(i_abs, block_src):
        lx = logx.copy()
        ee = e.copy()
        for t_dst, t_src in block_src:
            lx[t_dst] = lx[t_src]
            ee[t_dst] = e[t_src]
        return World(proc, par, lx, ee)

    for sur in ["oracle", "pool"] + [f"shift{L}" for L in lags]:
        accs = {n: PairAccumulator(T, cluster) for n in names}
        for i in range(T):
            ti = ev[i]
            late = ev[i + 2:]
            if late.size == 0:
                continue
            if sur == "oracle":
                lx = logx.copy()
                ee = e.copy()
                fresh, fe = proc.simulate(rng, par, 1, e_prev=e[ti - 1], t0=ti)
                lx[ti], ee[ti] = fresh[0], fe[0]
                w2 = World(proc, par, lx, ee)
            elif sur == "pool":
                w2 = edited(ti, [(ti, int(rng.integers(burn, burn + n_train)))])
            else:
                w2 = edited(ti, [(ti, ti - int(sur[5:]))])
            y2, S2 = w2.score(late, models)
            for n in names:
                accs[n].add(i, yf[i], Sf[n][i], flat(y2), flat(S2[n]), late - ev[0])
        for n in names:
            out[(n, "rhr_" + sur)] = accs[n]
    for L in block_lags:
        accs = {n: PairAccumulator(T, cluster) for n in names}
        for i in range(T):
            ti = ev[i]
            for tj in ev[i + 2:]:
                w2 = edited(ti, [(t, t - L) for t in range(ti, tj - 1)])
                y2, S2 = w2.score([tj], models)
                for n in names:
                    accs[n].add(i, yf[i], Sf[n][i], flat(y2), flat(S2[n]), np.array([tj - ev[0]]))
        for n in names:
            out[(n, f"rhrblock_shift{L}")] = accs[n]
    accs = {n: PairAccumulator(T, cluster) for n in names}
    for i in range(T):
        ti = ev[i]
        late = ev[i + 2:]
        if late.size == 0:
            continue
        cont, ce = proc.simulate(rng, par, total - ti, e_prev=e[ti - 1], t0=ti)
        lx = np.concatenate([logx[:ti], cont])
        ee = np.concatenate([e[:ti], ce])
        y2, S2 = World(proc, par, lx, ee).score(late, models)
        for n in names:
            accs[n].add(i, yf[i], Sf[n][i], flat(y2), flat(S2[n]), late - ev[0])
    for n in names:
        out[(n, "truthB")] = accs[n]
    tw = np.asarray(train)
    y_tr = world.logx[tw] > thresholds(world.logx, tw)[:, :, None]
    q_nu = {"oracle": Sf["oracle"],
            "pool": np.broadcast_to(flat(y_tr).mean(0), yf.shape),
            "lrF1": Sf["lr_F1"], "lrF2": Sf["lr_F2"]}
    for nu, q in q_nu.items():
        for n in names:
            acc = PairAccumulator(T, cluster)
            for i in range(T):
                j = np.arange(i + 2, T)
                acc.add_soft(i, q[i], Sf[n][i], yf[j], Sf[n][j], j)
            out[(n, "elr_" + nu)] = acc
    brier = {n: float(np.mean((S[n] - y) ** 2)) for n in names}
    return out, brier


LOAD_PROCESSES = {
    "S8_iid": lambda: LoadProcess("S8_iid"),
    "S9_pos": lambda: LoadProcess("S9_pos", rho=0.5),
    "S9_neg": lambda: LoadProcess("S9_neg", rho=-0.3),
    "S10_season_shock": lambda: LoadProcess("S10_season_shock", rho=0.3, season=True, shock=0.15),
}
