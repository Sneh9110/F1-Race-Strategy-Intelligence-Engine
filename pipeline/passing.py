"""The core model: how likely is a pass, and how much tyre advantage does it take?"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Race names are not circuits. The 2025 Spanish GP ran at Barcelona and the 2026 one in Madrid;
# the 2026 Bahrain GP was moved to Sepang, Malaysia.
SAME_TRACK_2025 = {"Barcelona Grand Prix": "Spanish Grand Prix", "Spanish Grand Prix": None, "Bahrain Grand Prix": None}
BASE = ["off", "soft", "dq", "lg", "lg2", "prior", "en"]
MAX_GAP = {"y1": 3.0, "yh": 1.5}


def track_prior(P25: pd.DataFrame, shrink: float = 30) -> dict[str, float]:
    """How easy passing was at each track in 2025, as shrunk log-odds against the average."""
    d = P25[P25.gap < 1.5]
    mean = d.y1.mean()
    s = d.groupby("gp").y1.agg(["sum", "size"])
    p = (s["sum"] + shrink * mean) / (s["size"] + shrink)
    return (np.log(p / (1 - p)) - np.log(mean / (1 - mean))).to_dict()


def prior_for(gp: str, prior: dict[str, float]) -> float:
    key = SAME_TRACK_2025.get(gp, gp)
    return prior.get(key, 0.0) if key else 0.0


def design(d: pd.DataFrame, prior: dict[str, float]) -> pd.DataFrame:
    lg = np.log(d.gap.clip(lower=0) + 0.15)
    return pd.DataFrame({
        "off": d.off.clip(-25, 25) / 10,   # tens of laps fresher
        "soft": d.soft,                    # compound steps softer
        "dq": d.dq.clip(-2, 2),            # % faster in qualifying
        "lg": lg, "lg2": lg ** 2,
        "en": d.en.fillna(0).clip(-3, 3) if "en" in d else 0.0,  # MJ more battery used on the last lap (virtual sensor)
        "prior": [prior_for(g, prior) for g in d.gp],
    }, index=d.index)


class PassModel:
    """Ridge logistic regression with a shrunken effect for every track seen in training."""

    def __init__(self, target: str = "yh", drop: tuple[str, ...] = (), track_scale: float = 0.6):
        self.target, self.cols, self.track_scale = target, [c for c in BASE if c not in drop], track_scale

    def _x(self, d, prior):
        x = design(d, prior)[self.cols].to_numpy(float)
        t = np.array([[self.track_scale * (g == k) for k in self.tracks] for g in d.gp], float).reshape(len(d), -1)
        return np.hstack([x, t])

    def fit(self, P, prior, tracks=None):
        d = P[(P.gap <= MAX_GAP[self.target]) & P[self.target].notna()]
        self.tracks, self.prior = tracks or sorted(d.gp.unique()), prior
        self.lr = LogisticRegression(alpha=1.0, max_iter=2000).fit(self._x(d, prior), d[self.target])
        return self

    def predict(self, d):
        return self.lr.predict_proba(self._x(d, self.prior))[:, 1]

    def params(self) -> dict:
        c = self.lr.coef_[0]
        out = {"b0": float(self.lr.intercept_[0])} | {k: float(v) for k, v in zip(self.cols, c)}
        out["track"] = {g: float(v * self.track_scale) + out.get("prior", 0) * prior_for(g, self.prior)
                        for g, v in zip(self.tracks, c[len(self.cols):])}
        return out


def price(par: dict, gp: str, target: float = 0.5, gap: float = 0.8) -> float:
    """Laps of tyre advantage needed for a `target` chance, same compound and equal pace."""
    lg = np.log(gap + 0.15)
    rest = par["b0"] + par["lg"] * lg + par["lg2"] * lg ** 2 + par["track"].get(gp, 0.0)
    return float((np.log(target / (1 - target)) - rest) / par["off"] * 10)


def price_ranges(P, prior, n: int = 200, seed: int = 7) -> dict[str, tuple[float, float]]:
    """80% range by re-sampling whole fights (pairs of drivers) inside each race."""
    rng = np.random.default_rng(seed)
    d = P[(P.gap <= MAX_GAP["yh"]) & P.yh.notna()].copy()
    d["fight"] = d.gp + d.ahead + d.behind
    groups = {g: [f.index.to_numpy() for _, f in G.groupby("fight")] for g, G in d.groupby("gp")}
    tracks, draws = sorted(groups), {g: [] for g in groups}
    for _ in range(n):
        idx = np.concatenate([fs[i] for fs in groups.values() for i in rng.integers(0, len(fs), len(fs))])
        par = PassModel("yh").fit(d.loc[idx], prior, tracks).params()
        for g in tracks:
            draws[g].append(price(par, g))
    return {g: tuple(np.percentile(v, [10, 90])) for g, v in draws.items()}
