"""Tyre wear, fuel, pit loss and safety car estimates."""
from __future__ import annotations
import numpy as np
import pandas as pd
from data import DRY

COL = [f"wear_{c}" for c in DRY] + ["c_SOFT", "c_HARD", "fuel", "traffic"]


def clean_laps(L: pd.DataFrame) -> pd.DataFrame:
    """Representative green-flag dry laps, as % of the race's median lap."""
    d = L[(L.status == "1") & L.pin.isna() & L.pout.isna() & L.compound.isin(DRY) & (L.lap > 2) & L.life.notna()].copy()
    d["ref"] = d.groupby("gp").time.transform("median")
    d["pct"] = (d.time / d.ref - 1) * 100
    d = d[d.pct.abs() < 4]
    order = L.dropna(subset=["sesT"]).sort_values(["gp", "lap", "sesT"])
    gap = order.groupby(["gp", "lap"]).sesT.diff()
    d["traffic"] = (gap.reindex(d.index).fillna(9) < 1.5).astype(float)
    return d


def _x(d):
    x = pd.DataFrame(index=d.index)
    for c in DRY:
        x[f"wear_{c}"] = d.life.where(d.compound == c, 0.0) / 10
    x["c_SOFT"], x["c_HARD"] = (d.compound == "SOFT") * 1.0, (d.compound == "HARD") * 1.0
    x["fuel"] = d.lap / d.groupby("gp").lap.transform("max")
    x["traffic"] = d.traffic
    return x[COL]


def _within(v, key):
    return v - v.groupby(key).transform("mean")


def fit_wear(L: pd.DataFrame, shrink: float = 400) -> dict:
    """Pooled fit with driver-in-race effects, then race-level wear pulled toward the pool."""
    d = clean_laps(L)
    key = d.gp + d.drv
    x, y = _within(_x(d), key), _within(d.pct, key)
    lam = np.eye(len(COL))
    pool = np.linalg.solve(x.T @ x + lam, x.T @ y)
    tracks = {}
    for gp, i in d.groupby("gp").groups.items():
        xi, yi = x.loc[i].to_numpy(), y.loc[i].to_numpy()
        # generalised ridge: evidence must earn its way off the pooled value
        s = np.diag(shrink * np.array([x[c].var() for c in COL]))
        tracks[gp] = dict(zip(COL, pool + np.linalg.solve(xi.T @ xi + s, xi.T @ (yi - xi @ pool))))
    resid = y - x.to_numpy() @ pool
    return {"pool": dict(zip(COL, pool)), "track": tracks, "noise": float(resid.std())}


def wear_error(L_train, L_test) -> dict:
    """Error on unseen races for lap time inside a stint, against ignoring tyres and fuel."""
    w = fit_wear(L_train)["pool"]
    d = clean_laps(L_test)
    key = d.gp + d.drv + d.stint.astype(str)
    x, y = _within(_x(d), key), _within(d.pct, key)
    pred = x.to_numpy() @ np.array([w[c] for c in COL])
    return {"n": len(d), "abs_model": float((y - pred).abs().sum()), "abs_flat": float(y.abs().sum())}


def pit_loss(L: pd.DataFrame) -> pd.DataFrame:
    """Seconds lost by each stop: in-lap + out-lap against the driver's own surrounding pace."""
    rows = []
    for (gp, drv), G in L.sort_values("lap").groupby(["gp", "drv"]):
        G = G.set_index("lap")
        for lap in G.index[G.pin.notna()]:
            if lap + 1 not in G.index or lap < 3:
                continue
            near = G[(G.index >= lap - 5) & (G.index <= lap + 6) & G.pin.isna() & G.pout.isna() & (G.status == "1")]
            two = G.loc[[lap, lap + 1]]
            if len(near) < 4 or two.time.isna().any():
                continue
            st = "".join(two.status)
            kind = "green" if set(st) == {"1"} else "sc" if "4" in st else "vsc" if "6" in st else None
            if kind:
                rows.append((gp, drv, lap, kind, two.time.sum() - 2 * near.time.median()))
    return pd.DataFrame(rows, columns=["gp", "drv", "lap", "kind", "loss"])


def sc_rate(L: pd.DataFrame, shrink_races: float = 2.0) -> dict:
    """Chance per lap that a safety car (or VSC) starts, pulled toward the season average."""
    lead = L.groupby(["gp", "lap"]).status.agg(lambda s: "".join(sorted(set("".join(s)))))
    out, starts_all, laps_all = {}, 0, 0
    for gp, s in lead.groupby(level=0):
        on = s.str.contains("4|6").to_numpy()
        starts = int((on[1:] & ~on[:-1]).sum() + on[0])
        out[gp] = [starts, int((~on).sum())]
        starts_all += starts
        laps_all += int((~on).sum())
    rate = starts_all / laps_all
    mean_laps = laps_all / len(out)
    return {"pool": rate, "track": {g: (a + shrink_races * rate * mean_laps) / (b + shrink_races * mean_laps)
                                    for g, (a, b) in out.items()}, "seen": {g: a for g, (a, _) in out.items()}}


def stint_plan(L: pd.DataFrame) -> dict:
    """Typical stint length per compound, as a share of race distance (stints ended by a green stop)."""
    d = L[(L.pin.notna()) & (L.status == "1") & L.compound.isin(DRY) & (L.lap > 5)].copy()
    d["share"] = d.life / d.groupby("gp").lap.transform("max").clip(lower=1)
    full = L.groupby("gp").lap.max()
    d["share"] = d.life / d.gp.map(full)
    return {c: [float(d[d.compound == c].share.median()), float(d[d.compound == c].share.std())] for c in DRY}
