"""Five seasons of tyre wear: how lap time changes through a stint, given tyre, track and weather."""
from __future__ import annotations
import lightgbm as lgb
import numpy as np
import pandas as pd
from data import DRY, load_laps

FEATURES = ["dl", "life", "comp", "prog", "dprog", "wTT", "wAT", "wH", "wWS", "dT", "ahead", "g0", "hs", "total", "era26", "q"]
# race names that moved circuit
MOVED = {(2026, "Spanish Grand Prix"): "Madrid", (2026, "Bahrain Grand Prix"): "Sepang", (2026, "Barcelona Grand Prix"): "Spanish Grand Prix"}
PARAMS = dict(objective="mae", n_estimators=350, learning_rate=0.04, num_leaves=24, min_child_samples=300, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=20, verbose=-1, n_jobs=2, random_state=1)


def stints(years=range(2022, 2027)) -> pd.DataFrame:
    parts = []
    for y in years:
        L, M = load_laps(y)
        L["year"], L["total"] = y, L.gp.map(M.set_index("gp").laps)
        parts.append(L)
    A = pd.concat(parts, ignore_index=True)
    for c in ("wAT", "wTT", "wH", "wWS"):
        A[c] = pd.to_numeric(A[c], errors="coerce")
    A["id"] = A.year.astype(str) + A.gp
    A["circ"] = [MOVED.get(k, k[1]) for k in zip(A.year, A.gp)]
    line = A.dropna(subset=["sesT"]).sort_values(["id", "lap", "sesT"])
    A["ahead"] = line.groupby(["id", "lap"]).sesT.diff().reindex(A.index).fillna(20).clip(0, 20)
    C = A[(A.status == "1") & A.pin.isna() & A.pout.isna() & A.compound.isin(DRY) & A.life.notna() & (A.lap > 2) & (A.wR.astype(str) != "True")]
    C = C.sort_values(["id", "drv", "lap"]).copy()
    C["pct"] = (C.time / C.groupby("id").time.transform("median") - 1) * 100
    C = C[C.pct.abs() < 4]
    C["st"] = C.id + C.drv + C.stint.astype(str)
    C["k"] = C.groupby("st").cumcount()
    ref = C[C.k < 3].groupby("st").agg(p0=("pct", "mean"), l0=("lap", "mean"), t0=("wTT", "mean"), g0=("ahead", "mean"))
    D = C[(C.k >= 3) & (C.groupby("st").lap.transform("size") >= 8)].join(ref, on="st")
    D["y"], D["dl"], D["prog"] = D.pct - D.p0, D.lap - D.l0, D.lap / D.total  # y: % slower than the stint's first laps
    D["dprog"], D["comp"], D["dT"] = D.dl / D.total, D.compound.map({c: i for i, c in enumerate(DRY)}), D.wTT - D.t0
    D["era26"], D["seq"] = (D.year == 2026) * 1, D.year * 100 + D["round"]
    slope = D.groupby(["circ", "seq"]).apply(lambda g: pd.Series({"sl": (g.y * g.dl).sum() / (g.dl ** 2).sum(), "n": len(g)}), include_groups=False).reset_index()

    def seen(c, q):
        h = slope[(slope.circ == c) & (slope.seq < q)]
        return (h.sl * h.n).sum() / h.n.sum() if len(h) else np.nan
    key = D[["circ", "seq"]].drop_duplicates()
    key["hs"] = [seen(c, q) for c, q in key.values]
    return D.merge(key, on=["circ", "seq"])


def fit(tr: pd.DataFrame, **over):
    return lgb.LGBMRegressor(**{**PARAMS, **over}).fit(tr[FEATURES], tr.y, sample_weight=np.where(tr.year == 2026, 3.0, 1.0))


def wear_table(model, d: pd.DataFrame, fuel: float) -> dict:
    """Seconds-free wear per 10 laps for each compound in this race's opening conditions, fuel burn removed."""
    first = d[d.lap <= max(8, d.lap.min() + 3)]
    base = first[["wTT", "wAT", "wH", "wWS"]].median()
    total, hs, era = d.total.iloc[0], d.hs.iloc[0], d.era26.iloc[0]
    out = {}
    for i, c in enumerate(DRY):
        age = np.arange(4, 24)
        rows = []
        for start in (0.1, 0.3, 0.5):
            x = pd.DataFrame({"dl": age - 2.0, "life": age, "comp": i, "prog": start + age / total, "dprog": (age - 2) / total, "dT": 0.0,
                              "ahead": 3.0, "g0": 3.0, "hs": hs, "total": total, "era26": era, "q": 1.0})
            for k in base.index:
                x[k] = base[k]
            y = model.predict(x[FEATURES]) - fuel * x.dprog
            rows.append(np.polyfit(age, y, 1)[0] * 10)
        out[f"wear_{c}"] = float(np.clip(np.mean(rows), 0.05, 1.2))
    return out


def walk_forward(first=6):
    """Test on every 2026 race using only earlier races, and return that race's wear table."""
    D = stints()
    from tyres import fit_wear
    L26, _ = load_laps(2026)
    tables, rows = {}, []
    for r in range(first, 24):
        q = 202600 + r
        tr, te = D[D.seq < q], D[D.seq == q]
        fuel = fit_wear(L26[L26["round"] < r])["pool"]["fuel"]
        m = fit(tr)
        if len(te):
            t26 = tr[tr.year == 2026]
            m26 = fit(t26, min_child_samples=150)
            rows.append({"gp": te.gp.iloc[0], "n": len(te), "five": float((te.y - m.predict(te[FEATURES])).abs().mean()),
                         "one": float((te.y - m26.predict(te[FEATURES])).abs().mean()), "flat": float(te.y.abs().mean())})
            tables[str(r)] = wear_table(m, te, fuel)
    n = sum(x["n"] for x in rows)
    score = {k: sum(x[k] * x["n"] for x in rows) / n for k in ("five", "one", "flat")}
    laps = sum(len(load_laps(y)[0]) for y in range(2022, 2027))
    return tables, {"score": score, "races": rows, "n": n, "trainLaps": laps, "trainRaces": int(D.id.nunique())}


if __name__ == "__main__":
    t, s = walk_forward()
    print(s["score"], s["n"], s["trainLaps"])
    for k, v in t.items():
        print(k, {a: round(b, 2) for a, b in v.items()})
