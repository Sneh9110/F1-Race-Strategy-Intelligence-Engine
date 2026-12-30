"""Load public race data and turn it into model-ready tables."""
from __future__ import annotations
import glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(os.environ.get("OFFSET_DATA", Path(__file__).resolve().parents[1] / "raw"))
DRY = ("SOFT", "MEDIUM", "HARD")
STEP = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
NUM = ["time", "lap", "life", "pos", "sesT", "lST", "pin", "pout", "stint", "wTT"]


def season_dir(year: int) -> Path:
    return RAW / f"TracingInsights_{year}"


def load_laps(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All race laps of a season plus one row of metadata per race, in date order."""
    laps, meta = [], []
    for path in glob.glob(str(season_dir(year) / "*" / "Race" / "session_laptimes.json")):
        folder, gp = Path(path).parent, Path(path).parts[-3]
        raw = json.load(open(path))
        n = len(raw["lap"])
        keep = {k: v for k, v in raw.items() if isinstance(v, list) and len(v) == n}
        df = pd.DataFrame(keep).replace("None", np.nan)
        df["gp"] = gp
        info = json.load(open(folder / "session_info.json"))
        quali = json.load(open(folder.parent / "Qualifying" / "session_laptimes.json"))
        q = pd.DataFrame({"drv": quali["drv"], "t": pd.to_numeric(pd.Series(quali["time"]), errors="coerce")})
        best = q.groupby("drv").t.min()
        df["q"] = df.drv.map((best / best.min() - 1) * 100)  # % off pole
        df["q"] = df.q.fillna(df.q.max()).clip(upper=5)
        laps.append(df)
        meta.append({"gp": gp, "date": info["t0_date"][:10], "laps": int(info["total_laps"])})
    L = pd.concat(laps, ignore_index=True)
    for c in NUM:
        L[c] = pd.to_numeric(L[c], errors="coerce")
    L["status"] = L.status.astype(str)
    M = pd.DataFrame(meta).sort_values("date").reset_index(drop=True)
    M["round"] = M.index + 1
    return L.merge(M[["gp", "round"]], on="gp"), M


def load_passes(year: int) -> pd.DataFrame:
    """Counted on-track passes after lap 1 (pit, safety car and retirement swaps removed)."""
    out = []
    for path in glob.glob(str(season_dir(year) / "*" / "Race" / "overtakes.json")):
        raw = json.load(open(path))
        e = pd.DataFrame(raw["events"])
        e["by"] = [raw["drivers"][i] for i in e.a]
        e["on"] = [raw["drivers"][i] for i in e.b]
        e["gp"] = Path(path).parts[-3]
        out.append(e[(e.x == 0) & (e.lap > 1)])
    return pd.concat(out, ignore_index=True)


def following_pairs(L: pd.DataFrame, passes: pd.DataFrame | None, horizon: int = 5) -> pd.DataFrame:
    """One row per (car, car directly ahead) at the end of a lap, when both race on under green.

    y1: passed on the next lap.  yh: passed within `horizon` laps (NaN if a stop, a safety car or
    a retirement interrupts the fight first).  Without a pass list, a pass is an order swap at the line.
    """
    known = None if passes is None else set(zip(passes.gp, passes.by, passes.on, passes.lap.astype(int)))
    rows = []
    for gp, G in L.groupby("gp"):
        G = G[G.sesT.notna()]
        at = {(r.drv, int(r.lap)): r for r in G.itertuples()}

        def clean(r):
            return r is not None and pd.isna(r.pin) and r.status == "1" and r.compound in DRY

        for lap, H in G.groupby("lap"):
            lap = int(lap)
            cars = list(H.sort_values("sesT").itertuples())
            for x, y in zip(cars[:-1], cars[1:]):
                if pd.notna(x.pin) or pd.notna(y.pin) or x.compound not in DRY or y.compound not in DRY:
                    continue
                gap = y.sesT - x.sesT
                if gap > 3:
                    continue
                y1 = yh = np.nan
                for k in range(1, horizon + 1):
                    nx, ny = at.get((x.drv, lap + k)), at.get((y.drv, lap + k))
                    if not (clean(nx) and clean(ny)):
                        break
                    hit = ((gp, y.drv, x.drv, lap + k) in known) if known is not None else ny.sesT < nx.sesT
                    if k == 1:
                        y1 = float(hit)
                    if hit:
                        yh = 1.0
                        break
                    if k == horizon:
                        yh = 0.0
                if np.isnan(y1):
                    continue
                rows.append((gp, x.round, lap, x.drv, y.drv, gap, x.life - y.life,
                             STEP[x.compound] - STEP[y.compound], x.q - y.q, x.time - y.time, y.life, y1, yh))
    P = pd.DataFrame(rows, columns=["gp", "round", "lap", "ahead", "behind", "gap", "off", "soft",
                                    "dq", "dlap", "life", "y1", "yh"])
    return P.dropna(subset=["off", "gap"])
