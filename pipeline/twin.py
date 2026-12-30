"""Virtual sensors: battery charge, tyre temperature and pressure, worked out from how the car moves.

Everything here can run during a race. Each reading uses this race up to that moment plus earlier races,
never later laps. (The track's shape is the one exception: it is taken as known before the start.)

None of these are broadcast. We resample each car's public telemetry (speed, throttle, brake, distance),
work out the power at the wheels, and compare it with what the 2026 rules allow the engine and motor to give.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from numba import njit
from data import DRY, season_dir

DT, G, RHO = 0.2, 9.81, 1.17
CAR, FUEL, ICE, MOTOR, STORE = 768.0, 72.0, 400e3, 350e3, 4e6   # kg, kg, W, W, J
CR = 0.012
EFF = 0.93  # gearbox and driveline
MAX_LAT = 46.0  # m/s2; anything above is map noise
# Pirelli's published cooling curves for 2026: about 0.128 psi per degree on both axles
PSI_PER_C, COLD_REF = 0.128, 70.0
NODE = 5.0  # metres between track map nodes


def motor_cap(kmh, overtake=False):
    """FIA C5.2.8: 1800 - 5v kW, falling four times faster from 340 km/h; 7100 - 20v in Overtake Mode."""
    kmh = np.asarray(kmh, float)
    normal = np.where(kmh < 340, 1800 - 5 * kmh, 6900 - 20 * kmh)
    return np.clip(np.where(overtake, 7100 - 20 * kmh, normal), 0, 350) * 1e3


def smooth(x, n):
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(x, n // 2, mode="edge"), k / k.sum(), mode="valid")[: len(x)]


def ring(x, n):
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.r_[x[-n:], x, x[:n]], k / k.sum(), mode="same")[n:-n]


def track_map(gp: str, outline=None) -> dict:
    """Curvature and slope every 5 m, averaged over several laps to beat GPS noise."""
    kap, slope, length = [], [], []
    for f in [] if outline is not None else sorted((season_dir(2026) / gp / "Race").glob("*/1[0-9]_tel.json"))[::7][:24]:
        t = json.load(open(f))["tel"]
        d = pd.DataFrame({k: pd.to_numeric(pd.Series(t[k]), errors="coerce") for k in ("distance", "x", "y", "z")}).dropna()
        d = d[d.distance.diff().fillna(1) > 0]
        if len(d) < 150:
            continue
        L = d.distance.iloc[-1]
        s = np.linspace(0, 1, 1200, endpoint=False)
        x, y, z = (np.interp(s * L, d.distance, d[c]) / 10 for c in ("x", "y", "z"))
        step = L / 1200
        x, y, z = ring(x, 9), ring(y, 9), ring(z, 41)
        dx, dy = np.gradient(x, step), np.gradient(y, step)
        kap.append(np.gradient(np.unwrap(np.arctan2(dy, dx)), step))
        slope.append(np.gradient(z, step))
        length.append(L)
    if len(kap) < 4 and outline is not None:
        p = np.array(outline, float)
        c = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[p, p[:1]], axis=0).T))]
        s = np.linspace(0, c[-1], 1200, endpoint=False)
        q = np.r_[p, p[:1]]
        x, y = ring(np.interp(s, c, q[:, 0]), 9), ring(np.interp(s, c, q[:, 1]), 9)
        return {"kappa": -np.gradient(np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))) , "slope": np.zeros(1200), "length": None}
    return {"kappa": ring(np.median(kap, 0), 7), "slope": np.clip(ring(np.median(slope, 0), 25), -0.12, 0.12), "length": float(np.median(length))}


def series(gp: str, code: str, H: pd.DataFrame, t0: float) -> pd.DataFrame | None:
    """One car's whole race on a uniform clock."""
    parts = []
    for r in H.sort_values("lap").itertuples():
        f = season_dir(2026) / gp / "Race" / code / f"{int(r.lap)}_tel.json"
        if not f.exists() or pd.isna(r.sesT):
            continue
        t = json.load(open(f))["tel"]
        d = pd.DataFrame({k: pd.to_numeric(pd.Series(t[k]), errors="coerce") for k in ("time", "speed", "throttle", "brake", "gear", "distance")}).dropna()
        if len(d) < 30:
            continue
        dur = r.time if pd.notna(r.time) else d.time.iloc[-1]
        start = r.sesT - dur - t0
        g = np.arange(np.ceil(start / DT) * DT, r.sesT - t0, DT)
        u = g - start
        v = np.interp(u, d.time, d.speed)
        run = np.cumsum(v)  # distance from speed: the published distance is corrupt at some events
        parts.append(pd.DataFrame({
            "t": g, "lap": int(r.lap), "v": v, "thr": np.interp(u, d.time, d.throttle).clip(0, 100),
            "brk": np.interp(u, d.time, d.brake) > 0.5, "gear": d.gear.to_numpy()[np.clip(np.searchsorted(d.time, u), 0, len(d) - 1)],
            "s": ((run - run[0]) / max(run[-1], 1)).clip(0, 0.99999)}))
    if not parts:
        return None
    x = pd.concat(parts, ignore_index=True).drop_duplicates("t")
    v = smooth(x.v.to_numpy() / 3.6, 7)
    x["ms"], x["a"] = v, np.gradient(v, DT)
    x.loc[x.t.diff() > 1, "a"] = 0
    return x


def forces(x: pd.DataFrame, tm: dict, total: int, cda: float):
    n = (x.s.to_numpy() * 1200).astype(int) % 1200
    m = CAR + FUEL * (1 - x.lap.to_numpy() / total)
    v = x.ms.to_numpy()
    push = m * x.a.to_numpy() + CR * m * G + m * G * tm["slope"][n]
    drag = 0.5 * RHO * cda * v ** 2
    return m, v, push, drag, np.clip(v ** 2 * tm["kappa"][n], -MAX_LAT, MAX_LAT)


def fit_drag(cars: list[pd.DataFrame], tm: dict, total: int) -> float:
    """Drag is the one unknown left. Energy conservation pins it: over a race, energy spent = energy harvested."""
    lo, hi = 0.5, 1.9
    for _ in range(14):
        mid = (lo + hi) / 2
        net = 0.0
        for x in cars:
            e, r = battery(x, tm, total, mid)
            net += float(np.nansum(e) - np.nansum(r))
        lo, hi = (mid, hi) if net < 0 else (lo, mid)
    return (lo + hi) / 2


@njit(cache=True)
def _charge(net, start, cap, leak):
    out, e = np.empty(len(net)), start
    for i in range(len(net)):
        e = min(cap, max(0.0, e + net[i] - leak[i]))
        out[i] = e
    return out


@njit(cache=True)
def _heat(q, v, ta, tt, fresh):
    """Two-node tyre: tread surface and carcass. Heat in from sliding, out to air and track."""
    n = q.shape[0]
    S, B = np.empty((n, 4)), np.empty((n, 4))
    s, b = np.full(4, 80.0), np.full(4, 75.0)
    for i in range(n):
        if fresh[i]:
            s[:] = 70.0; b[:] = 68.0
        air = 0.020 + 0.00075 * v[i]
        for j in range(4):
            ds = q[i, j] - air * (s[j] - ta[i]) - 0.050 * (s[j] - tt[i]) - 0.34 * (s[j] - b[j])
            db = 0.0150 * (s[j] - b[j]) - 0.0036 * (b[j] - ta[i])
            s[j] += ds * 0.2; b[j] += db * 0.2
        S[i], B[i] = s, b
    return S, B


def battery(x, tm, total, cda, eff=EFF):
    m, v, push, drag, lat = forces(x, tm, total, cda)
    thr, brk = x.thr.to_numpy(), x.brk.to_numpy()
    wheel = (push + drag) * v
    full = (thr > 97) & ~brk & (v > 40)
    elec = np.where(full, wheel / eff - ICE, 0.0)
    elec = np.clip(elec, -MOTOR, motor_cap(v * 3.6, True))
    slow = (thr < 8) | brk
    regen = np.where(slow, np.clip(-wheel * 0.8, 0, MOTOR), 0.0)
    return smooth(elec, 5) * DT, regen * DT


def tyres(x, tm, total, cda):
    """Tyre temperatures as a cold part plus a heated part. The heated part is later scaled per axle."""
    m, v, push, drag, lat = forces(x, tm, total, cda)
    lon = (push + drag) / m
    down = 0.5 * RHO * 3.0 * v ** 2
    W = m * G + down
    share = np.array([0.225, 0.225, 0.275, 0.275])
    side = np.clip(0.30 * lat / G, -0.42, 0.42)  # load moves to the outside tyres; + is a left turn
    dive = np.clip(-0.07 * lon / G, -0.3, 0.3)
    load = W[:, None] * share * (1 + np.c_[-side, side, -side, side]) * (1 + np.c_[dive, dive, -dive, -dive])
    fy = m * np.abs(lat)
    fy = fy[:, None] * load / load.sum(1, keepdims=True)
    brake, drive = np.maximum(-lon, 0) * m, np.maximum(lon, 0) * m
    fx = np.c_[brake * 0.29, brake * 0.29, brake * 0.21 + drive * 0.5, brake * 0.21 + drive * 0.5]
    F = np.hypot(fx, fy)
    slip = 0.035 + 0.030 * (F / np.maximum(load, 1)) ** 2
    q = F * v[:, None] * slip / 1e3  # kW of sliding heat
    fresh = np.r_[True, (x.stint.to_numpy()[1:] != x.stint.to_numpy()[:-1])]
    air, road = x.air.to_numpy(float), x.road.to_numpy(float)
    S0, B0 = _heat(np.zeros_like(q), v, air, road, fresh)
    S1, B1 = _heat(q, v, air, road, fresh)
    return S0, B0, S1 - S0, B1 - B0


LENGTH = {"Monaco Grand Prix": 3337.0, "Hungarian Grand Prix": 4381.0}  # no usable GPS: public outline


def load_cars(gp, L, M, outline=None):
    H = L[(L.gp == gp) & L.sesT.notna()]
    t0, total = H.lST[H.lap == 1].min(), int(M.set_index("gp").laps[gp])
    tm = track_map(gp, outline if gp in LENGTH else None)
    if tm["length"] is None:
        tm["length"] = LENGTH[gp]
        tm["kappa"] = tm["kappa"] / (tm["length"] / 1200)
    cars = {}
    for code, h in H.groupby("drv"):
        x = series(gp, code, h, t0)
        if x is None or len(x) < 2000:
            continue
        i = h.set_index("lap")
        for c, k in (("stint", "stint"), ("air", "wAT"), ("road", "wTT")):
            x[c] = pd.to_numeric(x.lap.map(i[k]), errors="coerce").ffill().bfill()
        cars[code] = x
    return cars, tm, total


WINDOW = 100.0  # C
GRID = np.linspace(0.5, 1.9, 29)
HOLD = 3.0      # how many laps of evidence the earlier races count for
SETTLE = 600.0  # seconds before a car's own energy balance gets half its weight


def _clock(cars):
    """When the leader finished each lap, and which of those moments each 0.2 s step comes after."""
    ends = pd.concat([x.groupby("lap").t.last() for x in cars.values()], axis=1).min(axis=1).sort_index().cummax().to_numpy()
    n = int(max(x.t.max() for x in cars.values()) / DT) + 2
    return ends, n


def _at(x, n):
    return np.clip(np.round(x.t.to_numpy() / DT).astype(int), 0, n - 1)


def live_drag(cars, tm, total, prior):
    """Drag as it could be known at the end of each lap. Entry k uses laps 1..k; entry 0 is earlier races only."""
    ends, n = _clock(cars)
    at = np.clip((ends / DT).astype(int), 0, n - 1)
    net = np.empty((len(GRID), len(ends)))
    for g, cda in enumerate(GRID):
        tot = np.zeros(n)
        for x in cars.values():
            e, r = battery(x, tm, total, cda)
            np.add.at(tot, _at(x, n), np.nan_to_num(e - r))
        net[g] = np.cumsum(tot)[at]
    fit = np.array([np.interp(0.0, np.maximum.accumulate(net[:, k]), GRID) for k in range(len(ends))])
    k = np.arange(1, len(ends) + 1)
    return ends, np.r_[prior, (k * fit + HOLD * prior) / (k + HOLD)], fit


def sense(cars, tm, total, prior=(1.1, (1.0, 1.0))):
    """Add battery charge, tyre heat and temperatures to every car of one race, moment by moment.

    Drag, energy balance and tyre heat are re-estimated each lap from the race so far. `prior` holds drag and
    tyre heat from earlier races. Teams set pressures and cooling so the carcass runs in its window, and we
    cannot see those settings, so the field's average carcass is held at 100 C: compare cars, not the exact number.
    Returns the drag and tyre heat the finished race points to, for use as the next race's prior.
    """
    ends, drag, fit = live_drag(cars, tm, total, prior[0])
    n = _clock(cars)[1]
    cold, hot, num = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    parts = {}
    for code, x in cars.items():
        done = np.searchsorted(ends, x.t.to_numpy(), side="right")  # laps finished by the leader at this moment
        cda = drag[done]
        e, r = battery(x, tm, total, cda)
        x["spend"], x["regen"] = np.maximum(e, 0), np.maximum(-e, 0) + r
        net = np.nan_to_num(x.regen.to_numpy() - x.spend.to_numpy())
        # hold each car to energy balance over its finished laps, so small power errors do not pile up
        last = x.lap.to_numpy() != np.r_[-1, x.lap.to_numpy()[:-1]]
        so_far, steps = np.r_[0, np.cumsum(net)[:-1]], np.arange(len(x))
        own = pd.Series(np.where(last, so_far / (steps + SETTLE / DT), np.nan)).ffill().to_numpy()
        x["soc"] = _charge(net, 0.85 * STORE, STORE, own) / STORE
        S0, B0, S1, B1 = tyres(x, tm, total, cda)
        parts[code] = (done, S0, B0, S1, B1)
        i, warm = _at(x, n), x.t.to_numpy() > 180
        np.add.at(cold, i[warm], np.c_[B0[warm, :2].mean(1), B0[warm, 2:].mean(1)])
        np.add.at(hot, i[warm], np.c_[B1[warm, :2].mean(1), B1[warm, 2:].mean(1)])
        np.add.at(num, i[warm], 1)
    at = np.clip((ends / DT).astype(int), 0, n - 1)
    N, C, H = np.cumsum(num)[at], np.cumsum(cold, 0)[at], np.cumsum(hot, 0)[at]
    k = np.arange(1, len(ends) + 1)[:, None]
    raw = np.where(N[:, None] > 0, (WINDOW * N[:, None] - C) / np.maximum(H, 1), np.array(prior[1]))
    scale = np.r_[[np.array(prior[1], float)], (k * raw + HOLD * np.array(prior[1])) / (k + HOLD)]
    for code, x in cars.items():
        done, S0, B0, S1, B1 = parts[code]
        w = scale[done][:, [0, 0, 1, 1]]
        for j, name in enumerate(("fl", "fr", "rl", "rr")):
            x[f"s_{name}"], x[f"b_{name}"] = S0[:, j] + w[:, j] * S1[:, j], B0[:, j] + w[:, j] * B1[:, j]
    return float(fit[-1]), tuple(map(float, raw[-1]))


BAD_TELEMETRY = {"Hungarian Grand Prix"}  # speed trace is corrupt at source (357 km/h at the Hungaroring)


CACHE = season_dir(2026).parent / "twin_live.pkl"


def _one(job):
    gp, L, M, outline, prior = job
    cars, tm, total = load_cars(gp, L, M, outline)
    found = sense(cars, tm, total, prior)
    rows = []
    for code, x in cars.items():
        g = x.groupby("lap")
        rows.append(pd.DataFrame({"soc": g.soc.last(), "spend": g.spend.sum() / 1e6, "regen": g.regen.sum() / 1e6}).reset_index().assign(drv=code, gp=gp))
    return gp, found, pd.concat(rows)


def priors(found: dict, order: list[str]) -> dict:
    """For each race, the median drag and tyre heat of the races before it. The first race gets round numbers."""
    out, seen = {}, []
    for gp in order:
        out[gp] = (float(np.median([a for a, _ in seen])), tuple(np.median([b for _, b in seen], axis=0).tolist())) if seen else START
        if gp in found and gp not in BAD_TELEMETRY:
            seen.append(found[gp])
    return out


START = (1.1, (1.0, 1.0))


def lap_table(L, M, outlines) -> tuple[pd.DataFrame, dict]:
    """Battery use per car and lap for the whole season, and each race's prior (cached, a few minutes to rebuild)."""
    import pickle
    from concurrent.futures import ProcessPoolExecutor
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    job = lambda g, p: (g, L[L.gp == g], M, outlines.get(g), p)
    with ProcessPoolExecutor(2) as ex:
        # what each finished race points to does not depend on its prior, except tyre heat very slightly
        found = {o[0]: o[1] for o in ex.map(_one, [job(g, START) for g in M.gp])}
        before = priors(found, list(M.gp))
        out = list(ex.map(_one, [job(g, before[g]) for g in M.gp]))
    res = pd.concat([o[2] for o in out], ignore_index=True), before
    pickle.dump(res, open(CACHE, "wb"))
    return res
