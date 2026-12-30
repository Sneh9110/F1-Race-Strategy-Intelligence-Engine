"""Train every model and write the static files the web app reads."""
from __future__ import annotations
import json, math, re, unicodedata, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from data import DRY, RAW, following_pairs, load_laps, load_passes, season_dir
from passing import MAX_GAP, PassModel, price, price_ranges, prior_for, track_prior
from energy import N, corner_limit, plan
from pace import walk_forward
from twin import BAD_TELEMETRY, fit_drag, lap_table, load_cars
from tyres import fit_wear, pit_loss, sc_rate, stint_plan

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "web" / "public" / "data"
FIRST_TESTED_ROUND = 6
F1DB = RAW / "f1db_f1db" / "src" / "data" / "seasons"

# 2027 round slug -> (2026 event or None, 2025 event or None, short name, geojson id if no 2026 telemetry)
CAL = {
    # the 2026 Bahrain GP ran at Sepang, so Sakhir has no 2026 evidence
    "bahrain": (None, "Bahrain", "Sakhir", "bh-2002"), "saudi-arabia": (None, "Saudi Arabian", "Jeddah", "sa-2021"),
    "australia": ("Australian", "Australian", "Melbourne", None), "japan": ("Japanese", "Japanese", "Suzuka", None),
    "china": ("Chinese", "Chinese", "Shanghai", None), "miami": ("Miami", "Miami", "Miami", None),
    "canada": ("Canadian", "Canadian", "Montréal", None), "monaco": ("Monaco", "Monaco", "Monaco", None),
    "portugal": (None, None, "Portimão", "pt-2008"), "great-britain": ("British", "British", "Silverstone", None),
    "austria": ("Austrian", "Austrian", "Spielberg", None), "belgium": ("Belgian", "Belgian", "Spa", None),
    "hungary": ("Hungarian", "Hungarian", "Budapest", None), "italy": ("Italian", "Italian", "Monza", None),
    "spain": ("Spanish", None, "Madrid", None), "azerbaijan": ("Azerbaijan", "Azerbaijan", "Baku", None),
    "turkey": (None, None, "Istanbul", "tr-2005"), "singapore": ("Singapore", "Singapore", "Singapore", None),
    "united-states": ("United States", "United States", "Austin", None), "mexico": ("Mexico City", "Mexico City", "Mexico City", None),
    "sao-paulo": ("São Paulo", "São Paulo", "Interlagos", None), "las-vegas": ("Las Vegas", "Las Vegas", "Las Vegas", None),
    "qatar": ("Qatar", "Qatar", "Lusail", None), "abu-dhabi": ("Abu Dhabi", "Abu Dhabi", "Yas Marina", None),
}


# F1DB dates are UTC; the Las Vegas race starts on Saturday night local time
LOCAL_DATE = {"las-vegas": "2027-11-20"}
# 2026 GPS missing (Monaco) or broken (Hungary): use the public outline, paced by the real speed trace
NO_GPS = {"Monaco Grand Prix": "mc-1929", "Hungarian Grand Prix": "hu-1986"}


def slug(gp: str) -> str:
    s = unicodedata.normalize("NFKD", gp.replace(" Grand Prix", "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]+", "-", s.lower())


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(o) or math.isinf(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write(name: str, obj) -> None:
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, separators=(",", ":")))


def normalise(x, y, rot=0.0):
    """Rotate, flip to screen coordinates and scale to a 1000-unit box."""
    a = math.radians(rot or 0)
    X, Y = x * math.cos(a) - y * math.sin(a), -(x * math.sin(a) + y * math.cos(a))
    s = 1000 / max(np.ptp(X), np.ptp(Y))
    return (X - X.min()) * s, (Y - Y.min()) * s


def telemetry_track(gp: str) -> dict:
    """Outline from one real racing lap. `f` is the share of lap time spent to reach each point."""
    folder = season_dir(2026) / gp / "Race"
    c = json.load(open(folder / "corners.json"))
    for path in sorted(folder.glob("*/*_tel.json")):
        raw = json.load(open(path))["tel"]
        tel = pd.DataFrame({k: pd.to_numeric(pd.Series(raw[k]), errors="coerce") for k in ("x", "y", "time", "speed")})
        size, tel = len(tel), tel.dropna().drop_duplicates("time")
        if gp in NO_GPS or len(tel) <= 0.9 * size:
            continue
        # some laps repeat one GPS point or stop part way round: the lap must move and must join up
        ends = math.hypot(tel.x.iloc[-1] - tel.x.iloc[0], tel.y.iloc[-1] - tel.y.iloc[0])
        if len(tel[["x", "y"]].drop_duplicates()) > 0.9 * size and ends < 0.06 * max(np.ptp(tel.x), np.ptp(tel.y)):
            break
    else:
        d = pd.DataFrame({k: pd.to_numeric(pd.Series(raw[k]), errors="coerce") for k in ("distance", "time", "speed")}).dropna()
        return geo_track(NO_GPS[gp], d.time / d.time.iloc[-1], d.distance / d.distance.iloc[-1], d.speed)
    x, y, t = (tel[k].to_numpy() for k in ("x", "y", "time"))
    cx, cy = (np.array(c[k], float) for k in ("X", "Y"))
    X, Y = normalise(np.r_[x, cx], np.r_[y, cy], c["Rotation"])
    n = len(x)
    grid = np.linspace(0, t[-1], 260, endpoint=False)
    pts = np.c_[np.interp(grid, t, X[:n]), np.interp(grid, t, Y[:n])]
    speed = np.interp(grid, t, tel.speed.to_numpy())
    return {"pts": pts.round(1).tolist(), "speed": speed.round().astype(int).tolist(),
            "corners": [[str(l), round(a, 1), round(b, 1)] for l, a, b in zip(c["CornerLabel"], X[n:], Y[n:])]}


def geo_track(gid: str, share_t=None, share_d=None, speed=None) -> dict:
    fs = json.load(open(RAW / "bacinger_f1-circuits" / "f1-circuits.geojson"))["features"]
    co = np.array(next(f for f in fs if f["properties"]["id"] == gid)["geometry"]["coordinates"], float)
    x, y = co[:, 0] * math.cos(math.radians(co[:, 1].mean())), co[:, 1]
    d = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    g = np.linspace(0, 1, 260, endpoint=False)
    if speed is not None:
        speed = np.interp(g, share_t, speed).round().astype(int).tolist()
        g = np.interp(g, share_t, share_d)
    g = g * d[-1]
    X, Y = normalise(np.interp(g, d, x), np.interp(g, d, y))
    return {"pts": np.c_[X, Y].round(1).tolist(), "speed": speed, "corners": []}


def pass_map(gp, L, O, bins=52):
    """Where on the lap the passes happened, using the passing car's own lap clock."""
    laps = L[L.gp == gp].set_index(["drv", "lap"])
    h = np.zeros(bins, int)
    for e in O[O.gp == gp].itertuples():
        if (e.by, e.lap) in laps.index:
            r = laps.loc[(e.by, e.lap)]
            f = (e.t - r.lST) / (r.sesT - r.lST)
            if 0 <= f < 1:
                h[int(f * bins)] += 1
    return h.tolist()


def model_pack(P, prior, L) -> dict:
    w = fit_wear(L)
    return {"fight": PassModel("yh").fit(P, prior).params(), "lap": PassModel("y1").fit(P, prior).params(),
            "wear": w["pool"], "sc": sc_rate(L)["pool"], "stint": stint_plan(L)}


OUTLINE = {"Monaco Grand Prix": "mc-1929", "Hungarian Grand Prix": "hu-1986"}
MODES = {"save": 1.5e6, "even": 0.0, "attack": -2.0e6}




def energy_plan(job):
    """Where to use and win battery energy at one circuit, for the 2026 and 2027 rules."""
    gp, L, M, outline, harvest = job
    cars, tm, total = load_cars(gp, L, M, outline)
    cda = fit_drag(list(cars.values()), tm, total)
    H = L[(L.gp == gp) & (L.status == "1") & L.pin.isna() & L.pout.isna() & (L.lap > 5)]
    good = set(zip(H.drv, H.lap))
    lim = corner_limit(list(cars.values()), [np.array([(c, l) in good for l in x.lap]) for c, x in cars.items()])
    out = {"real": float(H.time.median())}
    for year in (2026, 2027):
        modes = {k: plan(lim, tm, cda, year, v, harvest * (1.0 if year == 2026 else 1.05)) for k, v in MODES.items()}
        out[str(year)] = {k: {"time": p["time"], "net": p["net"] / 1e6, "power": [int(round(v / 1e3)) for v in p["u"][::12]],
                              "speed": [int(round(v * 3.6)) for v in p["v"][::12]]} for k, p in modes.items()}
        out[str(year)]["perMJ"] = (modes["save"]["time"] - modes["attack"]["time"]) / ((modes["save"]["net"] - modes["attack"]["net"]) / 1e6)
    return gp, out


def race_file(gp, L, M, pit, unseen, spend, wear):
    G = L[L.gp == gp]
    info = {d["driver"]: d for d in json.load(open(season_dir(2026) / gp / "Race" / "drivers.json"))["drivers"]}
    rnd, total = int(G["round"].iloc[0]), int(M.set_index("gp").laps[gp])
    folder = next((F1DB / "2026" / "races").glob(f"{rnd:02d}-*"))
    res = yaml.safe_load(open(folder / "race-results.yml"))
    by_no = {str(r["driverNumber"]): r for r in res}
    t0 = G.lST[G.lap == 1].min()
    drivers = []
    for code, H in G.sort_values("lap").groupby("drv"):
        r, d = by_no.get(str(info[code]["dn"]), {}), info[code]
        pos = r.get("position")
        drivers.append({
            "code": code, "no": str(d["dn"]), "name": f'{d["fn"]} {d["ln"]}', "team": d["team"], "color": "#" + d["tc"],
            "grid": r.get("gridPosition"), "finish": pos if isinstance(pos, int) else None,
            "status": None if isinstance(pos, int) else str(pos), "q": float(H.q.iloc[0]),
            # one row per lap: line time, lap time, compound, tyre age, pitted this lap, track status
            "laps": [[int(l), round(s - t0, 2), None if pd.isna(t) else round(t, 3), (c or "?")[0] if isinstance(c, str) else "?",
                      0 if pd.isna(a) else int(a), int(pd.notna(p)), st, spend.get((code, int(l)))]
                     for l, s, t, c, a, p, st in zip(H.lap, H.sesT, H.time, H.compound, H.life, H.pin, H.status) if pd.notna(s)]})
    wet = bool(G.compound.isin(["INTERMEDIATE", "WET"]).mean() > 0.02)
    return {"gp": gp, "slug": slug(gp), "round": rnd, "date": M.set_index("gp").date[gp], "laps": total,
            "ref": float(G[G.status == "1"].time.median()), "wet": wet,
            "redFlag": bool(G.status.str.contains("5").any()), "pit": pit,
            # what the models could say about this track before racing there: 2025 evidence only
            "unseen": unseen, "wear": wear, "drivers": drivers}


def main():
    L, M = load_laps(2026)
    L25, _ = load_laps(2025)
    O = load_passes(2026)
    P, P25 = following_pairs(L, O), following_pairs(L25, None)
    prior = track_prior(P25)
    outlines = {g: geo_track(i)["pts"] for g, i in OUTLINE.items()}
    F, _ = lap_table(L, M, outlines)
    F = F[~F.gp.isin(BAD_TELEMETRY)].copy()
    regen = F.groupby("gp").regen.median().to_dict()
    # MJ above or below the field's usual lap, judged from this race so far
    usual = {(g, l): H.spend[H.lap <= l].median() for g, H in F.groupby("gp") for l in H.lap.unique()}
    F["spend"] = F.spend - [usual[k] for k in zip(F.gp, F.lap)]
    spend = {gp: {(d, int(l)): float(v) for d, l, v in zip(g.drv, g.lap, g.spend)} for gp, g in F.groupby("gp")}
    get = lambda c: np.array([spend.get(g, {}).get((d, int(l)), np.nan) for g, d, l in zip(P.gp, P[c], P.lap)])
    P["en"] = get("behind") - get("ahead")
    tables, pace = walk_forward(FIRST_TESTED_ROUND)
    write("pacetest.json", pace)
    print("pace", pace["score"])
    final = model_pack(P, prior, L)
    rng, wear, sc = price_ranges(P, prior), fit_wear(L), sc_rate(L)
    own = pit_loss(L)
    pits = {}
    for gp in M.gp:
        c = json.load(open(season_dir(2026) / gp / "Race" / "corners.json"))
        mine = own[(own.gp == gp) & (own.kind == "green")].loss.median()
        g = c["PitLossNormal"] or mine
        pits[gp] = {"green": g, "sc": c["PitLossSC"] or g * 0.55, "vsc": c["PitLossVSC"] or g * 0.65}

    rounds = {str(k): model_pack(P[P["round"] < k], prior, L[L["round"] < k]) for k in range(FIRST_TESTED_ROUND, len(M) + 1)}
    write("models.json", {"final": final, "rounds": rounds})

    # Next-lap and five-lap predictions on races the model had not seen
    held = {}
    for tgt in ("y1", "yh"):
        ys, ps, bs, ns, es, gs = [], [], [], [], [], []
        D = P[(P.gap <= MAX_GAP[tgt]) & P[tgt].notna()]
        for k in range(FIRST_TESTED_ROUND, len(M) + 1):
            tr, te = D[D["round"] < k], D[D["round"] == k]
            ys += te[tgt].tolist()
            gs += te.gp.tolist()
            ps += PassModel(tgt).fit(tr, prior).predict(te).tolist()
            ns += PassModel(tgt, ("off", "soft")).fit(tr, prior).predict(te).tolist()
            es += PassModel(tgt, ("en",)).fit(tr, prior).predict(te).tolist()
            bs += [tr[tgt].mean()] * len(te)
        y, p, b, n, e = map(np.array, (ys, ps, bs, ns, es))
        ll = lambda q: float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
        cal = []
        for lo in np.arange(0, 1, 0.1):
            m = (p >= lo) & (p < lo + 0.1)
            if m.sum() >= 20:
                cal.append({"said": p[m].mean(), "was": y[m].mean(), "n": int(m.sum())})
        pos, neg = p[y == 1], p[y == 0]
        auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
        per = pd.DataFrame({"gp": gs, "y": y, "p": p}).groupby("gp", sort=False).agg(said=("p", "mean"), was=("y", "mean"), n=("y", "size"))
        held[tgt] = {"n": len(y), "logloss": ll(p), "base": ll(b), "noTyres": ll(n), "noBattery": ll(e), "auc": auc, "calibration": cal,
                     "races": [{"gp": g, **r} for g, r in per.to_dict("index").items()]}
    write("passtest.json", held)
    print({k: {a: b for a, b in v.items() if a not in ("calibration", "races")} for k, v in held.items()})

    # What the raw data says, before any model
    near = P[(P.gap <= 1.5)]
    bands = [(-60, -8, "8+ laps older"), (-8, -2, "3 to 8 older"), (-2, 2.5, "About equal"), (2.5, 8, "3 to 8 fresher"), (8, 15, "8 to 15 fresher"), (15, 80, "15+ fresher")]
    raw = [{"label": t, "rate": near[(near.off > a) & (near.off <= b)].y1.mean(), "n": int(((near.off > a) & (near.off <= b)).sum())} for a, b, t in bands]

    season, tracks = [], {}
    for folder in sorted((F1DB / "2027" / "races").iterdir()):
        r = yaml.safe_load(open(folder / "race.yml"))
        key = folder.name[3:]
        g26, g25, place, geo = CAL[key]
        gp = f"{g26} Grand Prix" if g26 else None
        tr = telemetry_track(gp) if gp else geo_track(geo)
        tr["passes"] = pass_map(gp, L, O) if gp else None
        tracks[key] = tr
        row = {"key": key, "round": r["round"], "date": LOCAL_DATE.get(key, str(r["date"])), "sprint": bool(r.get("sprintRaceDate")), "place": place,
               "name": r["officialName"].replace("Formula 1 ", ""), "km": r["courseLength"], "turns": r["turns"], "laps": r["laps"],
               "race": slug(gp) if gp else None}
        if gp:
            pr = near[near.gp == gp]
            w = wear["track"][gp]
            row |= {"evidence": "2026", "price": price(final["fight"], gp), "range": rng[gp], "trackEffect": final["fight"]["track"][gp],
                    "fights": int(P[(P.gp == gp) & (P.gap <= 1.5) & P.yh.notna()].groupby(["ahead", "behind"]).ngroups),
                    "passes": int((O.gp == gp).sum()), "pit": pits[gp], "sc": {"rate": sc["track"][gp], "seen": sc["seen"][gp]},
                    "wearSec": float(np.mean([w[f"wear_{c}"] for c in DRY]) / 1000 * L[(L.gp == gp) & (L.status == "1")].time.median())}
        elif g25:
            eff = final["fight"]["prior"] * prior[f"{g25} Grand Prix"]
            row |= {"evidence": "2025", "price": price({**final["fight"], "track": {"x": eff}}, "x"), "trackEffect": eff}
        else:
            row |= {"evidence": "none"}
        season.append(row)
    for gp in M.gp:  # replay maps, including circuits that left the calendar
        if slug(gp) not in {r["race"] for r in season}:
            tracks["race:" + slug(gp)] = telemetry_track(gp) | {"passes": pass_map(gp, L, O)}
    close = P[P.gap.between(0.4, 1.2) & P.y1.notna() & P.en.notna()]
    setup = [{"label": t, "rate": close[(close.en > a) & (close.en <= b)].y1.mean(), "n": int(((close.en > a) & (close.en <= b)).sum())}
             for a, b, t in ((-20, -0.3, "Used less"), (-0.3, 0.3, "Used the same"), (0.3, 1.0, "0.3 to 1 MJ more"), (1.0, 20, "Over 1 MJ more"))]
    write("season.json", {"setup": setup, "generated": M.date.iloc[-1], "races": season, "rawOffset": raw,
                          "totals": {"races": len(M), "passes": len(O), "laps": len(L), "fights": int(P[(P.gap <= 1.5)].groupby(["gp", "ahead", "behind"]).ngroups)}})
    write("tracks.json", tracks)
    index = []
    for gp in M.gp:
        k = str(int(M.set_index("gp")["round"][gp]))
        pack = rounds.get(k, final)
        rf = race_file(gp, L, M, pits[gp], {t: pack[t]["prior"] * prior_for(gp, prior) for t in ("fight", "lap")}, spend.get(gp, {}), tables.get(k, final["wear"]))
        write(f"races/{rf['slug']}.json", rf)
        index.append({k: rf[k] for k in ("gp", "slug", "round", "date", "laps", "wet", "redFlag")})
    write("races.json", index)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        write("energy.json", {slug(g): v for g, v in ex.map(energy_plan, [(g, L[L.gp == g], M, outlines.get(g), regen[g] * 1e6) for g in M.gp if g in regen])})


if __name__ == "__main__":
    main()
