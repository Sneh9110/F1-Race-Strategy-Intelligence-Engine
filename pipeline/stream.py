"""Pack a race's car telemetry and virtual sensors into a small file the app can play at race speed.

Per driver and 0.4 s step, 12 bytes: speed km/h (2), throttle % with the top bit for brake (1), gear (1),
share of the lap in 1/65535ths (2), battery charge 0-250 (1), battery power in 5 kW steps, signed (1),
carcass temperature of each tyre in C (4).  A gear of 255 means no data at that moment.
"""
from __future__ import annotations
import base64, gzip, json, sys
from datetime import datetime
import numpy as np
import pandas as pd
from data import load_laps, season_dir
from export import OUT, OUTLINE, clean, geo_track, slug
from twin import lap_table, load_cars, sense

RACES = ["Abu Dhabi Grand Prix", "Belgian Grand Prix", "Singapore Grand Prix"]
STEP = 0.4
PIECE = 600  # steps in one file: four minutes
CELL = np.dtype([("speed", "<u2"), ("pedal", "u1"), ("gear", "u1"), ("share", "<u2"), ("soc", "u1"), ("kw", "i1"), ("tyre", "u1", 4)])


def seconds(iso: str) -> float:
    return datetime.fromisoformat(iso[:26]).timestamp()


def pack(gp: str, L: pd.DataFrame, M: pd.DataFrame, prior) -> None:
    G, folder = L[(L.gp == gp) & L.sesT.notna()], season_dir(2026) / gp / "Race"
    t0 = G.lST[G.lap == 1].min()
    end = float(G.sesT.max() - t0) + 5
    n = int(end / STEP) + 1
    cars, tm, total = load_cars(gp, L, M, geo_track(OUTLINE[gp])["pts"] if gp in OUTLINE else None)
    sense(cars, tm, total, prior)
    codes = sorted(G.drv.unique())
    out = np.zeros((len(codes), n), CELL)
    out["gear"] = 255
    for i, code in enumerate(codes):
        x = cars.get(code)
        if x is None:
            continue
        k = np.round(x.t / STEP).astype(int).to_numpy()
        pick = np.unique(k, return_index=True)[1]
        pick = pick[(k[pick] >= 0) & (k[pick] < n)]
        k, x = k[pick], x.iloc[pick]
        out["speed"][i, k] = x.v.round()
        out["pedal"][i, k] = x.thr.round().astype(int) | x.brk.astype(int) * 128
        out["gear"][i, k] = x.gear.clip(0, 8)
        out["share"][i, k] = (x.s * 65535).astype(int)
        out["soc"][i, k] = (x.soc.fillna(0.5) * 250).round()
        out["kw"][i, k] = ((x.spend - x.regen) / 0.2 / 5e3).fillna(0).clip(-120, 120).round()
        for j, w in enumerate(("fl", "fr", "rl", "rr")):
            out["tyre"][i, k, j] = x[f"b_{w}"].fillna(100).clip(0, 250).round()
    info = json.load(open(folder / "session_info.json"))
    st, rc, wx = info["track_status"], json.load(open(folder / "rcm.json")), json.load(open(folder / "weather.json"))
    zero = seconds(info["t0_date"]) + t0
    skip = ("BLUE FLAG", "TIMED ", "TRACK LIMITS", "DELETED", "CLEAR IN", "NOTED", "REVIEWED NO")
    msgs = [[seconds(t) - zero, m] for t, m in zip(rc["time"], rc["msg"]) if not any(s in m for s in skip)]
    weather = [[t - t0, a, r, h, w, int(str(p) == "True")] for t, a, r, h, w, p in zip(*(wx[c] for c in ("wT", "wAT", "wTT", "wH", "wWS", "wR"))) if -120 < t - t0 < end]
    meta = {"step": STEP, "count": n, "piece": PIECE, "codes": codes, "weather": weather,
            "status": [[t - t0, s] for t, s in zip(st["Time"], st["Status"])], "messages": [m for m in msgs if -60 < m[0] < end + 120]}
    (OUT / "live").mkdir(parents=True, exist_ok=True)
    (OUT / "live" / f"{slug(gp)}.json").write_text(json.dumps(clean(meta), separators=(",", ":")))
    raw = np.frombuffer(out.tobytes(), np.uint8).reshape(len(codes), n, -1)
    folder_out = OUT / "live" / slug(gp)
    folder_out.mkdir(exist_ok=True)
    for i, k in enumerate(range(0, n, PIECE)):  # small pieces, so a slow connection can start on the first one
        part = raw[:, k:k + PIECE]
        step = part.copy()
        step[:, 1:] = part[:, 1:] - part[:, :-1]  # wraps at 256; the site adds the steps back up
        packed = gzip.compress(step.transpose(2, 0, 1).tobytes(), 9, mtime=0)
        (folder_out / f"{i}.json").write_text(json.dumps(base64.b64encode(packed).decode()))
    print(gp, out.nbytes // 1024, "KB,", f"{(out['gear'] != 255).mean():.0%} covered")


if __name__ == "__main__":
    laps, meta = load_laps(2026)
    before = lap_table(laps, meta, {g: geo_track(i)["pts"] for g, i in OUTLINE.items()})[1]
    for g in sys.argv[1:] or RACES:
        pack(g, laps, meta, before[g])
