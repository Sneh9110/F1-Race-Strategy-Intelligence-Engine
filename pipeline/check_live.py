"""Cut a race off part way and confirm every earlier sensor reading stays the same: no later lap is used."""
import numpy as np
from data import load_laps
from export import OUTLINE, geo_track
from twin import lap_table, load_cars, sense

COLS = ["spend", "regen", "soc", "b_fl", "b_rr"]

if __name__ == "__main__":
    L, M = load_laps(2026)
    before = lap_table(L, M, {g: geo_track(i)["pts"] for g, i in OUTLINE.items()})[1]
    for gp in ("Belgian Grand Prix", "Singapore Grand Prix"):
        whole, tm, total = load_cars(gp, L, M)
        ends = min(x.t[x.lap <= 15].max() for x in whole.values() if (x.lap > 15).any())
        part = {c: x[x.t <= ends].copy() for c, x in whole.items()}
        sense(whole, tm, total, before[gp]); sense(part, tm, total, before[gp])
        worst = 0.0
        for c, x in part.items():
            x = x[x.t < ends - 2]  # smoothing looks about half a second ahead
            y = whole[c].loc[x.index]
            worst = max(worst, float(np.nanmax(np.abs(x[COLS].to_numpy(float) - y[COLS].to_numpy(float)))))
        print(gp, "largest change before the cut:", worst)
        assert worst < 1e-6
