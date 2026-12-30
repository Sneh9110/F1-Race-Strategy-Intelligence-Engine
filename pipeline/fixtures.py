"""Write model predictions that the TypeScript engine must reproduce exactly."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import following_pairs, load_laps, load_passes
from passing import PassModel, price, track_prior

if __name__ == "__main__":
    L, _ = load_laps(2026)
    P, P25 = following_pairs(L, load_passes(2026)), following_pairs(load_laps(2025)[0], None)
    prior = track_prior(P25)
    P["en"] = np.random.default_rng(1).normal(0, 1, len(P))  # any values will do: this checks the formula, not the fit
    out = []
    for t in ("yh", "y1"):
        m = PassModel(t).fit(P, prior)
        par = m.params()
        d = P[P.gap <= 1.5].sample(60, random_state=3)
        for r, p in zip(d.itertuples(), m.predict(d)):
            out.append({"params": {k: v for k, v in par.items() if k != "track"}, "track": par["track"][r.gp], "offset": float(r.off),
                        "softer": int(r.soft), "pace": float(r.dq), "gap": float(r.gap), "energy": float(r.en), "p": float(p)})
    published = json.loads(Path(__file__).resolve().parents[1].joinpath("web/public/data/models.json").read_text())["final"]["fight"]
    monaco = price(published, "Monaco Grand Prix")
    Path(__file__).resolve().parents[1].joinpath("web/test/fixtures.json").write_text(json.dumps({"cases": out, "monaco": monaco}))
