"""Where on the lap is battery power worth most? A lap simulator plus a greedy energy planner."""
from __future__ import annotations
import numpy as np
from numba import njit
from twin import CAR, CR, EFF, FUEL, G, RHO

N = 1200
RULES = {2026: dict(ice=400e3, motor=350e3, regen=350e3, taper=1800.0), 2027: dict(ice=420e3, motor=300e3, regen=375e3, taper=1800.0)}
LEVELS = 9


@njit(cache=True)
def lap(limit, slope, kappa, u, ice, regen, taper, motor, cda, step, mass):
    """Speed trace for one lap given electric power u (W) at every node. Returns time, v, energy spent, energy won."""
    n = len(limit)
    v = np.empty(n)
    cur = limit.min() + 5
    for turn in range(2):  # the first turn only sets the flying-start speed
        for i in range(n):
            kmh = cur * 3.6
            cap = min(motor, max(0.0, (taper - 5 * kmh if kmh < 340 else 6900 - 20 * kmh) * 1e3))
            p = ice + min(u[i], cap)
            drag = 0.5 * RHO * cda * cur * cur
            grip = 1.15 * G + 0.0022 * cur * cur
            lat = cur * cur * abs(kappa[i])
            room = 1.0 if limit[i] > 119 else max(0.15, 1 - (lat / (3.0 * G + 0.0035 * cur * cur)) ** 2) ** 0.5
            a = min(p * EFF / max(cur, 12.0) / mass, grip * room) - drag / mass - CR * G - G * slope[i]
            cur = max(8.0, (max(1.0, cur * cur + 2 * a * step)) ** 0.5)
            cur = min(cur, limit[i])
            v[i] = cur
    won = 0.0
    for turn in range(2):
        nxt = v[0]
        for i in range(n - 1, -1, -1):
            a = 13.0 + 0.0058 * nxt * nxt
            v[i] = min(v[i], (nxt * nxt + 2 * a * step) ** 0.5)
            nxt = v[i]
    t = spent = 0.0
    for i in range(n):
        w = v[(i + 1) % n]
        dt = 2 * step / (v[i] + w)
        t += dt
        slowing = (v[i] - w) / dt
        if slowing > 4.0:
            won += min(regen, 0.8 * mass * slowing * v[i]) * dt
        elif u[i] > 0:
            kmh = v[i] * 3.6
            spent += min(u[i], min(motor, max(0.0, (taper - 5 * kmh if kmh < 340 else 6900 - 20 * kmh) * 1e3))) * dt
        else:
            won += -u[i] * dt
    return t, v, spent, won


def corner_limit(cars, status_ok) -> np.ndarray:
    """Speed the field really carries where it is not flat out."""
    s, v, thr = (np.concatenate([x[c].to_numpy()[k] for x, k in zip(cars, status_ok)]) for c in ("s", "ms", "thr"))
    n = np.minimum((s * N).astype(int), N - 1)
    order = np.argsort(n)
    cut = np.searchsorted(n[order], np.arange(N + 1))
    lim = np.full(N, 120.0)
    flat = np.zeros(N)
    for i in range(N):
        k = order[cut[i]:cut[i + 1]]
        if len(k) < 8:
            lim[i] = lim[i - 1]
            flat[i] = flat[i - 1]
            continue
        flat[i] = np.mean(thr[k] > 96)
        if flat[i] < 0.5:
            lim[i] = np.percentile(v[k], 75)
    return lim


def plan(limit, tm, cda, year, target, harvest, total_mass=CAR + FUEL / 2, chunk=12):
    """Buy electric power where a megajoule saves the most time until the battery ends the lap at `target` J.

    `harvest` is what the field really recovered per lap at this race, so the plan cannot charge for free in corners.
    """
    r = RULES[year]
    step = tm["length"] / N
    arg = dict(ice=r["ice"], regen=r["regen"], taper=r["taper"], motor=r["motor"], cda=cda, step=step, mass=total_mass)
    run = lambda u: lap(limit, tm["slope"], tm["kappa"], u, **arg)
    lo, hi = -r["regen"], r["motor"]
    grid = np.linspace(lo, hi, LEVELS)
    m = N // chunk
    level = np.zeros(m, int)
    u = np.repeat(grid[level], chunk).astype(float)
    t, v, spent, won = run(u)
    # power only matters where the car is accelerating or at speed under throttle
    while True:
        net = min(won, harvest) - spent
        if net <= target:
            break
        best, pick = 0.0, None
        for c in range(m):
            if level[c] == LEVELS - 1:
                continue
            q = u.copy(); q[c * chunk:(c + 1) * chunk] = grid[level[c] + 1]
            t2, _, s2, w2 = run(q)
            cost = (min(won, harvest) - spent) - (min(w2, harvest) - s2)
            gain = t - t2
            rate = gain / max(cost, 2e3)
            if gain > 1e-5 and rate > best:
                best, pick = rate, (c, q)
        if pick is None:
            break
        level[pick[0]] += 1
        u = pick[1]
        t, v, spent, won = run(u)
    return {"time": t, "u": u, "v": v, "spent": spent, "won": won, "net": min(won, harvest) - spent}
