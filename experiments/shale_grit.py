"""Could the ground under old Welsh shale let down 4 mm a day and that under Millstone Grit 2, by what rivers carry days after rain? (shale_grit.yaml). MAIN is wold's main checkout.

uv run python experiments/shale_grit.py live          made-up rivers: over how much of a basin 4 may lie, under the most that round seven allowed
uv run python experiments/shale_grit.py count MAIN    basins on each rock, matched; reads no flow
uv run python experiments/shale_grit.py power         what 4 against 2 would show, and the odds of seeing it"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from leak_low_flows import LEAST, SHUT, TOWN, read

DAYS = ("day 3", "day 5", "day 7", "day 10")
MOST, MIDDLE = (3.75, 2.85, 2.46, 1.97), (2.98, 2.23, 1.88, 1.47)  # old hard rock, 19 basins, mm a day; seventh round of leak_outsider.yaml
SPREAD = (0.65, 0.63, 0.66, 0.55)  # between its basins, a tenth to nine tenths over 2.56
ROOMS, WAITS, RAINS = (15, 25, 40, 80), (0, 2, 5, 10, 20, 45), {"rain to spare as mapped": 1330, "flow as gauged": 1625}
ROCK = {"old shale": 21, "Millstone Grit": 18}
RULES = {"first": {"rock": 0.5, "spare": 700.0, "lake": 0.01, "natural": True}, "widened": {"rock": 0.4, "spare": 500.0, "lake": 0.003, "natural": False}}
NEAR = {"spare, mm": 300.0, "slope, degrees": 3.0, "height, m": 120.0, "peat": 0.10}
YEARS, SETS = 20, 8


def air(spare, seed):
    month = np.arange("1990-01-01", f"{1990 + YEARS}-01-01", dtype="datetime64[D]").astype("datetime64[M]").astype(int) % 12 + 1
    rng, swing, wet, p = np.random.default_rng(seed), np.cos(2 * np.pi * (month - 1) / 12), False, np.zeros(len(month))
    for d in range(len(p)):
        wet = rng.random() < (0.78 + 0.05 * swing[d] if wet else 0.33 + 0.07 * swing[d])
        p[d] = rng.gamma(0.75, 11.0 * (1 + 0.3 * swing[d])) if wet else 0
    dry = 1.5 - 1.2 * swing
    return month, p * (spare / 365.25 + dry.mean()) / p.mean(), dry


def river(p, dry, room, leak, slow):
    """leak_low_flows.py's made-up river: what the layer cannot hold runs off in 1 and 8 days, two thirds and a third; the leak comes out in `slow` days."""
    s, a, b, c, q = room, 0.0, 0.0, 0.0, np.zeros(len(p))
    fast, mid, late = 1 - np.exp(-1), 1 - np.exp(-1 / 8), 1 - np.exp(-1 / slow) if slow else 1.0
    for d in range(len(p)):
        s = max(s + p[d] - dry[d], 0)
        gone = min(s, leak)
        s -= gone
        over, s = max(s - room, 0), min(s, room)
        a, b, c = a + over * 2 / 3, b + over / 3, c + gone
        x, y, z = a * fast, b * mid, c * late
        a, b, c, q[d] = a - x, b - y, c - z, x + y + z
    return q


def days(q, month):
    return np.array(read(q[365:], month[365:])[:4])


def live():
    shares = np.round(np.arange(0, 1.01, 0.05), 2)
    for name, spare in RAINS.items():
        skies = [air(spare, s) for s in range(SETS)]
        print(f"{name}, {spare} mm a year. Days 3, 5, 7, 10 with one leak under the whole basin, then the most of a basin that may leak 4 where the rest leaks 0.5, under {MOST}")
        for room in ROOMS:
            for slow in WAITS:
                four, rest = ([river(p, e, room, x, slow) for _, p, e in skies] for x in (4.0, 0.5))
                mean = lambda f, four=four, rest=rest: np.mean([days(f * a + (1 - f) * b, m) for a, b, (m, _, _) in zip(four, rest, skies, strict=True)], 0)  # noqa: E731
                ok = [f for f in shares if (mean(f) <= MOST).all()]
                print(f"  layer {room} mm, wait {slow} days: 0.5 {mean(0).round(2).tolist()}; 4 {mean(1).round(2).tolist()}; 4 may lie under {100 * max(ok, default=0):.0f} %" + ("" if ok else ", and 0.5 alone is over"))


def basins(main, rule):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    main = Path(main)
    notes = json.loads((main / "data/raw/nrfa/notes_build.json").read_text())
    area = {r["id"]: float(r["area_km2"]) for r in csv.DictReader(open(main / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    f = fetch(BRITAIN, "open", str(main / "out/gb-a1ade48-coast/natural")).fields
    with np.load(main / "out/rivers/basins.npz") as z:
        ids, km, pr, pet, tas = z["id"].astype(int).astype(str), z["km2"], z["pr"], z["pet"], z["tas"]
    key = lambda t, p: np.ascontiguousarray(np.concatenate([t, p], 1).astype("f4").round(3) + 0.0).view("V96").ravel()  # noqa: E731
    first = {v.tobytes(): i for i, v in enumerate(key(f["tas"].reshape(-1, 12), f["pr"].reshape(-1, 12)))}
    at = np.array([first.get(v.tobytes(), -1) for v in key(tas, pr)])
    at[~np.isfinite(pr).all(1)] = -1
    east, north, shut = at % 660 + 0.5, 1229.5 - at // 660, np.zeros(len(at), bool)
    for a, b, lo, hi in SHUT.values():
        shut |= (at >= 0) & (east >= a) & (east <= b) & (north >= lo) & (north <= hi)
    of = lambda name: np.where(at >= 0, f[name].reshape(-1)[at], np.nan)  # noqa: E731
    rock, drift, lake, dam, high, steep = (of(k) for k in ("rock_unit", "drift_unit", "open_water_fraction", "dammed_lake", "elevation", "slope"))
    rows = []
    for g, w in zip(ids, km, strict=True):
        if g not in notes or g not in area:
            continue
        w, n = np.where(at >= 0, w, 0) / max(w.sum(), 1e-9), notes[g]
        placed = w.sum()
        w = w / max(placed, 1e-9)
        mean = lambda v, w=w: np.nansum(w * v)  # noqa: E731
        spare = mean((np.nan_to_num(pr) - np.nan_to_num(pet)).sum(1))
        natural = n["factors-affecting-runoff"] == "N" or n["benchmark"]
        if (shut & (w > 0)).any() or spare <= rule["spare"] or (rule["natural"] and not natural) or mean(lake) > rule["lake"] or (n["lcm2015-built-up-areas"] or 0) > TOWN or area[g] < LEAST or placed < 0.9:
            continue
        for j, unit in enumerate(ROCK.values()):
            if mean(rock == unit) > rule["rock"]:
                rows.append((j, int(g), spare, np.degrees(np.arctan(mean(steep))), mean(high), mean(drift == 6), mean(np.isin(drift, (1, 14))), mean(np.nan_to_num(dam) > 0), mean(lake)))
    return np.array(rows).reshape(-1, 9)


def count(main):
    from scipy.optimize import linear_sum_assignment

    for name, rule in RULES.items():
        r = basins(main, rule)
        a, b = (r[r[:, 0] == j] for j in (0, 1))
        print(f"{name} rule {rule}: " + ", ".join(f"{k} {len(v)} basins in {len(np.unique(v[:, 1] // 1000))} river areas" for k, v in zip(ROCK, (a, b), strict=True)))
        for k, v in zip(ROCK, (a, b), strict=True):
            if len(v) >= 10:
                print(f"  {k}, means: " + ", ".join(f"{s} {x:.2f}" for s, x in zip((*NEAR, "till", "with a dam", "open water"), v[:, 2:].mean(0), strict=True)))
        fits = (np.abs(a[:, None, 2:6] - b[None, :, 2:6]) <= list(NEAR.values())).all(-1)
        pairs = int(fits[linear_sum_assignment(~fits)].sum()) if fits.size else 0
        print(f"  pairs alike in {', '.join(f'{k} within {v:g}' for k, v in NEAR.items())}: {pairs}")
        if min(len(a), len(b)) >= 8 and pairs >= 8:
            print("  enough")
            return
    print("under 8 by both rules: the gauges cannot tell")


def power():
    from scipy.stats import norm

    skies = [air(1330, s) for s in range(SETS)]
    for room in (25, 40):
        for slow in WAITS:
            four, two, rest = ([river(p, e, room, x, slow) for _, p, e in skies] for x in (4.0, 2.0, 0.5))
            for f in (1.0, 0.5, 0.3):
                gap = np.mean([days(f * a + (1 - f) * c, m) - days(f * b + (1 - f) * c, m) for a, b, c, (m, _, _) in zip(four, two, rest, skies, strict=True)], 0)
                odds = {n: [round(float(100 * norm.cdf(x / (s * np.sqrt(2 / n)) - 1.645))) for x, s in zip(gap, SPREAD, strict=True)] for n in (5, 8, 19)}
                print(f"  layer {room} mm, wait {slow}, leak under {100 * f:.0f} % of the basin: 4 less 2 on days 3, 5, 7, 10 {gap.round(2).tolist()}; odds of seeing it, %, with basins of each kind: {odds}")


if __name__ == "__main__":
    {"live": live, "count": count, "power": power}[sys.argv[1]](*sys.argv[2:])
