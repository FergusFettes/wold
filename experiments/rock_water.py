"""A water table by rock: memory from the timing of the wells' months, yield from the size of their swing (rock_water.yaml). Build wells only.

uv run --with scipy python experiments/rock_water.py RIVERS OUT      RIVERS wights' network of Britain, britain.npz; OUT an npz for rock_water_place.py"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from c2_4_water_table import summary  # noqa: E402

from wold.engine import Engine, Places, Record, Weather  # noqa: E402

DATA = Path(__file__).parents[1] / "checks" / "data"
KINDS = {"chalk": ["chalk"], "limestone": ["limestone"], "sandstone": ["sandstone", "conglomerate_breccia"], "young sands": ["unconsolidated_tertiary"],
         "clay rocks": ["mudstone_shale", "siltstone_heterolithic", "coal_bearing", "evaporite_bearing"]}
PUBLISHED = {"chalk": 0.015, "limestone": 0.02, "sandstone": 0.12}  # Allen et al. 1997, WD/97/34: middles of 0.01 to 0.03, 0.01 to 0.05 and 0.1 to 0.15
MEMORY = np.array([10, 20, 30, 45, 60, 90, 120, 180, 250, 350, 500, 700, 1000.0])
MONTH = 365.25 / 12


def recharge(d) -> np.ndarray:
    """What the soil passes down less what is drawn back up, mm over the place, (wells, months)."""
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"])
    w = d["weather"]
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    out = []
    for y in range(len(r.years)):
        m = e.year(weather.year(y), keep=True)["months"]
        out.append(((m["recharge"] - m["risen"])[0] * d["area"][..., None]).sum(1))
    return np.concatenate(out, -1)


def store(r, days) -> np.ndarray:
    """mm held over the stream, from two passes, the first to settle."""
    k, s = np.exp(-MONTH / days), r.mean(-1) * days / MONTH
    out = np.empty_like(r)
    for i in range(r.shape[-1]):
        s = s * k + r[:, i] * days / MONTH * (1 - k)
        out[:, i] = s
    return out


def pumped(level) -> np.ndarray:
    """Likely pumped or otherwise not free, by the record's shape alone."""
    year = np.nanmean(level - np.nanmean(level, -1, keepdims=True), 1)
    late = np.isin(np.nanargmax(np.where(np.isnan(year), -np.inf, year), 1), [6, 7, 8, 9, 10])
    each = np.nanmean(level, -1)
    t = np.arange(each.shape[1])
    drift = np.array([abs(np.polyfit(t[~np.isnan(v)], v[~np.isnan(v)], 1)[0]) * np.ptp(t[~np.isnan(v)]) for v in each])
    return late | (drift > 2 * summary(level)[2])


def main():
    warnings.simplefilter("ignore")
    at = {r["id"]: r for r in csv.DictReader(open(DATA / "wells.csv"))}
    d = dict(np.load(DATA / "wells.npz"))
    on = np.array([at[i]["part"] == "build" for i in d["id"]])
    d = {k: v if k in ("habitats", "years") or k.startswith("year_") else v[on] for k, v in d.items()}
    level, rock = d["level"].astype(float), d["rock"].astype(str)
    full = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    kind = np.array([next((k for k, v in KINDS.items() if r in v), "other") for r in rock])
    kind = np.array([k if (kind == k).sum() >= 15 else "other" for k in kind])
    out = pumped(full)
    print(f"{len(level)} build wells, {out.sum()} likely pumped or drifting")

    n = np.load(sys.argv[1])
    col, row = n["cell"] % 13200, n["cell"] // 13200
    away, near = cKDTree(np.c_[col * 50.0 + 25, 1_230_000 - row * 50.0 - 25]).query([[float(at[i]["x"]), float(at[i]["y"])] for i in d["id"]])
    over = np.maximum(datum - n["z"][near], 0)
    square = np.maximum(datum - (d["cell_height"] - (d["area"] * d["height"]).sum(1)), 0)
    depth = datum - np.nanmean(full, (1, 2))
    print(f"well over its stream, middle: by its own pixel {np.median(over):.1f} m, by its square {np.median(square):.1f}; stream {np.median(away):.0f} m away")

    r = recharge(d)
    first = 12  # a year to settle
    seen, swing = full.reshape(len(level), -1), summary(level)[2]
    follow, size = np.empty((len(MEMORY), len(level))), np.empty((len(MEMORY), len(level)))
    for i, days in enumerate(MEMORY):
        s = np.where(np.isnan(seen), np.nan, store(r, days)[:, first:])
        a, b = s - np.nanmean(s, 1, keepdims=True), seen - np.nanmean(seen, 1, keepdims=True)
        follow[i] = np.nansum(a * b, 1) / np.sqrt(np.nansum(a**2, 1) * np.nansum(b**2, 1))
        size[i] = summary(s.reshape(level.shape))[2] / 1000
    now = list(MEMORY).index(45)
    np.savez(sys.argv[2], follow=follow, size=size, swing=swing, kind=kind, out=out, over=over, square=square, depth=depth)
    print(f"\n{'rock':12s} wells  days  follows (at 45)   yield: fitted, published   within 1.5   (spread of single wells' yields, 10 to 90 %)")
    made = np.empty(len(level))
    for k in np.unique(kind):
        q, use = kind == k, (kind == k) & ~out
        i = int(np.argmax(np.median(follow[:, use], 1)))
        each = size[i, use] / swing[use]
        y = float(np.median(each))
        made[q] = size[i, q] / y
        ok = np.abs(np.log(made[use] / swing[use])) < np.log(1.5)
        print(f"{k:12s} {use.sum():4d}  {MEMORY[i]:4.0f}   {np.median(follow[i, use]):.2f} ({np.median(follow[now, use]):.2f})        {y:.3f}  {PUBLISHED.get(k, np.nan):.3f}            {ok.mean():.0%}        {np.quantile(each, 0.1):.3f} to {np.quantile(each, 0.9):.3f}")
    for name, use in (("all", np.ones(len(level), bool)), ("free", ~out), ("free, deep", ~out & (depth >= 3))):
        print(f"swing within 1.5, {name}: {np.mean(np.abs(np.log(made[use] / swing[use])) < np.log(1.5)):.0%} of {use.sum()}; one number {np.mean(np.abs(np.log(np.median(swing[use]) / swing[use])) < np.log(1.5)):.0%}")
    low = depth < 3
    for name, h in (("own pixel", over), ("square", square)):
        print(f"shallow wells, height over stream less depth, {name}: middle {np.median((h - depth)[low]):.2f} m; size of it {np.median(np.abs(h - depth)[low]):.2f} m")


if __name__ == "__main__":
    main()
