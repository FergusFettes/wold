"""wold's own peat held over its age beside dated cores abroad, by warmth (leak_rivals.yaml, sixth round, second part). No bog of Britain is read.

uv run python experiments/leak_rivals_cores.py CORES.csv     CORES: the librarian's peat-gain-warmth-1.csv, the build half"""

import csv
import sys
from unittest.mock import patch

import numpy as np

from wold.history import peat

WATER, AGES, TIDY = (0.02, 0.05, 0.10, 0.20), (3000, 8000, 11000), 7.0
KM, COAST = 50, 10.0
MADE, WARMTH = peat.made, peat.warmth
BINS = ((-20, -3), (-3, 1), (1, 4), (4, 7), (7, 12))


def moss(t):
    """Yu & Campbell 1998: moss growth 187 + 17.2 T g/m2 a year; here its shape alone, wold's level kept at 7 degrees."""
    return MADE(TIDY) * np.maximum(187 + 17.2 * t, 0) / (187 + 17.2 * TIDY)


def gain(mean, top, water, age=8000, plant=False, growth=None, rot=None, burial=False):
    """Organic matter held over its age, g/m2 a year."""
    mean, top = np.atleast_1d(np.asarray(mean, float)), np.atleast_1d(np.asarray(top, float))
    months = mean[:, None] + (top - mean)[:, None] * np.sin(2 * np.pi * (np.arange(12) - 3) / 12)
    made = growth or MADE
    with patch.object(peat, "made", made), patch.object(peat, "warmth", rot or WARMTH):
        if burial:  # buried as fast as at 7 degrees, whatever is made
            with patch.object(peat, "made", lambda t: np.full_like(np.asarray(t, float), MADE(TIDY))):
                deep = peat.thicken(np.zeros(len(mean)), np.full((1, len(mean)), water), mean, age)
            return deep * made(mean) / MADE(TIDY) * peat.DENSITY * 1000 / age
        deep = peat.thicken(np.zeros(len(mean)), np.full((1, len(mean)), water), mean, age, months=months if plant else None)
    return deep * peat.DENSITY * 1000 / age


def read(path):
    rows = [q for q in csv.DictReader(open(path)) if q["gain_g_m2_yr_whole"]]
    sound = [q for q in rows if not any(w in q["doubts"].lower() for w in ("dense", "young", "old"))]
    print(f"{len(rows)} cores, {len(sound)} sound; doubts:", sorted({q["doubts"] for q in rows}))
    v = {k: np.array([float(q[k]) for q in sound]) for k in ("lat", "lon", "gain_g_m2_yr_whole", "gain_g_m2_yr_last_1000", "mean_temp_C", "warmest_month_C") if all(q[k] for q in sound)}
    x, y = v["lon"] * 111.2 * np.cos(np.radians(v["lat"])), v["lat"] * 111.2
    site = -np.ones(len(sound), int)
    for n in range(len(sound)):
        near = np.flatnonzero((site >= 0) & (np.hypot(x - x[n], y - y[n]) < KM))
        site[n] = site[near[0]] if len(near) else site.max() + 1
    mid = lambda a: np.array([np.median(a[site == k]) for k in range(site.max() + 1)])  # noqa: E731
    first = [int(np.flatnonzero(site == k)[0]) for k in range(site.max() + 1)]
    word = lambda k: np.array([sound[n][k].strip().lower() for n in first])  # noqa: E731
    return {"mean": mid(v["mean_temp_C"]), "top": mid(v["warmest_month_C"]), "gain": mid(v["gain_g_m2_yr_whole"]), "kind": word("kind"), "land": word("country"), "frozen": word("frozen_ground_likely") == "yes"}


def slope(t, y, on=None):
    on = (y > 0) if on is None else on & (y > 0)
    return 100 * np.expm1(np.polyfit(t[on], np.log(y[on]), 1)[0])


def told(t, y, on, rng):
    i = np.flatnonzero(on)
    if len(i) < 6:
        return f"{len(i)} sites, too few"
    got = [slope(t[j], y[j]) for j in (rng.choice(i, len(i)) for _ in range(1000)) if np.ptp(t[j]) > 0]
    return "{:+.1f} % a degree ({:+.1f} to {:+.1f}), {} sites".format(slope(t, y, on), *np.quantile(got, (0.05, 0.95)), len(i))


def main(path):
    c, rng = read(path), np.random.default_rng(1)
    t, top, y = c["mean"], c["top"], c["gain"]
    every = np.ones(len(t), bool)
    mild = t > 4
    print("CORES:", told(t, y, every, rng), "| over 4 degrees", told(t, y, mild, rng), "| middle by warmth", [round(float(np.median(y[(t >= a) & (t < b)])), 1) for a, b in BINS])
    laws = {"default": {}, "by plant": {"plant": True}, "moss's growth": {"growth": moss}, "moss's growth, by plant": {"growth": moss, "plant": True}}
    print("WOLD at the cores: slope where it holds peat, over 4 degrees; middle by warmth; sites with none")
    for name, how in laws.items():
        for w in WATER:
            g = gain(t, top, w, **how)
            print(f"  {name}, {100 * w:.0f} cm: {slope(t, g):+.0f} %, over 4 degrees {slope(t, g, mild):+.0f} %;", [round(float(np.median(g[(t >= a) & (t < b)])), 1) for a, b in BINS], f"; none at {(g < 0.5).sum()} of {len(g)}")
    print("ages 3,000, 8,000 and 11,000, 5 cm, sites over 4 degrees, middle and slope:", {n: [(round(float(np.median(gain(t, top, 0.05, a, **h)[mild])), 1), round(slope(t, gain(t, top, 0.05, a, **h), mild))) for a in AGES] for n, h in laws.items()})
    print("WATER needed, cm, for the cores' middle gain")
    fine = np.linspace(0, 0.6, 601)
    for name, how in laws.items():
        out = []
        for a, b in BINS[1:]:
            on = (t >= a) & (t < b)
            g = np.array([np.median(gain(t[on], top[on], w, **how)) for w in fine])
            want = np.median(y[on])
            out.append(round(float(100 * fine[np.argmin(np.abs(g - want))])) if g[0] >= want else f"not even at 0: {g[0]:.0f} for {want:.0f}")
        print(f"  {name}:", dict(zip(("-3 to 1", "1 to 4", "4 to 7", "7 to 12"), out, strict=True)))
    print("LEANS, cores' slope with groups left out")
    coast = top - t < COAST
    groups = {"frozen ground": c["frozen"], "fens": c["kind"] == "fen", "not told bog": c["kind"] != "bog", "inland": ~coast, "coasts": coast, "under 2 degrees": t < 2} | {k: c["land"] == k for k in np.unique(c["land"]) if (c["land"] == k).sum() > 3}
    for name, g in groups.items():
        print(f"  without {name} ({g.sum()}):", told(t, y, ~g, rng), f"; their middle gain {np.median(y[g]):.0f} at {np.median(t[g]):.1f} degrees" if g.any() else "")
    x = np.column_stack([np.ones(len(t)), t, top])
    b = [np.linalg.lstsq(x[j], np.log(y[j]), rcond=None)[0] for j in (np.arange(len(t)), *(rng.integers(len(t), size=len(t)) for _ in range(1000)))]
    print("  yearly mean and warmest month together, % a degree:", [(round(100 * np.expm1(b[0][k]), 1), (100 * np.expm1(np.quantile([v[k] for v in b[1:]], (0.05, 0.95)))).round(1).tolist()) for k in (1, 2)], "link of the two", round(float(np.corrcoef(t, top)[0, 1]), 2))
    fit = np.polyfit(t, np.log(y), 1)
    spread = float(np.std(np.log(y) - np.polyval(fit, t), ddof=2))
    print(f"  scatter about the line {np.exp(spread):.2f} times; made-up cores of 58 at 5.5 degrees, that scatter, 40,000: slope seen and share cored at under 0 degrees, if those under a least gain are missing")
    many = rng.integers(len(t), size=40000)
    for true in (6, 15, 30):
        line = np.log(58) + np.log1p(true / 100) * (t[many] - 5.5)
        out = {}
        for wide in (spread, 2 * spread):
            z = np.exp(line + rng.normal(0, wide, len(many)))
            out[f"scatter {np.exp(wide):.1f}"] = {least: (round(slope(t[many][z > least], z[z > least])), f"{100 * (z > least)[t[many] < 0].mean():.0f} %", round(float(np.median(z[(z > least) & (t[many] < 1) & (t[many] > -3)])))) for least in (0.01, 12, 25)}
        print(f"    true {true} %:", out)
    print("TERMS, 4 to 10 degrees, warmest month 9 over, slope %, by water 5 and 10 cm")
    s = np.linspace(4, 10, 25)
    flat = lambda q: np.full_like(np.asarray(q, float), MADE(TIDY))  # noqa: E731
    arms = {"as it is": {}, "growth held": {"growth": flat}, "burial held": {"burial": True}, "rot of old peat held": {"rot": lambda q: np.full_like(np.asarray(q, float), WARMTH(TIDY))}, "by plant": {"plant": True}, "moss's growth": {"growth": moss}, "moss's growth, burial held": {"growth": moss, "burial": True}, "moss's growth, by plant": {"growth": moss, "plant": True}}
    for name, how in arms.items():
        print(f"  {name}:", [round(slope(s, gain(s, s + 9, w, **how)), 1) for w in (0.05, 0.10)], "g at 5, 6, 8 degrees, 5 cm:", gain([5, 6, 8], [14, 15, 17], 0.05, **how).round(1).tolist())
    print("  growth alone, % a degree at 5 and 8: wold", [round(100 * (MADE(q + 0.5) / MADE(q - 0.5) - 1), 1) for q in (5, 8)], "moss", [round(100 * float(moss(q + 0.5) / moss(q - 0.5) - 1), 1) for q in (5, 8)])


if __name__ == "__main__":
    main(*sys.argv[1:])
