"""What makes the growth law's gain fall with warmth over 4 degrees, its range from sourced inputs, and the power of that mark (leak_rivals.yaml, eighth round).

uv run python experiments/leak_rivals_eighth.py CORES.csv     CORES: the build half"""

import contextlib
import io
import sys
from unittest.mock import patch

import numpy as np

from leak_rivals_cores import MADE, TIDY, WARMTH, gain, read, slope
from leak_rivals_kept import AGE, MILD, STEEP, growth
from wold.history import peat

EIGHT = np.array([6, 9, 14, 2, 10.5, 7.5, 29, 30]) / 100  # m, yearly means of living moss bogs abroad: Schechenfilz, Siikaneva, Purgschachen, Bibai, Nida, Estonia, Mirabel, Mer Bleue
WATER, DRAWS = 0.10, 2000
MOSS, OTHERS, OLD = (0.024, 0.063), (1.84, 2.35), (0.65e-4, 5.5e-4)
FULL = {"Moore 1989": 307, "Bengtsson 2020": 189}  # g/m2 a year of carpet at 7 degrees
COVER = 0.85


def ratio(mean, top, q, frost=True):
    """Rot of litter over that at Mer Bleue, as peat._by_plant has it; without `frost`, months under 0 degrees rot by their warmth too."""
    rot = lambda t: np.where((t > 0) | (not frost), q ** (t / 10), 0.0).mean(-1)  # noqa: E731
    months = np.atleast_1d(mean)[:, None] + np.atleast_1d(top - mean)[:, None] * np.sin(2 * np.pi * (np.arange(12) - 3) / 12)
    return rot(months) / rot(peat.MER_BLEUE)


def law(t, top, water=WATER, steep=STEEP, others=2.1, old=peat.ROT, hold=(), tidy=None, moss=1.0, mossy=1.25, frost=True):
    """Gain by plant. `hold`: of growth, old, moss, others, those kept as at the site `tidy`, its mean and warmest month. `moss`: moss made over wold's."""
    share = [[a, k, q] for a, k, q in peat.PLANTS]
    share[0][2], share[1][2] = mossy, others
    if not frost:
        for row in share:
            row[1] = row[1] * ratio(t, top, row[2], False) / ratio(t, top, row[2])
    for n, name in enumerate(("moss", "others")):
        if name in hold:
            share[n][1] = share[n][1] * ratio(*map(np.array, tidy), share[n][2]) / ratio(t, top, share[n][2])
    whole = share[0][0] * moss + share[1][0]
    share[0][0], share[1][0] = share[0][0] * moss / whole, share[1][0] / whole
    made = (lambda q: whole * growth(np.full_like(np.asarray(q, float), tidy[0]), steep)) if "growth" in hold else (lambda q: whole * growth(q, steep))
    rot = (lambda q: np.full_like(np.asarray(q, float), WARMTH(tidy[0]))) if "old" in hold else None
    roots = tuple(r / whole for r in peat.BOG_ROOTS)
    with patch.object(peat, "PLANTS", tuple(map(tuple, share))), patch.object(peat, "BOG_ROOTS", roots), patch.object(peat.thicken, "__defaults__", tuple(old if d == peat.ROT else d for d in peat.thicken.__defaults__)):
        return gain(t, top, water, AGE, growth=made, rot=rot, plant=True)


def main(path):
    with contextlib.redirect_stdout(io.StringIO()):
        c = read(path)
    t, top, y = c["mean"], c["top"], c["gain"]
    mild, rng = t > MILD, np.random.default_rng(1)
    tell = lambda g: f"all {slope(t, g):+.1f}, over 4 degrees {slope(t, g, mild):+.1f}, level {np.median(g) / np.median(y):.2f}"  # noqa: E731
    low_high = lambda v: " ".join(f"{q:+.1f}" for q in np.quantile(v, (0.05, 0.5, 0.95)))  # noqa: E731
    i = np.flatnonzero(mild)
    own = [slope(t[j], y[j]) for j in (rng.choice(i, len(i)) for _ in range(DRAWS)) if np.ptp(t[j]) > 0]
    print(f"{len(t)} sites, {len(i)} over 4 degrees. CORES over 4 degrees {slope(t, y, mild):+.1f}; 5, 50, 95 %:", low_high(own))
    print("LAW at 10 cm:", tell(law(t, top)))
    tidy = (float(np.median(t[mild])), float(np.median(top[mild])))
    print("HELD at", np.round(tidy, 1).tolist())
    for hold in (("growth",), ("old",), ("moss",), ("others",), ("moss", "others"), ("old", "moss", "others")):
        print("  ", " and ".join(hold), tell(law(t, top, hold=hold, tidy=tidy)))
    season = np.clip(t[:, None] + (top - t)[:, None] * np.sin(2 * np.pi * (np.arange(12) - 3) / 12), -1, 1)
    print("FROST: months over 0 degrees at the sites over 4, 5, 50, 95 %:", np.quantile((season > 0).sum(1)[mild], (0.05, 0.5, 0.95)).tolist(), "; change a degree", round(float(np.polyfit(t[mild], (season > 0).sum(1)[mild], 1)[0]), 2))
    for name, how in {"moss rots alike at any warmth over 0": {"mossy": 1.0}, "both plants so": {"mossy": 1.0, "others": 1.0}, "litter rots in frost too, by its warmth": {"frost": False}}.items():
        print("  ", name, tell(law(t, top, **how)))
    print("   moss's rot for 10 degrees from 1 to 2:", {q: round(slope(t, law(t, top, mossy=q), mild), 1) for q in (1.0, 1.1, 1.25, 1.5, 2.0)})
    print("RANGES, one input at a time")
    for name, key, ends in (("moss slope", "steep", MOSS), ("others' rot for 10 degrees", "others", OTHERS), ("old peat's rot", "old", OLD), ("water, all sites alike", "water", (0.02, 0.06, 0.14, 0.30))):
        print(f"  {name}:", {e: tell(law(t, top, **{key: e})) for e in ends})
    print("  others' rot needed for the cores' low end and middle:", [q for q in np.arange(1, 2.4, 0.1).round(1).tolist() if slope(t, law(t, top, others=q), mild) >= np.quantile(own, 0.05)][-1:], [q for q in np.arange(1, 2.4, 0.1).round(1).tolist() if slope(t, law(t, top, others=q), mild) >= slope(t, y, mild)][-1:])
    print("MOSS COVER", {k: tell(law(t, top, moss=v * COVER / (0.55 * MADE(TIDY) * peat.DENSITY * 1000))) for k, v in FULL.items()})
    at = np.array([law(t, top, water=w) for w in EIGHT])
    every = np.arange(len(t))

    def drawn(tables):
        got = []
        for _ in range(DRAWS):
            g = tables[rng.integers(len(tables))][rng.integers(len(EIGHT), size=len(t)), every]
            got.append((slope(t, g), slope(t, g, mild), np.median(g) / np.median(y)))
        return np.array(got).T

    for name, tables in (("water by site from the eight", [at]), ("all inputs together", [np.array([law(t, top, water=w, steep=s, others=o, old=r) for w in EIGHT]) for s, o, r in zip(rng.uniform(*MOSS, 60), rng.uniform(*OTHERS, 60), np.exp(rng.uniform(*np.log(OLD), 60)), strict=True)])):
        a, m, v = drawn(tables)
        print(f"LAW'S RANGE, {name}, 5, 50, 95 %: all", low_high(a), "| over 4 degrees", low_high(m), "| level", " ".join(f"{q:.2f}" for q in np.quantile(v, (0.05, 0.5, 0.95))), f"| passes each mark {[round(100 * float(x.mean())) for x in ((a >= 0) & (a <= 15), (v > 2 / 3) & (v < 4 / 3), (m >= np.quantile(own, 0.05)) & (m <= np.quantile(own, 0.95)))]} %")
    off_line = lambda x, v: float(np.std(np.log(v) - np.polyval(np.polyfit(x, np.log(v), 1), x), ddof=2))  # noqa: E731
    wide = [np.exp(off_line(t, at[rng.integers(len(EIGHT), size=len(t)), every])) for _ in range(DRAWS)]
    print(f"SCATTER about the line, all sites: cores {np.exp(off_line(t, y)):.2f} times; law with water by site from the eight", " ".join(f"{q:.2f}" for q in np.quantile(wide, (0.05, 0.5, 0.95))), "; from the six wetter", " ".join(f"{q:.2f}" for q in np.quantile([np.exp(off_line(t, at[rng.integers(6, size=len(t)), every])) for _ in range(DRAWS)], (0.05, 0.5, 0.95))))
    allin = [slope(t[j], y[j]) for j in (rng.choice(len(t), len(t)) for _ in range(DRAWS))]
    print("CORES, all sites, 5, 50, 95 %:", low_high(allin))
    print("POWER, made-up cores, share passed by how far the law is too steep or too shallow, points")
    for name, sites, n in (("over 4 degrees, as now", i, 1), ("over 4 degrees, twice the sites", i, 2), ("over 4 degrees, four times", i, 4), ("all sites", every, 1)):
        x, spread = np.repeat(t[sites], n), off_line(t[sites], y[sites])
        bounds = []
        for _ in range(600):
            z, j = rng.normal(0, spread, len(x)), rng.integers(len(x), size=(300, len(x)))
            dx = x[j] - x[j].mean(1, keepdims=True)
            bounds.append(np.quantile(100 * np.expm1((dx * z[j]).sum(1) / np.maximum((dx**2).sum(1), 1e-9)), (0.05, 0.95)))
        lo, hi = np.array(bounds).T
        print(f"  {name}, {len(x)} sites, scatter {np.exp(spread):.2f} times:", {off: tuple(round(100 * float(((lo <= d) & (d <= hi)).mean())) for d in (off, -off)) for off in (0, 2, 4, 6, 10, 15, 30)})


if __name__ == "__main__":
    main(*sys.argv[1:])
