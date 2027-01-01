"""The share of the building dates that a right wold would meet, from made Britains (dates_mark.yaml). Real ages serve only to count dates older than wold begins. Prints no place and no date, and scores no draw.

Run as leak_rivals_dates.py: RANGE PREPARED RIVALS OUT STORE COUNTRIES TENTHS SAMPLE WHOLE LAST [WORLDS]"""

import csv
import sys
from pathlib import Path

import numpy as np

from leak_rivals_dates import NINE

FAR = ("R0-0.7", "R2-0.1", "R2-0.7", "R2-4.8", "U3")
BEGINS, SCATTER, OWN = 11_700.0, 0.62, 4
GUESS = {"aged": (0.0, 1.0), "best": (1, 5), "base": (0.25, 0.75), "lab": (50.0, 150.0), "pocket": (0.5, 1.0), "wrong": (0.0, 0.05)}


class Places:
    def __init__(self, g, side, rows, peat):
        has = (g["near"] >= 0).any(1)
        num = lambda v: np.unique(v, return_inverse=True)[1]  # noqa: E731
        self.near, self.side = g["near"][has], side[has]
        rows = [v for v, h in zip(rows, has, strict=True) if h]
        self.place, self.study = num([v["place"] for v in rows]), num([v["source"].strip().lower() for v in rows])
        self.old = g["near_age"][has] > BEGINS
        self.xy = np.array([[float(v["x"]) % 1000, float(v["y"]) % 1000] for v in rows])
        self.loose = np.where([min(len(v[k].split(".")[-1]) for k in ("lat", "lon")) < 2 for v in rows], 10.0, 1.0)
        seen = np.where(self.near >= 0, peat[tuple(g["at"][np.maximum(self.near, 0)].T)].T, np.nan)
        told, most = np.isfinite(seen).sum(1) >= 3, np.nan_to_num(seen, nan=-1).max(1)
        n = self.place.max() + 1
        known, rich = (np.bincount(self.place, v, n) > 0 for v in (told, told & (most >= 20)))
        self.odds = np.where(known, ~rich, (known & ~rich).sum() / known.sum())
        print(f"{has.sum()} dates, {n} places; the map tells of {known.sum()} places, {(known & ~rich).sum()} of them pockets by the rule ({100 * (known & ~rich).sum() / known.sum():.0f} %); {self.old.sum()} dates older than wold begins, {[int(self.old[self.side == h].sum()) for h in (0, 1)]} on the halves")


def drawn(z, p):
    """Starts and depths of the 45 fifths round each date, nought where there is no ground."""
    return [np.where(p.near[..., None] >= 0, z[k][np.maximum(p.near, 0)], 0.0).astype(float) for k in ("start", "deep")]


def line(start, deep):
    """How log depth goes with log start over bog fifths."""
    on = (start > 0) & (deep >= 0.1)
    return max(float(np.polyfit(np.log(start[on]), np.log(deep[on]), 1)[0]), 0.3)


def world(p, truth, wold, steep, curve, rng, fixed=()):
    """One made set of dates, met or not; nan where none could be taken."""
    v = {k: rng.uniform(*r) for k, r in GUESS.items()} | dict(fixed)
    (start, deep), n = truth, len(p.near)
    off = rng.uniform(-1, 1, (n, 2)) * (330, 550) * p.loose[:, None]
    east, north = np.floor((p.xy + off) / 1000).astype(int).T
    inside = (np.abs(east) <= 1) & (np.abs(north) <= 1)
    own = np.where(inside, OWN + np.clip(east, -1, 1) - 3 * np.clip(north, -1, 1), 0)  # rows of the nine run north to south
    weight = np.where(start > 0, deep, 0.0)
    there = weight[np.arange(n), own]
    weight = np.where((there.sum(1) > 0)[:, None, None], 0, weight) + np.where((there.sum(1) > 0)[:, None], there, 0)[:, None] * (np.arange(9) == own[:, None])[..., None]
    flat = weight.reshape(n, -1).cumsum(1)
    bog = flat[:, -1] > 0
    at = (flat >= (rng.random(n) * flat[:, -1])[:, None]).argmax(1)
    luck = rng.normal(size=(n, 5))[:, : int(round(v["best"]))].max(1)
    spot = np.minimum(start.reshape(n, -1)[np.arange(n), at] * np.exp(luck * SCATTER * np.sqrt(v["aged"]) / steep), BEGINS)
    lost = (rng.random(len(p.odds)) < p.odds * v["pocket"]) | (rng.random(len(p.odds)) < v["wrong"])
    pocket = lost[p.place] | ~inside
    good = np.flatnonzero(bog & ~pocket)
    spot = np.where(pocket, spot[rng.choice(good, n)], spot)
    base = (rng.random(p.study.max() + 1) < v["base"])[p.study]
    date = np.where(base, spot - rng.uniform(0, 300, n), spot * rng.uniform(0.3, 1, n))
    c14 = np.interp(np.maximum(date, 0), curve[:, 0], curve[:, 1]) + rng.normal(0, v["lab"], n)
    import peat_dates

    told = peat_dates.calendar(np.maximum(c14, 50))
    met = (wold[0] > told[:, None, None]).any((1, 2)) & ~p.old
    return np.where(bog | pocket | p.old, met, np.nan)


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last, worlds="4000"):
    sys.path.insert(0, ranged)
    import peat_dates
    import whole_sample as ws

    _, s, g, _, block, half, _ = ws.setting(prepared, rivals, out, store, countries, tenths)
    at = {b: j for j, b in zip(block, map(tuple, s.g.at // 50), strict=True)}
    first = [v[v >= 0][0] if (v >= 0).any() else 0 for v in g["near"]]
    side = half[[at[tuple(g["at"][a] // 50)] for a in first]]
    rows = [v for v in csv.DictReader(open(peat_dates.file("payne2016/build.csv"))) if v["oldest_uncal"].replace(".", "").isdigit()]
    assert [v["place"] for v in rows] == list(g["near_place"])
    with np.load(Path(rivals) / "checks/data/peat_map.npz") as m:
        peat = np.where(m["part"] == 1, m["percent"], np.nan)
    p = Places(g, side, rows, peat)
    curve = np.loadtxt(peat_dates.file("intcal20/intcal20.14c"), delimiter=",", comments="#")[::-1]
    near = [[drawn(np.load(Path(last) / f"{k}-{j}.npz"), p) for j in range(3)] for k in NINE]
    steep = [line(*v[0]) for v in near]
    print("log depth on log start, by draw", np.round(steep, 2).tolist())
    far = [[drawn(np.load(Path(last).parent / f"reading-{k}{e}.npz"), p) for e in (("", "-seed-1") if k == "R2-0.7" else ("", ""))] for k in FAR]

    def told(name, sets, lines, many, fixed=(), seed=11):
        rng, got, left = np.random.default_rng(seed), [], []
        for _ in range(many):
            k = rng.integers(len(sets))
            a, b = rng.permutation(len(sets[k]))[:2]
            w = world(p, sets[k][a], sets[k][b], lines[k], curve, rng, fixed)
            got.append([100 * np.nanmean(w[on]) for on in (p.side >= 0, p.side == 0, p.side == 1)])
            left.append(np.isnan(w).mean())
        got = np.array(got)
        print(f"{name}: " + "; ".join(f"{n} {np.median(c):.1f} (5 % point {np.quantile(c, 0.05):.1f}, 95 {np.quantile(c, 0.95):.1f})" for n, c in zip(("all", "filter", "test"), got.T, strict=True)) + f"; left out {100 * np.mean(left):.0f} %", flush=True)

    told("THE MARK", near, steep, int(worlds))
    few = int(worlds) // 8
    told("no pockets, none wrongly put", near, steep, few, {"pocket": 0.0, "wrong": 0.0})
    told("no pockets, no patches", near, steep, few, {"pocket": 0.0, "wrong": 0.0, "aged": 0.0})
    for k, ends in GUESS.items():
        for e in ends:
            told(f"{k} at {e}", near, steep, few, {k: e})
    for k, v, name in zip(NINE, near, NINE, strict=True):
        told(f"truth {name}", [v], [steep[NINE.index(k)]], few // 2)
    for k, v in zip(FAR, far, strict=True):
        told(f"far truth {k}", [v], [line(*v[0])], few // 2)


if __name__ == "__main__":
    main(*sys.argv[1:])
