"""Would a right wold also begin its bogs ahead of the oldest dated bases, and by how much (bases_mark.yaml). Building bases only; prints no date and no place.

Run as leak_rivals_dates.py, by SCRIPT=bases_mark.py: RANGE PREPARED RIVALS OUT STORE COUNTRIES TENTHS SAMPLE WHOLE LAST [WORLDS]"""

import csv
import sys
from pathlib import Path

import numpy as np

from dates_mark import BEGINS, GUESS, SCATTER
from leak_rivals_dates import NINE

TEN, AGES, OWN = (*NINE, "full-d0083"), (10_000, 8_000, 6_000, 4_000), 4
MEASURED = 2_324 / 0.954  # years: one sigma, of which two draws lie that far apart in the middle
SPREAD = 2_324 / (1 - 0.5**0.5)  # years over which patches begin evenly, of which two lie that far apart in the middle


class Bases:
    def __init__(self, g, table, deal):
        with open(deal) as f:
            part = {(q["lon"], q["lat"]): q for q in csv.DictReader(f) if q["part"] == "build"}
        with open(table) as f:
            cores = [(v["lon"], v["lat"], float(v["age_cal_bp"])) for v in csv.DictReader(f) if (v["lon"], v["lat"]) in part]
        keys = list(part)  # the order of g["base"]
        self.base = np.array([keys.index(v[:2]) for v in cores])
        of = np.unique([part[k]["place"] for k in keys], return_inverse=True)[1]
        self.near, self.of_base, self.place, self.n = g["base"][self.base], of, of[self.base], of.max() + 1
        self.squares, self.age = g["base"][:, OWN], np.array([v[2] for v in cores])
        print(f"{len(cores)} dates, {len(keys)} bases, {self.n} places; {(self.squares < 0).sum()} bases with no ground of their own")

    def oldest(self, age):
        out = np.full(self.n, -np.inf)
        np.maximum.at(out, self.place, age)
        return out

    def first(self, start):
        out = np.zeros(self.n)
        np.maximum.at(out, self.of_base, np.where(self.squares >= 0, start[np.maximum(self.squares, 0)].max(1), 0))
        return out


def score(first, old):
    """Gap, lead, and wold's share begun less the dates' by each age."""
    has = first > 0
    a = first[has]
    steps = np.r_[a, old]
    off = np.array([(a >= v).mean() - (old >= v).mean() for v in AGES])
    return np.r_[max(abs((a >= v).mean() - (old >= v).mean()) for v in steps), np.median(a - old[has]), off, off.mean()]


def cored(p, z, rng, curve, calendar, fixed, years=None, late=0.0):
    """Oldest date of each place from cores in a made truth."""
    v = {k: rng.uniform(*r) for k, r in GUESS.items()} | dict(fixed)
    start, deep = (np.where(p.near[..., None] >= 0, z[k][np.maximum(p.near, 0)], 0.0).astype(float) for k in ("start", "deep"))
    n, weight = len(p.near), np.where(start > 0, deep, 0.0)
    own = weight[:, OWN].sum(1) > 0
    weight[own] *= (np.arange(9) == OWN)[None, :, None]
    flat = weight.reshape(n, -1).cumsum(1)
    bog = flat[:, -1] > 0
    at = (flat >= (rng.random(n) * flat[:, -1])[:, None]).argmax(1)
    begun = start.reshape(n, -1)[np.arange(n), at]
    if late:
        spot = begun - rng.uniform(0, late, n)
    elif years:
        spot = begun + rng.normal(0, years, n)
    else:
        luck = rng.normal(size=(n, 5))[:, : int(round(v["best"]))].max(1)
        spot = begun * np.exp((luck * SCATTER * np.sqrt(v["aged"]) - v["aged"] * SCATTER**2 / 2) / v["steep"])
    spot = np.clip(spot, 100, BEGINS)
    lent = rng.choice(np.flatnonzero(bog), p.n)[p.place]  # a place with no bog in the truth takes one other place's start
    spot = np.where(bog, spot, spot[lent])
    date = np.maximum(spot - v.get("lag", rng.uniform(0, 300, n)), 50)
    return p.oldest(calendar(np.maximum(np.interp(date, curve[:, 0], curve[:, 1]) + rng.normal(0, v["lab"], n), 50)))


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last, worlds="2000"):
    sys.path.insert(0, ranged)
    import peat_dates

    with np.load(prepared) as z:
        g = {k: z[k] for k in ("base", "base_age")}
    p = Bases(g, peat_dates.file("peat-dates/gallego-sala2016-build.csv"), Path(rivals) / "checks/data/peat_bases_split.csv")
    assert np.allclose([np.median(p.age[p.base == b]) for b in range(len(g["base"]))], g["base_age"])
    curve = np.loadtxt(peat_dates.file("intcal20/intcal20.14c"), delimiter=",", comments="#")[::-1]
    sets = [[dict(np.load(Path(last) / f"{k}-{j}.npz")) for j in range(3)] for k in TEN]
    old, pool = p.oldest(p.age), []
    real = np.array([[score(p.first(z["start"]), old) for z in v] for v in sets])
    for name, fixed, years in (("as set", {}, None), ("kindest", {"aged": 1.0, "best": 1, "lag": 300.0}, None), ("patches as measured", {}, MEASURED)):
        rng, hits = np.random.default_rng(12), 0
        print(f"WORLDS {name}")
        for k, v, r in zip(TEN, sets, np.median(real, 1), strict=True):
            made = []
            for _ in range(int(worlds)):
                a, b = rng.permutation(3)[:2]
                made.append(score(p.first(v[b]["start"]), cored(p, v[a], rng, curve, peat_dates.calendar, fixed, years)))
            made = np.array(made)
            far = [float((made[:, j] >= r[j] - 1e-9).mean()) for j in (0, 1)]
            hits += max(far) < 0.05
            print(f"  {k}: gap {r[0]:.2f}, a right wold's {np.median(made[:, 0]):.2f} (95 % point {np.quantile(made[:, 0], 0.95):.2f}), chance {far[0]:.3f}; lead {r[1]:.0f}, right wold's {np.median(made[:, 1]):.0f} ({np.quantile(made[:, 1], 0.95):.0f}), chance {far[1]:.3f}")
            pool.append(made) if name == "as set" else None
        print(f"  both under 0.05 in {hits} of {len(TEN)} draws")
        if name == "as set":
            stands = hits >= 6
    print("TOO EARLY", "STANDS" if stands else "DOES NOT STAND")
    if stands:
        made = np.concatenate(pool)
        lo, mid, hi = np.quantile(made[:, 2:], (0.05, 0.5, 0.95), axis=0)
        for j, a in enumerate((*AGES, "MARK, mean of the four")):
            print(f"  wold less dates, {a}: 5 % {lo[j]:+.2f}, middle {mid[j]:+.2f}, 95 % {hi[j]:+.2f}")
        ok = ((real[..., -1] >= lo[-1]) & (real[..., -1] <= hi[-1])).all(1)
        print(f"  the ten draws' own means, least and most {real[..., -1].min():+.2f} {real[..., -1].max():+.2f}; {ok.sum()} of {len(TEN)} pass on all seeds")



def spreading(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last, worlds="2000", spans=None):
    """Worlds where a fifth's start is that of its first patch and the rest follow, added after the first answer."""
    sys.path.insert(0, ranged)
    import peat_dates

    with np.load(prepared) as z:
        p = Bases({"base": z["base"]}, peat_dates.file("peat-dates/gallego-sala2016-build.csv"), Path(rivals) / "checks/data/peat_bases_split.csv")
    curve = np.loadtxt(peat_dates.file("intcal20/intcal20.14c"), delimiter=",", comments="#")[::-1]
    raw = np.arange(0, 11_500, 10.0)
    cal = np.concatenate([peat_dates.calendar(v) for v in np.array_split(raw, 20)])
    old = p.oldest(p.age)
    sets = [[dict(np.load(Path(last) / f"{k}-{j}.npz")) for j in range(3)] for k in TEN]
    real = np.array([[score(p.first(z["start"]), old) for z in v] for v in sets])
    for k, r in zip(TEN, real, strict=True):
        print(f"  {k}: mark by seed", " ".join(f"{v:+.2f}" for v in r[:, -1]))
    for late in (SPREAD / 2, SPREAD, 11_700.0) if spans is None else map(float, spans.split(",")):
        rng, n, marks = np.random.default_rng(13), 0, []
        print(f"WORLDS where patches follow the first over {late:.0f} years")
        for k, v, r in zip(TEN, sets, np.median(real, 1), strict=True):
            made = []
            for _ in range(int(worlds)):
                a, b = rng.permutation(3)[:2]
                made.append(score(p.first(v[b]["start"]), cored(p, v[a], rng, curve, lambda d: np.interp(d, raw, cal), {}, late=late)))
            made = np.array(made)
            far = [float((made[:, j] >= r[j] - 1e-9).mean()) for j in (0, 1, -1)]
            n += max(far[:2]) < 0.05
            marks.append(made)
            print(f"  {k}: right wold's gap {np.median(made[:, 0]):.2f} ({np.quantile(made[:, 0], 0.95):.2f}), lead {np.median(made[:, 1]):.0f} ({np.quantile(made[:, 1], 0.95):.0f}), mark {np.median(made[:, -1]):+.2f} ({np.quantile(made[:, -1], 0.95):+.2f}); chance of the real gap {far[0]:.3f}, lead {far[1]:.3f}, mark {far[2]:.3f}")
        lo, hi = np.quantile(np.concatenate(marks)[:, -1], (0.05, 0.95))
        ok = ((real[..., -1] >= lo) & (real[..., -1] <= hi)).all(1)
        print(f"  both under 0.05 in {n} of {len(TEN)}; mark {lo:+.2f} to {hi:+.2f}, passed by {ok.sum()}")


if __name__ == "__main__":
    (spreading(*sys.argv[1:12], *sys.argv[13:]) if "spreading" in sys.argv else main(*sys.argv[1:]))
