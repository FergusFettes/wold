"""The mark for bog dates (mark-bog-dates.md, by the librarian) on runs through history. Build records and bases only.

Runs scored before on the same bases, by other measures: now, clog, pair and parts. On the dated peats, by an older mark: those and ground. fifths on neither.

Six of the 27 bases have more than one date. In all six the source gives each date a core or site of its own, and says no more:
  place 8    Robinson's Moss; Tintwistle Knarr
  place 11   Fleet Moss; Thorton Mire
  place 17   Carneddau 3; 5
  place 22   Pen Rhiw CAR26 MonolithH; Pen Rhiw Wen Mon M CAR14
  place 25   Round Loch of Glen Head 522; 526; S11; S14; S18 A; U12; U16; U18; U6; U9
  place 32   Cross Lochs 1; 2; 3; 4
So each is of several cores, and its age is the middle of them.

uv run python experiments/bog_mark.py squares IN.npz BASES.csv BASES.npz PLACES.npz       what mark 1 and mark 2 read, each with 50 squares of the kept runs
uv run python experiments/bog_mark.py same NEW.npz KEPT.npz                               stops where a run grown on them is not the run that was named
uv run python experiments/bog_mark.py time BASES.npz NATION.npz NAME=RUN.npz ...          mark 1; NAME=NATION.npz for the national run itself
uv run python experiments/bog_mark.py place PLACES.npz NATION.npz FIRST NAME=RUN.npz ...  mark 2, for runs that pass mark 1 and for `now`; FIRST is the first century printed by mark 1"""

import csv
import sys
from pathlib import Path

import numpy as np
import peat_dates

from wold.history.peat import BOG_M, START

NONE_M, POINTS, DRAWS, PART = 0.01, 50, 10_000, 2  # the third of five parts, slowest to drain first
ROOT = Path(__file__).parents[1]
MIDDLE = START - 50 - 100 * np.arange(START // 100)  # middle year of each century


def squares(path, table, bases, places):
    z = np.load(path)
    at, rain, r = z["at"], z["k_pr"].sum(1), peat_dates.records()
    near = peat_dates.around(at, r["x"], r["y"])
    x, y = at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0
    clear = np.min([np.hypot(x - a, y - b) for a, b in zip(r["x"], r["y"], strict=True)], 0) > 5000
    rng, points = np.random.default_rng(1), np.full((len(near), POINTS), -1)
    for i in np.flatnonzero((near >= 0).any(1)):
        d = np.hypot(x - r["x"][i], y - r["y"][i])
        points[i] = rng.choice(np.flatnonzero(clear & (d >= 10_000) & (d <= 50_000)), POINTS, replace=False)
    deal = {(q["lon"], q["lat"]): q for q in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv")) if q["part"] == "build"}
    cores = {}  # every date at a base is of a core of its own, by the source's names
    for v in csv.DictReader(open(table)):
        if (k := (v["lon"], v["lat"])) in deal:
            cores.setdefault(k, []).append(float(v["age_cal_bp"]))
    place, bx, by = (np.array([float(deal[k][c]) for k in cores]) for c in ("place", "x", "y"))
    base = peat_dates.around(at, bx, by)
    assert len(cores) == 27 and len(set(place)) == 14 and (base >= 0).any(1).all() and (near >= 0).any(1).sum() == 207
    kept = np.unique(near[near >= 0])
    again = np.random.default_rng(1).choice(kept, 50, replace=False)
    s = np.unique(np.r_[base[base >= 0], again])
    np.savez_compressed(bases, square=s, base=base, base_age=np.array([np.median(v) for v in cores.values()]), base_oldest=np.array([max(v) for v in cores.values()]), base_place=place)
    print(f"mark 1: {len(s):,} squares")
    s = np.unique(np.r_[kept, points[points >= 0]])
    np.savez_compressed(places, square=s, near=near, points=points, rain=rain[s], date=peat_dates.calendar(r["oldest_uncal"]), place=r["place"], x=r["x"], y=r["y"])
    print(f"mark 2: {len(s):,} squares, {len(np.unique(points[points >= 0])):,} of them background")


def same(new, kept):
    a, b = np.load(new), np.load(kept)
    both, i, j = np.intersect1d(a["square"], b["square"], return_indices=True)
    off = np.abs(a["bog"][:, i].astype(float) - b["bog"][:, j]).max()
    assert len(both) >= 50 and off <= 0.005, f"{new}: {len(both)} squares shared, {off} m apart"
    print(f"{Path(new).stem} is {Path(kept).stem} on {len(both):,} squares, to {off:.4f} m")


def series(file, nation, s, part):
    """Peat, m, (centuries, squares): the run's bog, on one part of the square where it has parts, or the nation's fen if deeper where half the land or more is floodplain;
    and the bog alone."""
    n = np.load(nation)
    fen, d = np.where(n["floodplain"][s] >= 0.5, n["fen"][:, 0][:, s] / 100, 0.0), np.load(file)
    if "square" in d.files:
        assert np.array_equal(d["square"], s)
        bog = d["bog"][..., part] if d["bog"].ndim == 3 else d["bog"]
    else:
        bog = d["bog"][:, 0][:, s] / 100
    return np.maximum(bog, fen), bog


def start(peat):
    """Middle year of the first century with BOG_M or more after the last with none left; nan where there is less than BOG_M today."""
    k = np.arange(len(peat))[:, None]
    last = np.where(peat < NONE_M, k, -1).max(0)
    first = ((peat >= BOG_M) & (k > last)).argmax(0)
    return np.where(peat[-1] >= BOG_M, MIDDLE[first].astype(float), np.nan)


def of(v, s, squares):
    """Values `v` of squares `s` at an array of squares; nan where it has none."""
    i = np.searchsorted(s, squares)
    return np.where(squares >= 0, v[np.minimum(i, len(s) - 1)], np.nan)


def by_place(v, place):
    return np.array([v[place == p].mean() for p in np.unique(place)])


def time(z, begins, rng):
    """Mark 1: the bases."""
    age, place = z["base_age"], z["base_place"]
    nine = of(begins, z["square"], z["base"])
    has = ~np.isnan(nine)
    run = np.array([np.median(v[k]) if k.any() else 0.0 for v, k in zip(nine, has, strict=True)])
    miss, lead = by_place(np.abs(run - age), place).mean(), np.median(by_place(run - age, place))
    old, mine = by_place(age, place), by_place(run, place)
    names = np.unique(place)
    one = np.mean([np.abs(np.median(np.delete(old, i)) - age[place == p]).mean() for i, p in enumerate(names)])
    dealt = rng.permuted(np.tile(mine, (DRAWS, 1)), axis=1)
    # a place's dealt age is held to each of its bases, as the run's own is
    luck = np.stack([np.abs(dealt[:, i, None] - age[place == p]).mean(1) for i, p in enumerate(names)], 1).mean(1)
    held = np.mean([np.abs(mine[i] - age[place == p]).mean() for i, p in enumerate(names)])
    share = np.mean(luck <= held)
    land = (z["base"] >= 0).sum(1)
    ok = (miss < one, share <= 1 / 120, abs(lead) <= 1000)
    steps = np.arange(1000, 12_000, 1000)
    gap = max(abs(np.mean(mine >= a) - np.mean(old >= a)) for a in np.r_[mine, old])
    print(f"  TIME {'PASS' if all(ok) else 'FAIL'}: miss {miss:.0f} years, one age for all {one:.0f} ({'yes' if ok[0] else 'no'}); as good by luck {100 * share:.2f} % ({'yes' if ok[1] else 'no'}); middle lead {lead:+.0f} ({'yes' if ok[2] else 'no'})")
    print(f"     places with no start {int((by_place(has.any(1).astype(float), place) == 0).sum())}; share of the nine with one {by_place(has.sum(1) / land, place).mean():.2f}")
    print("     begun by", ", ".join(f"{a}: {np.mean(mine >= a):.2f}/{np.mean(old >= a):.2f}" for a in steps[::-1]), f"(run/bases); largest gap {gap:.2f}")


def rain_rule(rain, k):
    """How much each square of some rain counts as peat, by the limit under which all but the `k` wettest of the background's `rain` lie: midway to the next, the wettest itself for
    none, no limit for all; squares that tie at the limit in proportion."""
    v = np.sort(rain)[::-1]
    if k == len(v):
        return lambda q: np.ones(len(q))
    limit = v[0] if k == 0 else (v[k - 1] + v[k]) / 2
    tied = 0.0 if k == 0 or v[k - 1] > v[k] else (k - (v > limit).sum()) / (v == limit).sum()
    return lambda q: (q > limit) + tied * (q == limit)


def where(z, peat, latest, rng):
    """Mark 2: the dated peats."""
    s, use = z["square"], (z["near"] >= 0).any(1)
    late = use & (z["date"] > latest)
    use &= ~late
    k = np.clip((START - 1 - z["date"]) // 100, 0, len(peat) - 1).astype(int)  # the century a date falls in
    hit, back, rain_hit, rain_back = np.full((4, len(use)), np.nan)
    for i in np.flatnonzero(use):
        has = (peat[k[i]] >= BOG_M).astype(float)
        nine, fifty = z["near"][i][z["near"][i] >= 0], z["points"][i]
        hit[i], back[i] = of(has, s, nine).mean(), of(has, s, fifty).mean()
        rule = rain_rule(of(z["rain"], s, fifty), round(back[i] * POINTS))
        rain_hit[i], rain_back[i] = rule(of(z["rain"], s, nine)).mean(), rule(of(z["rain"], s, fifty)).mean()
    assert np.allclose(rain_back[use], back[use])
    place = z["place"][use]
    h, b, q = (by_place(v[use], place) for v in (hit, back, rain_hit))
    names = np.unique(place)
    block = np.array([z["x"][use][place == p].mean() // 50_000 * 100 + z["y"][use][place == p].mean() // 50_000 for p in names])
    blocks = np.unique(block)
    count = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), DRAWS) @ (blocks[:, None] == block)

    def ranged(v):
        return v.mean(), *np.percentile((count @ v) / count.sum(1), [0.4, 99.6])

    gain, over = ranged(h - b), ranged(h - q)
    word = "PASS" if over[1] > 0 else "worse than rain" if over[2] < 0 else "not shown to beat rain"
    print(f"  PLACE {word}: over rain {over[0]:+.3f} [{over[1]:+.3f} {over[2]:+.3f}]; gain {gain[0]:+.3f} [{gain[1]:+.3f} {gain[2]:+.3f}], {'better than chance' if gain[1] > 0 else 'not shown better than chance'}")
    print(f"     hits {h.mean():.3f}, background {b.mean():.3f}, rain's hits {q.mean():.3f}; {use.sum()} records, {len(names)} places, {len(blocks)} blocks; {late.sum()} records older than {latest:.0f} left out")


def runs_of(where_file, nation, runs):
    """Each run by name: its peat and its bog, for the part of a square that is judged and for the wettest, which is shown."""
    z = dict(np.load(where_file))
    for name, file in (a.split("=") for a in runs):
        first = None
        for part, title in ((PART, "the mark"), (0, "the wettest fifth, shown and never passed")):
            peat, bog = series(file, nation, z["square"], part)
            if first is None or not np.array_equal(peat, first):
                yield z, name, title, peat, (peat[-1] >= BOG_M) & (bog[-1] < BOG_M)
            first = peat


def alone(fen, z, squares):
    return int((of(fen.astype(float), z["square"], squares) == 1).any(1).sum())


def mark_1(where_file, nation, *runs):
    begun = []
    for z, name, title, peat, fen in runs_of(where_file, nation, runs):
        print(f"{name}, {title}")
        time(z, start(peat), np.random.default_rng(1))
        if title == "the mark":
            print(" by the oldest core of each base, shown and never passed")
            time(z | {"base_age": z["base_oldest"]}, start(peat), np.random.default_rng(1))
        print(f"     peat today by fen alone near {alone(fen, z, z['base'])} of 27 bases")
        begun.append(MIDDLE[0] + 50 if title != "the mark" else MIDDLE[(peat >= BOG_M).any(1).argmax()] + 50)
    print("0.1 m of peat takes time to gather, so a start lies somewhat after the first peat, by the same rule for every run")
    print(f"FIRST century with peat, the latest of the runs, begins {min(begun)}")


def mark_2(where_file, nation, first, *runs):
    for z, name, title, peat, fen in runs_of(where_file, nation, runs):
        print(f"{name}, {title}")
        where(z, peat, float(first), np.random.default_rng(1))
        print(f"     peat today by fen alone near {alone(fen, z, z['near'])} records, on {int(fen[np.isin(z['square'], z['points'])].sum())} background squares")


if __name__ == "__main__":
    {"squares": squares, "same": same, "time": mark_1, "place": mark_2}[sys.argv[1]](*sys.argv[2:])
