"""Could wood, and its going, have started the bogs that wold's release misses? (bog_push.yaml)

uv run python experiments/bog_push.py paper SQUARES.npz BRINK.npz           # what leaves catch on the squares that can hold a bog or not
uv run python experiments/bog_push.py wood SQUARES.npz BRINK.npz [MOST]     # wood that goes at a date, on MOST of brink_bogs.py's squares: which bogs come and go. Not scored
uv run python experiments/bog_push.py why SQUARES.npz BRINK.npz             # why standing wood starts a few; five minutes
uv run python experiments/bog_push.py year SQUARES.npz BRINK.npz            # where the water goes under wood, by season
uv run python experiments/bog_push.py push SQUARES.npz BRINK.npz            # how much more rain, and for how long, starts bog on the bare ones
uv run python experiments/bog_push.py beside SQUARES.npz BRINK.npz NATION.npz  # how those with mapped peat differ from those without

BRINK.npz is what `brink_bogs.py grow` wrote, NATION.npz the release's bogs over the country."""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from wold.engine import Engine
from wold.engine.params import VALUE
from wold.history.peat import BLANKET_WARMEST

LEAVES = 0.175  # of rain, broadleaves: felled_rivers.yaml
BROAD, CLOSED = LEAVES / VALUE["interception"], 1.0
WOODS = {  # (cover, years ago it goes), on ground that is not bog
    "open": (0.0, 0), "wood to 6,000": (BROAD, 6000), "wood to 4,000": (BROAD, 4000), "wood to 2,000": (BROAD, 2000), "wood all along": (BROAD, 0),
    "closed conifers' leaves to 4,000": (CLOSED, 4000),
}  # fmt: skip
PUSHES = {f"{100 * (r - 1):.0f} % more rain, all along": (r, 99999, 0) for r in (1.02, 1.05, 1.1, 1.2, 1.3)} | {
    f"{100 * (r - 1):.0f} % more, {n} years from 4,000 ago": (r, 4000, 4000 - n) for r in (1.1, 1.2, 1.3) for n in (200, 1000)
}


def grown(job):
    from wold.history import nation, peat
    from wold.history.peat import RULES

    path, s, (cover, until), (rain, begins, ends), *more = job
    how = more[0] if more else {}
    z, rules, made = np.load(path), {k: v for k, v in RULES["standard"].items() if k != "sea"}, []
    p, at = nation.take(z, s)

    def engine(*a, **k):
        made.append(Engine(*a, **k | how.get("engine", {})))
        return made[-1]

    def air(age):
        k, e = at(age), made[0]
        bog = np.reshape(e.ground.bog, e.seen.shape)
        if cover:
            e.supply["cover"] = np.where(bog, 0.0, cover if age > until else 0.0)
        return k | {"pet": k["pet"][:1], "pr": k["pr"] * (rain if ends < age <= begins else 1.0)}

    with patch.object(peat, "Engine", engine), patch.dict(VALUE, how.get("value", {})):
        bog, _ = peat.bogs(p, air, 1, **nation.month(20), **rules)
    return bog[:, 0]


def spread(path, s, hows, parts):
    jobs = [(k, i) for k in hows for i in range(parts)]
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(grown, [(path, s[i::parts], *hows[k]) for k, i in jobs]))
    out = {}
    for (k, i), v in zip(jobs, got, strict=True):
        out.setdefault(k, np.zeros((len(v), len(s))))[:, i::parts] = v
    return out


def states(brink):
    d = np.load(brink)
    base = d["release"] >= 0.1
    return d, base, ~base & (d["a bog of 0.3 m at the start"] >= 0.1)


def paper(path, brink):
    z, (d, base, two) = np.load(path), states(brink)
    s = d["s"]
    rain, pet = z["k_pr"][s], z["k_pet"][s]
    print("squares, rain, short-grass demand, mm a year; mm that leaves catch at 0.175 and 0.30, and as a share of rain over demand")
    for name, k in (("bare, could hold a bog", two), ("bogs of the release", base), ("other", ~base & ~two)):
        r, over = rain[k].sum(-1), np.maximum(rain[k] - pet[k], 0).sum(-1)
        print(f"  {name}: {k.sum()}, {np.median(r):.0f}, {np.median(pet[k].sum(-1)):.0f}; {np.median(LEAVES * r):.0f} and {np.median(0.3 * r):.0f}; {np.median(LEAVES * r / over):.0%} and {np.median(0.3 * r / over):.0%}")


def wood(path, brink, most="600"):
    d, _, two = states(brink)
    k = np.sort(np.random.default_rng(0).permutation(len(d["s"]))[: int(most)])
    got = spread(path, d["s"][k], {n: (w, (1.0, 0, 0)) for n, w in WOODS.items()}, 2)
    was = got["open"][-1]
    print(f"{len(k)} squares, {two[k].sum()} of them bare that could hold a bog; the open arm is the release's to {np.abs(was - d['release'][k]).max():.1e} m")
    first = lambda v: np.where((v >= 0.1).any(0), 11700 - 100 * (1 + np.argmax(v >= 0.1, axis=0)), 0)  # noqa: E731
    on = was >= 0.1
    for n, v in got.items():
        b = v[-1] >= 0.1
        print(f"  {n:34s} bogs {b.sum()}, lost {np.sum(on & ~b)}, gained {np.sum(~on & b)}, gained of the ones that could {np.sum(two[k] & b)}; most peat gained on a square {np.max(v[-1] - was):.3f} m; first bog, years ago, 25, 50, 75 %: {np.quantile(first(v)[b], [0.25, 0.5, 0.75]).round()}")


def why(path, brink):
    """Why standing wood starts a few bogs: closed leaves all along against open ground, with the shade on snow left out, or roots drawing before spill, or both."""
    d, _, _ = states(brink)
    s, dry = d["s"], (1.0, 0, 0)
    ways = {"as wold is": {}, "no shade on snow": {"value": {"melt_shade": 0.0}}, "roots first": {"engine": {"roots_first": "everywhere"}}, "both": {"value": {"melt_shade": 0.0}, "engine": {"roots_first": "everywhere"}}}
    got = spread(path, s, {(n, w): ((CLOSED, 0) if w else (0.0, 0), dry, how) for n, how in ways.items() for w in (0, 1)}, 2)
    for n in ways:
        a, b = got[n, 0][-1] >= 0.1, got[n, 1][-1] >= 0.1
        print(f"  {n}: bogs on open ground {a.sum()}, under wood lost {np.sum(a & ~b)}, gained {np.sum(~a & b)}")
    k = np.flatnonzero((got["as wold is", 0][-1] < 0.1) & (got["as wold is", 1][-1] >= 0.1))
    z = np.load(path)
    print("  those gained: rain", z["k_pr"][s[k]].sum(-1).round(), "coldest month", z["k_tas"][s[k]].min(-1).round(1))


def year(path, brink):
    """A year of the first century, bare ground, open and under closed leaves, on the squares that can hold a bog or not: medians."""
    from wold.history import nation

    d, _, two = states(brink)
    p, at = nation.take(np.load(path), d["s"][two])
    air = {k: np.broadcast_to(v[:1] if k == "pet" else v, (1, len(p.names), 12)) for k, v in at(11600).items()}
    summer, got = slice(4, 9), {}
    for name, cover in (("open", 0.0), ("wood", CLOSED)):
        e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(20))
        e._open = np.ones_like(e._open)
        e.supply["cover"] = np.full(e.seen.shape, cover)
        for _ in range(4):
            f = e.year(air, keep=True)
        m = {k: v[0, :, 0] for k, v in f["months"].items()}
        got[name] = {"lost to the air": m["evap"] + m["caught"], "depth to water": f["water_depth"][0, :, 0]}
    gap = got["wood"]["lost to the air"] - got["open"]["lost to the air"]
    print(f"  lost to the air, wood less open, mm: year {np.median(gap.sum(1)):+.0f}, May to September {np.median(gap[:, summer].sum(1)):+.0f}")
    a, b = (got[n]["depth to water"][:, summer].mean(1) for n in ("open", "wood"))
    print(f"  depth to water May to September, m: {np.median(a):.3f} open, {np.median(b):.3f} wood; nearer the top under wood on {np.mean(b < a - 1e-6):.0%}, deeper on {np.mean(b > a + 1e-6):.0%}")


def push(path, brink):
    d, _, two = states(brink)
    got = spread(path, d["s"][two], {n: ((0.0, 0), p) for n, p in PUSHES.items()}, 2)
    peat = d["percent"][two] >= 50
    print(f"{two.sum()} squares bare in the release that could hold a bog, {peat.sum()} with mapped peat: turned to bog today, and of those with peat")
    for n, v in got.items():
        b = v[-1] >= 0.1
        print(f"  {n:36s} {b.sum():3d} ({b.mean():.0%}), {(b & peat).sum():2d} ({(b & peat).sum() / peat.sum():.0%})")


def beside(path, brink, nation):
    z, n, (d, _, two) = np.load(path), np.load(nation), states(brink)
    s, bog = d["s"], n["bog"][list(n["age"]).index(n["age"].min()), 0]
    if not (n["at"] == z["at"]).all():
        raise ValueError("two orders of squares")
    grid = np.zeros((1232, 662), bool)
    grid[z["at"][:, 0] + 1, z["at"][:, 1] + 1] = bog >= 0.1 * SCALE
    r, c = (z["at"][s].T + 1).astype(int)
    near = sum(grid[r + a, c + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
    peat = d["percent"][two] >= 50
    rng = np.random.default_rng(0)
    for name, v in (("slope, degrees", np.degrees(np.arctan(z["p_slope"][s, 0]))), ("wetness of its ground, as its site has it", z["p_wetness"][s, 0]), ("m to a stream", z["p_to_channel"][s]), ("rain, mm", z["k_pr"][s].sum(-1)), ("warmest month, degC", z["k_tas"][s].max(-1)), ("bogs of the release among 8 squares next door", near)):
        a, b = v[two][peat], v[two][~peat]
        above = lambda x, y: (np.mean(x[:, None] > y) + np.mean(x[:, None] == y) / 2)  # noqa: E731
        odds = [above(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(500)]
        print(f"  {name}: middle {np.median(a):.2f} with peat, {np.median(b):.2f} without; one with peat is over one without {above(a, b):.2f} of the time ({np.quantile(odds, 0.05):.2f} to {np.quantile(odds, 0.95):.2f}); mean {a.mean():.2f}, {b.mean():.2f}")
    cool = z["k_tas"][s].max(-1)[two] <= BLANKET_WARMEST
    print(f"  warmest month up to {BLANKET_WARMEST} degC: {(cool & peat).sum()} of {peat.sum()} with peat and {(cool & ~peat).sum()} of {(~peat).sum()} without, so {peat[cool].mean():.0%} of the cool ones have peat and {peat[~cool].mean():.0%} of the warm")
    real, all_cool = d["percent"] >= 50, z["k_tas"][s].max(-1) <= BLANKET_WARMEST
    begun = d["a bog of 0.3 m at the start"] >= 0.1
    print(f"  laid over the counts of brink_bogs.py, peat on the map {real.sum()} squares: named, right, missed")
    for name, b in (("release", d["release"] >= 0.1), ("release, cool ground alone", (d["release"] >= 0.1) & all_cool), ("a bog at the start", begun), ("a bog at the start, cool ground alone", begun & all_cool), ("cool ground, no peat grown", all_cool)):
        print(f"    {name}: {b.sum()}, {(b & real).sum()} ({real[b].mean():.0%}), {(real & ~b).sum()}")


SCALE = 100  # NATION.npz holds cm


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {f.__name__: f for f in (paper, wood, why, year, push, beside)}[sys.argv[1]](*sys.argv[2:])
