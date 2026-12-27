"""Bogs over a leaking layer on the building squares, by the sun, with streams where burns run (pan_nation.yaml).

uv run python experiments/pan_nation.py grow IN.npz STORE OUT.npz PROCESSES AIR SPEED SEED [SQUARES]     AIR sun or warmth; SPEED working or texture; five soils on every fifth of every square
uv run python experiments/pan_nation.py streams IN.npz UNDUG.npz FAR.npz WAYS.npz                         one way a square, by burns_low.py's `fields` and burns_old.py's `nation`
uv run python experiments/pan_nation.py score IN.npz STORE WAYS.npz COUNTRIES.geojson NAME=AIR,OUT.npz ...
uv run python experiments/pan_nation.py leaks IN.npz STORE WAYS.npz COUNTRIES.geojson WARMTH.npz OUT.npz ...     looked at after: tight ground that leaks, and high ground apart from low. OUT by the sun, one file a seed; WARMTH, today's evaporation and river lines, stands beside them for its like amount of bog

What stands under a fifth is settled after the growing. Tight ground has its floor first, and the engine then passes the layer by, so five growths, tight ground, free
ground and each of the three leaks, give every arm: with the rule for tight rock or without, on any streams, at any middle leak."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import peat_ground
import peat_sample
from bog_set import CLOGS, SIDE
from finer_peat import right
from peat_early import CLAYEY, Sloping

from wold.engine.core import _look
from wold.engine.held import PERCH_DEPTH_M, PERCH_LEAKS, PERCH_MIDDLE, perch_shares
from wold.history import nation, peat
from wold.history.guard import BRITAIN, before
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch

SOILS = ("tight", "free", *PERCH_LEAKS)
NORTH_KM, DRAWS = 550, 1000
PEAT = Path(__file__).parents[1] / "checks/data/peat_map.npz"


def parts(store, at):
    """Way to a hollow, m, the slope that with it gives the drainage, and the slope itself, of each fifth of each square; and whether there is any (bog_set.py)."""
    f = fetch(BRITAIN, "open", store, groups=("parts",)).fields
    way, drain, slope = (f[k][at[:, 0], at[:, 1]].astype(float) for k in ("part_to_hollow", "part_drain", "part_slope"))
    there = np.isfinite(way) & np.isfinite(drain)
    way, drain, slope = (np.where(there, v, w) for v, w in ((way, 100.0), (drain, 0.0), (slope, 0.0)))
    return way, drain * way, slope, there


def one(args):
    path, s, way, tan, clayey, soil, air, speed, seed = args
    with np.load(path) as z:
        p, at = nation.take(z, s)
    n = (len(s), 1)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.full(n, soil == "tight"))
    if not isinstance(soil, str):
        p = replace(p, perch=np.full(n, PERCH_DEPTH_M), perch_leak=np.full(n, soil))
    Working = type("Working", (Sloping,), {"clayey": clayey[:, None], "clogs": CLOGS, "side": float(SIDE) * 1000 / _look(p.texture, (2,))[..., 0]})
    j = ("warmth", "sun").index(air)
    with patch.object(peat, "Engine", Working if speed == "working" else peat.Engine):
        bog, lost = peat.bogs(p, lambda age: {k: v[j : j + 1] if k == "pet" else v for k, v in at(age).items()}, 1, seed=seed, washes=peat.WASHED, **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[[-91, -61, -1], 0]


def grow(path, store, out, processes, air, speed, seed, squares="0"):
    t, q = time.time(), np.load(peat_sample.PICKED)
    some = np.sort(np.random.default_rng(1).permutation(len(q["at"]))[: int(squares) or None])
    s, at = q["square"][some], q["at"][some]
    with np.load(path) as z:
        assert (z["at"][s] == at).all()
    way, tan, _, there = parts(store, at)
    clayey = np.isin(np.nan_to_num(before(store)["superficial_class"][at[:, 0], at[:, 1]]).astype(int), [SUPERFICIAL.index(k) for k in CLAYEY])
    r, f = np.nonzero(there)
    bits = np.array_split(np.random.default_rng(0).permutation(len(r)), max(4 * int(processes), len(r) // 500))
    bog = np.zeros((len(SOILS), 3, *way.shape), "f4")  # peat, m, at 9,000 and 6,000 years ago and today
    jobs = [(i, b) for i in range(len(SOILS)) for b in bits]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (i, b), got in zip(jobs, pool.map(one, [(path, s[r[b]], way[r[b], f[b]], tan[r[b], f[b]], clayey[r[b]], SOILS[i], air, speed, int(seed)) for i, b in jobs]), strict=True):
            bog[i][:, r[b], f[b]] = got
    np.savez_compressed(out, square=s, at=at, bog=bog)
    print(f"{air}, {speed}, seed {seed}: {len(s):,} squares, {len(r):,} fifths, {time.time() - t:.0f} s; bog today on, % of fifths:", dict(zip(map(str, SOILS), (100 * (bog[:, -1][:, there] >= peat.BOG_M).mean(1)).round(1).tolist(), strict=True)))


def streams(path, undug, far, out):
    """North_bogs.yaml's last arm: over 200 m the map's streams but those wholly in peat; northern low ground without ditches, by two rules; southern low ground the river lines."""
    q, u, w = np.load(peat_sample.PICKED), np.load(undug), np.load(far)
    with np.load(path) as z:
        lines = z["p_to_channel"][q["square"]]
    assert (u["at"] == q["at"]).all() and (w["at"] == q["at"]).all()
    got = {"lines": lines, "mapped": u["mapped"]} | {k: np.where(u["upland"], w["far"], np.where(u["low_north"], u[k], lines)) for k in ("undug", "undug_wide")}
    assert all(np.isfinite(v).all() for v in got.values())
    north = 1230 - q["at"][:, 0] > NORTH_KM
    print("middle way, m, north and south:", {k: (round(float(np.median(v[north]))), round(float(np.median(v[~north])))) for k, v in got.items()})
    np.savez_compressed(out, at=q["at"], **got)


def scotland(path, at) -> np.ndarray:
    import geopandas as gpd

    g = gpd.read_file(path).set_index("CTRY23NM").to_crs(27700)
    points = gpd.GeoSeries(gpd.points_from_xy(at[:, 1] * 1000 + 500, (1229 - at[:, 0]) * 1000 + 500), crs=27700)
    return (points.distance(g.geometry["Scotland"]) < points.distance(g.geometry[["England", "Wales"]].union_all())).to_numpy()


def score(path, store, ways, countries, *arms):
    q, w, units = np.load(peat_sample.PICKED), np.load(ways), Path(ways).with_name("units.npz")
    at, s = q["at"], q["square"]
    r, c = at.T
    f = fetch(BRITAIN, "open", store).fields
    np.savez(units, **{k: np.nan_to_num(f[k], nan=255).astype("u1") for k in ("rock_unit", "drift_unit")})
    m = np.load(PEAT)
    assert (m["part"][r, c] == 1).all()
    mapped, free = (m["percent"][r, c] >= 50).astype(float), np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
    north, scots, blocks = 1230 - r > NORTH_KM, scotland(countries, at), peat_sample.block(at, 50)
    _, _, slope, there = parts(store, at)
    z = {k: v for k, v in np.load(path).items() if k in ("at", "k_pr", "k_pet", "k_sun", "p_slope")}
    pr, pet, sun = (z[k][s].sum(1).astype(float) for k in ("k_pr", "k_pet", "k_sun"))
    square_tan = z["p_slope"][s, 0]
    drained = 365_250 * 2.1 * square_tan / (2 * 140)  # peat_quarter.py's year high
    rivals = {"rain less evaporation by warmth": pr - pet, "by sun": pr - sun, "by sun, drained by slope": pr - sun - drained, "flattest": -square_tan}
    regions = {"all": np.ones(len(r), bool), "England and Wales": ~scots, "Scotland": scots, "north": north, "south": ~north}
    print("mapped, % of squares:", {k: (int(on.sum()), round(100 * mapped[on].mean(), 1)) for k, on in regions.items()})
    grown, by = {}, {}
    for arm in arms:
        name, rest = arm.split("=")
        air, file = rest.split(",")
        with np.load(file) as g:
            assert (g["at"] == at).all()
            by[name] = (air, (g["bog"][:, -1] >= peat.BOG_M).astype(float) * there)
    for name, (air, on) in by.items():
        for road in ("lines", "undug", "undug_wide", "mapped"):
            with np.load(path) as g:
                k = {"at": at, "k_pr": g["k_pr"][s], "k_pet": g["k_sun" if air == "sun" else "k_pet"][s], "p_slope": g["p_slope"][s], "p_to_channel": w[road]}
            tmp = Path(ways).with_name("one.npz")
            np.savez(tmp, **k)
            tight = peat_ground.tight(tmp, units, np.arange(len(s)), slope=slope)
            for middle in PERCH_MIDDLE:
                share = perch_shares(square_tan, middle)[..., None]
                layer = (1 - share.sum(0)) * on[1] + (share * on[2:]).sum(0)
                grown[f"{name}, {road}, layer {middle}, and tight rock"] = np.where(tight, on[0], layer).mean(1) * free
                if road == "lines":
                    grown[f"{name}, layer {middle} alone"] = layer.mean(1) * free
            grown[f"{name}, {road}, tight rock alone"] = np.where(tight, on[0], on[1]).mean(1) * free
    rng = np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]
    print("arm | % of ground that is bog: " + ", ".join(regions) + " | right, points over the wettest in equal amount: all (5 to 95 %), England and Wales (5 to 95 %), Scotland")
    lead = lambda b, i, by: right(b[i], mapped[i], by[i])[0] - right(b[i], mapped[i], by[i])[1] if b[i].sum() > 1 else np.nan  # noqa: E731
    for name, b in sorted(grown.items()):
        wet, south = rivals["rain less evaporation by warmth"], np.flatnonzero(~scots)
        every = np.arange(len(r))
        spread = lambda keep, b=b, wet=wet: np.nanpercentile([lead(b, i[keep[i]], wet) for i in draws], [5, 95]).round(1).tolist()  # noqa: E731
        print(f"{name} | " + " ".join(f"{100 * b[on].mean():.1f}" for on in regions.values()) + f" | {lead(b, every, wet):+.1f} {spread(regions['all'])}, {lead(b, south, wet):+.1f} {spread(~scots)}, {lead(b, np.flatnonzero(scots), wet):+.1f}"
              + " | over the other rivals, all then England and Wales: " + "; ".join(f"{k} {lead(b, every, v):+.1f} {lead(b, south, v):+.1f}" for k, v in list(rivals.items())[1:]))
    np.savez_compressed(Path(ways).with_name("shares.npz"), **grown, mapped=mapped, scots=scots, blocks=blocks)


def leaks(path, store, ways, countries, warmth, *files):
    """Tight ground is shut in the engine. What if it let down as much as the layer's tightest or middle part? `right` is told beside the lead, for the lead of a smaller amount of bog is
    held against fewer and wetter squares; right less right does not turn on that."""
    q, w, units = np.load(peat_sample.PICKED), np.load(ways), Path(ways).with_name("units.npz")
    at, s = q["at"], q["square"]
    r, c = at.T
    f, m = fetch(BRITAIN, "open", store).fields, np.load(PEAT)
    assert (m["part"][r, c] == 1).all()
    mapped, free = (m["percent"][r, c] >= 50).astype(float), np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
    scots, high = scotland(countries, at), f["elevation"][r, c] >= peat_sample.HILL_M
    till = (np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int) == SUPERFICIAL.index("till"))[:, None]
    _, _, slope, there = parts(store, at)
    with np.load(path) as g:
        wet, tan, k = (g["k_pr"][s] - g["k_pet"][s]).sum(1).astype(float), g["p_slope"][s, 0], {"at": at, "k_pr": g["k_pr"][s], "k_pet": g["k_sun"][s], "p_slope": g["p_slope"][s]}
    share, blocks, rng = perch_shares(tan)[..., None], peat_sample.block(at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]
    regions = {"all": np.ones(len(r), bool), "England and Wales": ~scots, "Scotland": scots, "England and Wales at least 200 m": ~scots & high, "England and Wales under 200 m": ~scots & ~high}
    print("squares and % mapped:", {n: (int(on.sum()), round(100 * float(mapped[on].mean()), 1)) for n, on in regions.items()})
    tmp = Path(ways).with_name("one.npz")
    with np.load(path) as g, np.load(warmth) as y:
        np.savez(tmp, **k | {"k_pet": g["k_pet"][s]}, p_to_channel=w["lines"])
        on = (y["bog"][:, -1] >= peat.BOG_M) * there * 1.0
    today = np.where(peat_ground.tight(tmp, units, np.arange(len(s)), slope=slope), on[0], on[1]).mean(1) * free
    for road in ("undug", "undug_wide"):
        np.savez(tmp, **k, p_to_channel=w[road])
        tight = peat_ground.tight(tmp, units, np.arange(len(s)), slope=slope)
        for seed, file in enumerate(files):
            with np.load(file) as g:
                assert (g["at"] == at).all()
                on = (g["bog"][:, -1] >= peat.BOG_M) * there * 1.0
            layer = (1 - share.sum(0)) * on[1] + (share * on[2:]).sum(0)
            arms = {"shut, no layer": np.where(tight, on[0], on[1]), "shut, layer on the rest": np.where(tight, on[0], layer)}
            for i, leak in ((2, PERCH_LEAKS[0]), (3, PERCH_LEAKS[1])):
                arms |= {f"leaks {leak}, layer on the rest": np.where(tight, on[i], layer), f"till alone leaks {leak}, layer on the rest": np.where(tight & till, on[i], np.where(tight, on[0], layer))}
            arms = {"by warmth on the river lines, shut, no layer": None} | arms
            for name, v in arms.items():
                b = today if v is None else v.mean(1) * free
                if name == "shut, no layer":
                    base = b
                told = []
                for region, here in regions.items():
                    i = np.flatnonzero(here)
                    mine, rain = right(b[i], mapped[i], wet[i])
                    text = f"{region} {100 * b[i].mean():.1f} %, right {mine:.1f}, wettest {rain:.1f}"
                    if name not in ("shut, no layer", list(arms)[0]) and region in ("all", "England and Wales"):
                        for other, x in (("shut with no layer", base), ("by warmth", today)):
                            gain = [right(b[j], mapped[j], wet[j])[0] - right(x[j], mapped[j], wet[j])[0] for d in draws for j in [d[here[d]]]]
                            text += f", more right than {other} by {np.round(np.percentile(gain, [5, 95]), 1).tolist()}"
                    told.append(text)
                print(f"{road}, seed {seed}, tight ground {name}: " + "; ".join(told))


if __name__ == "__main__":
    {"grow": grow, "streams": streams, "score": score, "leaks": leaks}[sys.argv[1]](*sys.argv[2:])
