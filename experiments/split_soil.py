"""Soil over a layer shallower than its foot: water collecting in the wrong place, and roots losing their store, told apart. Synthetic, and the build pits (split_soil.yaml, issue 141).

uv run python experiments/split_soil.py months|roots|both|days     each under a minute
uv run python experiments/split_soil.py pits STORE LINES LANDIS_FOLDER ARM     a minute an arm, of whole, spill, split, both; paths as perched.py"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
from spill_last import MONTH, by_day, demand

from wold.engine import Engine, Places
from wold.engine.core import STEPS

ONE, PAN_M, SOIL_M, NAMES = np.ones((1, 1)), 0.35, 1.36, "J F M A M J J A S O N D".split()
CLIMATES, LEAKS = ((642, 520), (900, 500), (2346, 430)), (0.2, 1.0)
OPTIONS = {"whole": {}, "spill": {"spill_last": True}, "split": {"split_soil": True}, "both": {"spill_last": True, "split_soil": True}}
ROOTS = {"by root share": lambda e: e.top_roots, "none below": lambda e: 1.0, "evenly with depth": lambda e: e.cap_top / e.cap}


def engine(leak, soil="clay_loam", deep=SOIL_M, cover="grass", steps=20, roots="by root share", **how):
    p = Places(["a"], ["lower_slope"], ONE, deep * ONE, 20 * ONE, 0 * ONE, np.full((1, 1), soil), to_channel=np.array([130.0]), slope=0.03 * ONE, perch=PAN_M * ONE, perch_leak=leak * ONE)
    e = Engine(p, ["simple"], ["simple"], ["off"], cover=cover, steps=STEPS | {"simple": steps}, **how)
    e.top_roots = np.broadcast_to(np.asarray(ROOTS[roots](e), float), e.top_roots.shape).copy()
    return e


def year(e, rain, asks, years=8):
    """Depth to water by month, m; evaporation, and what plants ask, mm in the year; water stored below the layer at each month's end."""
    sky = {"tas": np.full((1, 1, 12), 8.0), "pr": np.full((1, 1, 12), rain / 12), "pet": demand(asks)[None, None]}
    for _ in range(years):
        out = e.year(sky, keep=True)
    assert np.abs(e.residual()).max() < 1e-7
    m = out["months"]
    return out["water_depth"][0, 0, 0], m["evap"].sum(), m["want"].sum()


def told(d):
    on = d < PAN_M - 0.01
    return "all year" if on.all() else "never" if not on.any() else " ".join(n if q else "." for n, q in zip(NAMES, on, strict=True))


def months():
    print("months whose mean water lies within the layer's depth, 20 steps a month. whole: as it is; split: the option; cut: the soil ends at the layer, so roots lose what lies below")
    for rain, asks in CLIMATES:
        for leak in LEAKS:
            for name, deep, how in (("whole", SOIL_M, {}), ("split", SOIL_M, {"split_soil": True}), ("cut", PAN_M, {})):
                print(f"  {rain} mm, leak {leak}, {name:6s} {told(year(engine(leak, deep=deep, **how), rain, asks)[0])}")
    print("split, by where roots drink")
    for rain, asks in CLIMATES[:2]:
        for leak in LEAKS:
            for roots in ROOTS:
                print(f"  {rain} mm, leak {leak}, {roots:18s} {told(year(engine(leak, roots=roots, split_soil=True), rain, asks)[0])}")


def roots():
    print("a year's evaporation, mm, and its share of what plants ask; months with water within the layer's depth")
    for cover in ("grass", "forest"):
        for soil in ("sandy_loam", "clay_loam", "clay"):
            for rain, asks in ((550, 620), *CLIMATES[:2]):
                for leak in LEAKS:
                    row = []
                    for deep, how in ((SOIL_M, {}), (SOIL_M, {"split_soil": True}), (PAN_M, {})):
                        d, e, want = year(engine(leak, soil, deep, cover, **how), rain, asks)
                        row.append(f"{e:4.0f} {e / want:4.0%} {(d < PAN_M - 0.01).sum():2d}")
                    print(f"  {cover:6s} {soil:10s} {rain}/{asks} leak {leak}   whole {row[0]}   split {row[1]}   cut {row[2]}")


def both():
    print("the two options together: depth in December to February, m, and months within the layer's depth, at 4, 20 and 320 steps a month")
    for soil in ("clay_loam", "clay"):
        for rain, asks in CLIMATES:
            for leak in LEAKS:
                for name, how in OPTIONS.items():
                    got = [year(engine(leak, soil, steps=n, **how), rain, asks)[0] for n in (4, 20, 320)]
                    print(f"  {soil:9s} {rain} leak {leak} {name:5s}", "  ".join(f"{d[[11, 0, 1]].mean():5.2f} {(d < PAN_M - 0.01).sum():2d}" for d in got))


def _days(job):
    soil, cover, leak, seed = job
    rain, asks, years, spin = 642, 520, 14, 2
    from spill_last import WET, showers

    WET[rain] = 0.45
    of, pr = np.repeat(np.arange(12), MONTH), showers(rain, years, seed)
    pet, out = np.tile((demand(asks) / MONTH)[of], years), []
    for how in OPTIONS.values():
        with by_day():
            e = engine(leak, soil, cover=cover, steps=2, **how)
            *_, deep = e._run(*(v[None, None] for v in (np.full(pet.shape, 8.0), pr, pet)))
        assert np.abs(e.residual()).max() < 1e-7
        wet = deep[0, 0, 0].reshape(years, 365)[spin:] < PAN_M / 2  # the ground over the layer more than half full
        out.append((wet.sum(1).mean(), wet[:, of >= 9].sum(1).mean()))
    return out


def days():
    print("642 mm in showers by the day: days a year with the ground over the layer more than half full, and those of October to December; four draws of 12 years")
    jobs = [(s, c, q) for s in ("clay_loam", "clay") for c in ("grass", "forest") for q in LEAKS]
    with ProcessPoolExecutor(4) as pool:
        got = np.array(list(pool.map(_days, [(*j, seed) for j in jobs for seed in range(4)]))).reshape(len(jobs), 4, len(OPTIONS), 2)
    for (s, c, q), v in zip(jobs, got, strict=True):
        print(f"  {s:9s} {c:6s} leak {q}  ", "  ".join(f"{n} {x[0]:3.0f} {x[1]:2.0f}" for n, x in zip(OPTIONS, v.mean(0), strict=True)))


def pits(store, lines, folder, arm):
    import perched

    print("arm:", arm)
    with patch.object(perched, "Engine", partial(Engine, **OPTIONS[arm])):
        perched.main_pits(store, lines, folder)


if __name__ == "__main__":
    {f.__name__: f for f in (months, roots, both, days, pits)}[sys.argv[1]](*sys.argv[2:])
