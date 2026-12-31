"""Soil over a layer that takes back at once what roots drew: does solving it within the step mend uneven rain on clay? And how far do grass's own roots move wet months? Synthetic (take_back.yaml, issue 141).

uv run python experiments/take_back.py steps|plain|balance|cost|grass     each about a minute or less
uv run python experiments/take_back.py pits STORE LINES LANDIS_FOLDER     the build pits with all three options, to set beside split_soil.py pits ... both"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
from spill_last import demand
from split_soil import NAMES, ONE, PAN_M, engine

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.engine.params import VALUE

SPILL, SPLIT, EVEN = {"spill_last": True}, {"spill_last": True, "split_soil": True}, {"spill_last": True, "within_step": True}
ALL = SPLIT | EVEN
GRASS = 0.943  # temperate grassland, Jackson et al. 1996, table 1; the engine has 0.966, temperate deciduous forest, under every cover
M = np.arange(12)
RAINS = {"even": np.ones(12), "every other month": 2.0 * (M % 2 == 0), "the months between": 2.0 * (M % 2 == 1), "every third month": 3.0 * (M % 3 == 0)}


def layered(leak, soil, steps, perch=PAN_M, **how):
    """`split_soil.engine` with the soil in two layers, as the pits have it."""
    p = Places(["a"], ["lower_slope"], ONE, 1.36 * ONE, 20 * ONE, 0 * ONE, np.full((1, 1), soil), to_channel=np.array([130.0]), slope=0.03 * ONE, perch=perch * ONE, perch_leak=leak * ONE)
    return Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", steps=STEPS | {"detailed": steps}, **how)


def year(e, rain, asks, years=8):
    """Depth to water by month, m; `rain` mm by month."""
    sky = {"tas": np.full((1, 1, 12), 8.0), "pr": rain[None, None], "pet": demand(asks)[None, None]}
    for _ in range(years):
        out = e.year(sky, keep=True)
    assert np.abs(e.residual()).max() < 1e-7
    return out


def wet(out):
    return int((out["water_depth"][0, 0, 0] < PAN_M - 0.01).sum())


def _steps(job):
    soil, leak, name, how = job
    got = [year(engine(leak, soil, steps=n, **how), 75 * RAINS[name], 500)["water_depth"][0, 0, 0] for n in (4, 8, 20, 80, 320)]
    return [int((d < PAN_M - 0.01).sum()) for d in got]


def steps():
    print("months with water within the layer's depth at 4, 8, 20, 80 and 320 steps a month; 900 mm of rain, 500 asked, layer at 0.35 m of 1.36, grass. spill_last and split_soil, then with within_step")
    jobs = [(s, q, r, h) for s in ("clay", "clay_loam") for q in (0.05, 0.2, 1.0) for r in RAINS for h in (SPLIT, ALL, SPILL, EVEN)]
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(_steps, jobs, chunksize=4))
    for i in range(0, len(jobs), 4):
        s, q, r, _ = jobs[i]
        print(f"  {s:9s} leak {q:<4} {r:18s} split: {got[i]} evenly {got[i + 1]}   whole: {got[i + 2]} evenly {got[i + 3]}")
    for name, k in (("split", 0), ("whole", 2)):
        for j, how in ((k, "as it is"), (k + 1, "within_step")):
            v = np.array(got[j::4])
            print(f"  {name}, {how}: 4 steps lie up to {np.abs(v[:, 0] - v[:, -1]).max()} months from 320, 20 steps up to {np.abs(v[:, 2] - v[:, -1]).max()}")
    far = max(np.abs(np.where(a < 1, a - b, 0)).max() for s, q, r, h in jobs if h is SPLIT for a, b in [[year(engine(q, s, steps=320, **k), 75 * RAINS[r], 500)["water_depth"][0, 0, 0] for k in (SPLIT, ALL)]])
    print("  soil in two layers, leak 0.04, split_soil: the sum over months of the miss in depth against 320 steps, m, depths over 1 m cut to 1, at 4 and 20 steps; as it is, then within_step")
    miss = []
    for soil in ("clay_loam", "clay"):
        for perch in (0.2, 0.35, 0.55):
            for rain, asks in ((642, 520), (900, 500)):
                for name in ("even", "every other month"):
                    d = [np.minimum(year(layered(0.04, soil, n, perch, **how), rain / 12 * RAINS[name], asks)["water_depth"][0, 0, 0], 1) for how in (SPLIT, ALL) for n in (4, 20, 320)]
                    miss.append([np.abs(d[i + k] - d[i + 2]).mean() for i in (0, 3) for k in (0, 1)])
                    print(f"  {soil:9s} layer {perch:<4} {rain} {name:17s} " + "   ".join(f"{np.abs(d[i] - d[i + 2]).sum():.2f} {np.abs(d[i + 1] - d[i + 2]).sum():.2f}" for i in (0, 3)))
    print("  mean miss in a month, m:", np.mean(miss, 0).round(3))
    print(f"  at 320 steps the two stand at most {far:.3f} m apart in months with water within 1 m")


def _plain(job):
    soil, wide, rain, hab, leak = job
    out = []
    for how, n in ((EVEN, 1280), ({}, 4), (SPILL, 4), (EVEN, 4)):
        p = Places(["a"], [hab], ONE, 1.5 * ONE, 3 * ONE, 0 * ONE, np.full((1, 1), soil), to_channel=np.array([130.0]), slope=0.03 * ONE, plain_m=np.array([wide]))
        out.append(year(Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": n}, **how), rain, 500, 4)["water_depth"][0, 0, 0])
    return [np.abs(d - out[0]).mean() for d in out[1:]]


def plain():
    print("held floodplain with no layer: mean miss by month at 4 steps against 1,280, m: as it is, spill_last, within_step")
    rains = {"even": 75 * RAINS["even"], "250 mm every third": 250.0 * (M % 3 == 0), "winter wet": 75 * (1 + 0.6 * np.cos(2 * np.pi * M / 12))}
    keys = [(s, w, r) for r in rains for s in ("clay", "clay_loam", "loam", "sand") for w in (30.0, 150.0, 400.0)]
    with ProcessPoolExecutor(4) as pool:
        got = np.array(list(pool.map(_plain, [(s, w, rains[r], "floodplain", 0) for s, w, r in keys], chunksize=3)))
    for (s, w, r), v in zip(keys, got, strict=True):
        print(f"  {r:19s} {s:9s} {w:3.0f} m  {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}")
    print("  mean of all", got.mean(0).round(3), " worst", got.max(0).round(3), f" worse than as it is by over 0.005 m: {(got[:, 2] > got[:, 0] + 0.005).sum()} of {len(got)}")


def _tried(seed):
    r, worst, n = np.random.default_rng(seed), 0.0, 60
    size = (n, 3)
    p = Places([str(i) for i in range(n)], ["lower_slope", "floodplain", "mid_slope"], np.full(size, 1 / 3), 10 ** r.uniform(-2, 0.7, size), r.uniform(0.1, 30, size), 0 * np.ones(size),
               r.choice(["clay", "clay_loam", "loam", "sand", "silt_loam"], size), to_channel=10 ** r.uniform(1, 3, n), slope=r.uniform(0, 0.5, size), plain_m=10 ** r.uniform(1, 3, n),
               perch=10 ** r.uniform(-2, 0.5, size), perch_leak=10 ** r.uniform(-6, 2, size), bog=r.random(n) < 0.2)
    stores = ("soil", "subsoil", "snow", "held")
    for level in ("simple", "detailed"):
        for steps in (1, 4, 20):
            for more in ({}, {"split_soil": True}, {"split_soil": True, "pressure_leak": True}, {"downhill": True}, {"passes": 2.0}, {"level": "start"}):
                e = Engine(p, [level], ["simple"], ["off"], cover="grass", steps=STEPS | {level: steps}, **EVEN, **more)
                for _ in range(3):
                    out = e.year({"tas": np.full((1, n, 12), 6.0), "pr": r.gamma(0.4, 250, (1, n, 12)), "pet": r.uniform(0, 150, (1, n, 12))}, keep=True)
                worst = max(worst, np.abs(e.residual()).max())
                assert np.isfinite(out["water_depth"]).all() and out["water_depth"].min() > -1e-9 and min(e.state[k].min() for k in stores) > -1e-9
                assert all((e.state[k] <= e._holds(k) + 1e-6).all() for k in ("soil", "subsoil"))
    return worst


def balance():
    with ProcessPoolExecutor(4) as pool:
        print(f"drawn ground and rain, {8 * 60 * 3 * 36} runs of three years: books out by {max(pool.map(_tried, range(8))):.1e} mm at most; no store under nothing or over full")


def cost():
    r, n = np.random.default_rng(0), 4000
    size, none = (n, 1), np.zeros((n, 1))
    for soil in ("clay", "clay_loam"):
        p = Places([str(i) for i in range(n)], ["lower_slope"], np.ones(size), 1.36 + none, 20 + none, none, np.full(size, soil), to_channel=np.full(n, 130.0), slope=0.03 + none, perch=0.35 + none, perch_leak=0.2 + none)
        sky = {"tas": np.full((1, n, 12), 8.0), "pr": r.gamma(2, 37.5, (1, n, 12)), "pet": np.broadcast_to(demand(500), (1, n, 12)).copy()}
        for name, how, k in (("split_soil, spill_last, 4 steps", SPLIT, 4), ("with within_step, 4 steps", ALL, 4), ("split_soil, spill_last, 80 steps", SPLIT, 80)):
            e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": k}, **how)
            e.year(sky)
            took = []
            for _ in range(7):
                t = time.perf_counter()
                e.year(sky)
                took.append(time.perf_counter() - t)
            print(f"  {soil:9s} {name:34s} {min(took) / n * 1e6:6.1f} us a place a year")


def grass():
    print("split_soil with both others, 20 steps: months with water within the layer's depth, with forest's roots (0.966) and with grassland's (0.943); evaporation, mm")
    fell = []
    for soil in ("sandy_loam", "clay_loam", "clay"):
        for rain, asks in ((642, 520), (900, 500), (1200, 480)):
            for leak in (0.2, 0.5, 1.0):
                row = []
                for beta in (VALUE["root_beta"], GRASS):
                    with patch.dict(VALUE, root_beta=beta):
                        out = year(engine(leak, soil, **ALL), rain / 12 * np.ones(12), asks)
                    on = out["water_depth"][0, 0, 0] < PAN_M - 0.01
                    row.append((int(on.sum()), "".join(n if q else "." for n, q in zip(NAMES, on, strict=True)), out["months"]["evap"].sum()))
                fell.append(row[0][0] - row[1][0])
                print(f"  {soil:10s} {rain}/{asks} leak {leak}  " + "   ".join(f"{a:2d} {b} {c:4.0f}" for a, b, c in row))
    print(f"  fall in months: mean {np.mean(fell):.1f}, {min(fell)} to {max(fell)}")


def pits(store, lines, folder):
    import perched

    with patch.object(perched, "Engine", partial(Engine, **ALL)):
        perched.main_pits(store, lines, folder)


if __name__ == "__main__":
    {f.__name__: f for f in (steps, plain, balance, cost, grass, pits)}[sys.argv[1]](*sys.argv[2:])
