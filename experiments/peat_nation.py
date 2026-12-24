"""wold's peat over all Britain, 11,700 years at 1 km (peat_nation.yaml).

uv run python experiments/peat_nation.py prepare STORE LINES IN.npz     WOLD_RAW_PATH set; what the run reads, with no raw map in it
uv run python experiments/peat_nation.py clock IN.npz century|month     ground moved every century against every ten years, 400 squares
uv run python experiments/peat_nation.py run IN.npz OUT.npz PROCESSES STEPS   both arms, bogs and fens"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from bog_growth import DENSITY, FRESH, LITTER_K, OXIC, ROTS, made, warmth
from bog_history import SEDGE_K, START, grow
from bog_start import BOG_M, LITTER_M, SOIL_M, places
from past_climate import KYR, Past, changes
from past_ground import BRITAIN
from scipy.ndimage import distance_transform_edt, map_coordinates

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.engine.params import CANOPY, COVER_TEXTURE
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.store import fetch

COARSE, BLOCK = 20_000, 500  # m between points where the climate's change is worked out; squares a process takes at once
EVERY, YEARS = 100, 20  # the ground moves once a century, by the water of twenty of its years
FLOODPLAIN = 2
REACH_M = 1.0  # prior: peat this deep stands over the water that feeds a fen, and lives on rain as a bog
KEYS = ("area", "soil_depth", "height", "wetness", "to_channel", "slope", "tight", "texture")


def prepare(store: str, lines: str, out: str) -> None:
    f, raw = fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    share = f["site_fraction[class]"]
    at = np.argwhere(np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (share[..., 1:].sum(-1) > 0))
    p, k = places(store, at[:, 0], at[:, 1], lines)
    sun = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float)))[at[:, 0], at[:, 1]]
    lost = ~np.isfinite(sun).all(-1)
    sun[lost] = k["pet"][lost]
    gx, gy = (np.arange(0, m + COARSE, COARSE, float) for m in (BRITAIN[2], BRITAIN[3]))
    x, y = (v.ravel() for v in np.meshgrid(gx, gy))
    warm, rain, pet = (v.reshape(*v.shape[:2], len(gy), len(gx)) for v in changes(x, y, raw))
    far = ~np.isfinite(np.stack([warm, rain, pet])).all((0, 1, 2))  # out at sea, beyond the model's land
    near = distance_transform_edt(far, return_distances=False, return_indices=True)
    warm, rain, pet = (v[..., near[0], near[1]] for v in (warm, rain, pet))
    np.savez_compressed(out, at=at, **{f"p_{n}": getattr(p, n) for n in KEYS}, **{f"k_{n}": v.astype("f4") for n, v in k.items()}, k_sun=sun.astype("f4"),
                        warm=warm, rain=rain, evap=pet, floodplain=np.nan_to_num(share[at[:, 0], at[:, 1], FLOODPLAIN]))
    print(f"{len(at):,} squares; {lost.sum()} without the grids of sun and wind take Thornthwaite's evaporation; floodplain on {(share[at[:, 0], at[:, 1], FLOODPLAIN] > 0.01).mean():.0%}")


def take(z, s):
    """The ground and climate of squares `s`: Places, and `at(age)` giving climate by arm (warmth, sun), (2, places, 12)."""
    p = Places([str(i) for i in s], ["lower_slope"], bog=np.zeros(len(s), bool), **{n: z[f"p_{n}"][s] for n in KEYS})
    past = Past.__new__(Past)
    rows, cols = ((1229 - z["at"][s, 0]) * 1000 + 500) / COARSE, (z["at"][s, 1] * 1000 + 500) / COARSE
    grid = lambda v: np.array([[map_coordinates(v[a, m], [rows, cols], order=1, mode="nearest") for m in range(12)] for a in range(len(KYR))])  # noqa: E731
    past.warm, past.rain, past.pet = grid(z["warm"]), grid(z["rain"]), grid(z["evap"])
    past.now = {"tas": z["k_tas"][s].astype(float), "pr": z["k_pr"][s].astype(float), "pet": np.stack([z["k_pet"][s], z["k_sun"][s]]).astype(float)}

    def at(age):
        return {n: np.broadcast_to(v, (2, len(s), 12)) for n, v in past.at(age).items()}

    return p, at


def fens(p, climate, every=EVERY, years=YEARS, seed=0, spread=0.3, **engine):
    """Peat, m, on floodplain that is fen from the start: (times, arms, places). As `bog_history.grow`, with sedge litter and the fen rule's
    floor and feed; over REACH_M of peat it is a bog, and sheds water down the slope of its own dome."""
    n, shape = 2, (len(p.names), 1)
    q = Places(p.names, ["floodplain"], np.ones(shape), np.full(shape, SOIL_M), np.full(shape, 0.5), np.zeros(shape), np.full(shape, "silt_loam"), to_channel=p.to_channel, fen=np.ones(shape[0], bool), bog=np.zeros(shape, bool), slope=np.zeros(shape))
    e = Engine(q, ["detailed"] * n, ["simple"] * n, ["off"] * n, cover="grass", sea_floor=False, **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    peat, rng, out = np.zeros((n, shape[0])), np.random.default_rng(seed), []
    for age in range(START, 0, -every):
        k = climate(age)
        tas, z = k["tas"].mean(-1), []
        for _ in range(years):
            wet = np.exp(rng.normal(0, spread, 12) - spread**2 / 2)
            z.append(e.year({v: k[v] * (wet if v == "pr" else 1) for v in k})["water_depth"][:, :, 0].mean(-1))
        z = np.stack(z)
        rots = np.where(z > np.maximum(peat, LITTER_M), OXIC, ROTS["clymo"]).mean(0) * warmth(tas)
        litter = made(tas) * DENSITY
        gain = (litter * np.exp(-np.where(peat >= REACH_M, LITTER_K, SEDGE_K) * FRESH * z / np.maximum(litter, 1e-9))).mean(0) / DENSITY
        peat = np.maximum(peat * np.exp(-rots * every) + gain * -np.expm1(-rots * every) / rots, 0)
        bog = peat >= BOG_M
        e.places = replace(e.places, slope=(np.maximum(peat - REACH_M, 0) / (2 * p.to_channel))[..., None])
        e.reshape(soil_depth=np.where(bog, np.maximum(peat, LITTER_M), SOIL_M)[..., None], texture=np.where(bog[..., None], COVER_TEXTURE["peat"], "silt_loam"), bog=(peat >= REACH_M)[..., None])
        if (age - every) % 100 == 0:
            out.append(peat)
    return np.stack(out)


RUNS = {"warmth": (0.0, None), "sun": (0.0, None)}


def one(args):
    path, s, steps = args
    z = np.load(path)
    p, at = take(z, s)
    bog, lost = grow(p, at, RUNS, every=EVERY, water_years=YEARS, **month(steps))
    f, plain = np.zeros(bog.shape, "f4"), np.flatnonzero(z["floodplain"][s] > 0.01)
    if len(plain):
        q, at = take(z, s[plain])
        f[:, :, plain] = fens(q, at, **month(steps))
    return s, bog.astype("f4"), f, lost


def run(path: str, out: str, processes: str, steps: str) -> None:
    n, t = len(np.load(path)["at"]), time.time()
    order = np.random.default_rng(0).permutation(n)
    peat = {k: np.zeros((START // 100, 2, n), "f4") for k in ("bog", "fen")}
    with ProcessPoolExecutor(int(processes)) as pool:
        for i, (s, b, f, lost) in enumerate(pool.map(one, [(path, np.sort(order[j:j + BLOCK]), int(steps)) for j in range(0, n, BLOCK)])):
            assert lost < 1e-6
            peat["bog"][..., s], peat["fen"][..., s] = b, f
            if i % 40 == 0:
                print(f"{i * BLOCK:,} of {n:,} squares, {time.time() - t:.0f} s", flush=True)
    z = np.load(path)
    np.savez_compressed(out, at=z["at"], floodplain=z["floodplain"], arms=list(RUNS), age=np.arange(START - 100, -1, -100), **{k: np.round(v * 100).astype("u2") for k, v in peat.items()})
    print(f"done in {time.time() - t:.0f} s")


def month(steps):
    """The engine's options for a month in `steps` steps."""
    return {"steps": STEPS | {"detailed": steps, "simple": steps}, "level": "mean" if steps < 20 else "start"}


def timed(args):
    path, every, years, seed, steps = args
    z, t = np.load(path), time.time()
    p, at = take(z, np.sort(np.random.default_rng(3).permutation(len(z["at"]))[:400]))
    return grow(p, at, RUNS, every=every, water_years=years, seed=seed, **month(steps))[0], time.time() - t


CLOCKS = {  # years between moves of the ground, years of water at each, weather, steps a month; the first is the truth
    "century": ((10, 10, 0, 20), (10, 10, 1, 20), (10, 3, 0, 20), (100, 20, 0, 20), (100, 10, 0, 20), (100, 10, 1, 20), (100, 5, 0, 20)),
    "finer": ((100, 20, 0, 40), (100, 20, 0, 20), (100, 20, 0, 80)),
    "month": ((100, 20, 0, 20), (100, 20, 0, 10), (100, 20, 0, 4), (100, 20, 0, 2), (100, 20, 1, 4)),
}


def clock(path: str, which: str) -> None:
    ways = [(path, *w) for w in CLOCKS[which]]
    with ProcessPoolExecutor(len(ways)) as pool:
        got = list(pool.map(timed, ways))
    truth = got[0][0]
    for (_, every, years, seed, steps), (peat, s) in zip(ways, got, strict=True):
        a, b = peat[-1] >= BOG_M, truth[-1] >= BOG_M
        both, first = a & b, lambda v: START - 100 * (v >= BOG_M).argmax(0)
        off = np.abs(peat[-1][both] / truth[-1][both] - 1)
        print(f"every {every}, {years} years of water, weather {seed}, {steps} steps a month: {s:.0f} s; bogs {a.mean(1).round(3)} for {b.mean(1).round(3)}, alike {np.mean(a == b):.1%}; depth {np.median(peat[-1][a]):.2f} m, off by {np.median(off):.1%}, nine in ten under {np.quantile(off, 0.9):.1%}; start off by {np.quantile(np.abs(first(peat) - first(truth))[both], 0.9):.0f} years at nine in ten", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "clock": clock, "run": run}[sys.argv[1]](*sys.argv[2:])
