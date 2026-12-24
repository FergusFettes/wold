"""Peat that grows on wold's own water, from bare mineral soil (experiments/bog_growth.yaml, bog_history.yaml, peat_nation.yaml).

Known to be wrong: bogs begin thousands of years too early, and flat ground under much rain grows 5 to 20 m."""

from dataclasses import replace

import numpy as np

from ..engine import Engine, Places
from ..engine.params import CANOPY, COVER_TEXTURE

START = 11_700  # years before 1950
DENSITY, FRESH = 128.0, 50.0  # kg/m3, of peat and of litter
OXIC, ROT = 0.0215, 1e-4  # rot a year at 10 degC, above the water and in it
LITTER_K, SEDGE_K = 0.22, 0.57  # rot of a year's litter at first, a year: bog plants, and sedges
DROWNED, FADE_M = 0.3, 0.3  # rot at the water over the best rate, and the depth under it in which that falls by e: Frolking et al. 2010, eq. 9
SOIL_M, LITTER_M, BOG_M = 0.5, 0.3, 0.1  # m: soil at the start, the depth litter gathers in, and the peat that makes a bog
REACH_M = 1.0  # prior: peat this deep stands over the water that feeds a fen, and lives on rain as a bog
SPREAD = 0.3  # prior: swing of a month's rain, of its log
EVERY, YEARS = 100, 20  # years between moves of the ground, and years of water worked for each (checks/SCORECARDS.md, 0.7)


def made(tas):
    """Peat plants add, m a year, from the year's mean warmth."""
    return 0.06006 * np.maximum(tas, 0) ** 1.134 / DENSITY


def warmth(tas):
    """Rot over that at 10 degC."""
    return np.where(tas < -4, 0, np.where(tas > 5, 2.2 ** ((tas - 10) / 10), 2.2**-0.5 * 3.7 ** ((tas - 5) / 10)))


def thicken(peat, water, tas, years, sedge=False, rot=ROT, drowned=False):
    """Peat depth, m, after `years` with the water at `water` m down, one value for each of some years first. Litter rots slower the more it has
    rotted, dm/dt = -k m^2 / m0, until the water covers it. Litter and rot are averaged over the years and not the water, for they fall off so fast
    with depth that wet years bring most of the peat. `drowned`: litter rots on under the water until it is buried, which in peat that grows with its water
    comes to the same as water DROWNED x FADE_M deeper."""
    rots = np.where(water > np.maximum(peat, LITTER_M), OXIC, rot).mean(0) * warmth(tas)
    litter = made(tas) * DENSITY
    gain = (litter * np.exp(-np.where(sedge, SEDGE_K, LITTER_K) * FRESH * (water + DROWNED * FADE_M * drowned) / np.maximum(litter, 1e-9))).mean(0) / DENSITY
    return np.maximum(peat * np.exp(-rots * years) + gain * -np.expm1(-rots * years) / rots, 0)


def ground(peat, bare, texture):
    """Soil depth and texture where `peat` m of peat lies over mineral soil."""
    on = peat >= BOG_M
    return {"soil_depth": np.where(on, np.maximum(peat, LITTER_M), bare)[..., None], "texture": np.where(on[..., None], COVER_TEXTURE["peat"], texture)}


def weather(climate: dict, runs: int, rng) -> dict:
    """One year drawn from a climate's averages: the same swing of rain for every place and run."""
    wet = np.exp(rng.normal(0, SPREAD, 12) - SPREAD**2 / 2)
    return {v: np.broadcast_to(a * (wet if v == "pr" else 1), (runs, *a.shape[-2:])) for v, a in climate.items()}


def _kept(age: int, every: int) -> bool:
    return (age - every) % 100 == 0


def bogs(p: Places, climate, runs: int = 1, every: int = EVERY, years: int = YEARS, seed: int = 0, drowned: bool = False, **engine):
    """Peat, m, on open ground at each hundred years from START to today, (times, runs, places), and the water lost, mm. `climate(age)` gives the
    averages of a time by name, (places, 12) or (runs, places, 12). `p` has one habitat."""
    e = Engine(p, ["detailed"] * runs, ["simple"] * runs, ["off"] * runs, cover="grass", **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])  # grass where no crowns stand
    peat, rng, out = np.zeros((runs, len(p.names))), np.random.default_rng(seed), []
    for age in range(START, 0, -every):
        k = climate(age)
        water = np.stack([e.year(weather(k, runs, rng))["water_depth"][:, :, 0].mean(-1) for _ in range(years)])
        peat = thicken(peat, water, k["tas"].mean(-1), every, drowned=drowned)
        e.reshape(bog=(peat >= BOG_M)[..., None], **ground(peat, SOIL_M, p.texture))
        if _kept(age, every):
            out.append(peat)
    return np.stack(out), float(np.abs(e.residual()).max())


def fens(p: Places, climate, runs: int = 1, every: int = EVERY, years: int = YEARS, seed: int = 0, drowned: bool = False, **engine):
    """As `bogs`, on floodplain that is fen from the start: sedge litter, and the engine's fen rule for its floor and its feed. Peat over REACH_M goes
    on as a bog, and sheds water down the slope of its own dome. Where fens lie is the caller's to say."""
    shape = (len(p.names), 1)
    q = Places(p.names, ["floodplain"], np.ones(shape), np.full(shape, SOIL_M), np.full(shape, 0.5), np.zeros(shape), np.full(shape, "silt_loam"),
               to_channel=p.to_channel, fen=np.ones(shape[0], bool), bog=np.zeros(shape, bool), slope=np.zeros(shape))
    e = Engine(q, ["detailed"] * runs, ["simple"] * runs, ["off"] * runs, cover="grass", sea_floor=False, **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    peat, rng, out = np.zeros((runs, shape[0])), np.random.default_rng(seed), []
    for age in range(START, 0, -every):
        k = climate(age)
        water = np.stack([e.year(weather(k, runs, rng))["water_depth"][:, :, 0].mean(-1) for _ in range(years)])
        peat = thicken(peat, water, k["tas"].mean(-1), every, sedge=peat < REACH_M, drowned=drowned)
        e.places = replace(e.places, slope=(np.maximum(peat - REACH_M, 0) / (2 * p.to_channel))[..., None])
        e.reshape(bog=(peat >= REACH_M)[..., None], **ground(peat, SOIL_M, "silt_loam"))
        if _kept(age, every):
            out.append(peat)
    return np.stack(out)
