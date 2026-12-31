"""A gate for any rule of floodplain water: is the plain as wet or dry as its own rain, where soils are not? (plain_gate.yaml, issue #4). Build pits only. After the geographer's pits_class.py and plain_rain.py.

uv run python experiments/plain_gate.py STORE KINDS.npy LANDIS_FOLDER     wold's default, and one depth everywhere for scale; half a minute"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from pits_gley import ahead, pits

from wold.engine import Engine, Places
from wold.engine.site import _places
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch, load_manifest

BRITAIN, WET_M, LOW_M, MOST, YEARS = (0, 0, 660_000, 1_230_000), 0.5, 10.0, 400, 8
BANDS = ((500, 600), (600, 650), (650, 700), (700, 750), (750, 800), (800, 1000), (1000, 1600), (1600, 4000))  # mm of rain a year
DRY, RAINY, APART, LEAST = 650, 800, 0.30, 1 / 3  # the mark: wet shares under DRY and over RAINY no further apart than APART, and no band of rain with less than LEAST wet
WINTER = [11, 0, 1, 2]

Depth = Callable[[Places, dict], np.ndarray]  # places and their fields to depth to water, m, (places, 12), on their floodplain


@dataclass
class Gate:
    places: Places
    fields: dict
    rain: np.ndarray
    high: np.ndarray  # over LOW_M above the sea
    km2: np.ndarray  # floodplain each square stands for; 0 for squares taken only for their pits
    pit: np.ndarray  # square of each pit
    gleyed: np.ndarray  # within 40 cm
    patch: np.ndarray  # 20 km square of each pit
    at: np.ndarray  # row and column of each square


def ground(store: str, kinds: str, landis: str) -> Gate:
    """Floodplain off mapped peat: up to MOST squares a rain band, drawn at random, and every square with a build pit whose own 50 m pixel is floodplain."""
    m, f = load_manifest(store, "open"), fetch(BRITAIN, "open", store).fields
    h = [c["name"] for c in m["classes"]].index("floodplain")
    land = np.nansum(f["site_fraction[class]"][..., 1:], -1)
    area = np.nan_to_num(f["site_fraction[class]"][..., h])
    rain, peat = f["pr"].sum(-1), f["superficial_class"] == SUPERFICIAL.index("peat")
    ok = (land > 0.05) & (area > 0) & ~peat & np.isfinite(rain) & np.isfinite(f["bedrock_class"])
    own = np.load(kinds, mmap_mode="r")
    found = []
    for r in pits(Path(landis), "build"):
        e, n = r["EASTING"], r["NORTHING"]
        if str(r["SUBGROUP"]).split(".")[0] in ("9", "10") or r["DISTURBED"] == "Y" or r["DGLEY"] is None:
            continue
        i, j = 1229 - int(n // 1000), int(e // 1000)
        if 0 <= i < 1230 and 0 <= j < 660 and ok[i, j] and own[int((BRITAIN[3] - n) // 50), int(e // 50)] == h:
            found.append((i, j, r["DGLEY"] <= 40, int(e // 20_000) * 1000 + int(n // 20_000)))
    found, rng, at, km2 = np.array(found), np.random.default_rng(4), [], []
    for a, b in BANDS:
        q = np.argwhere(ok & (area / np.maximum(land, 1e-9) > 0.02) & (rain >= a) & (rain < b))
        k = q[rng.permutation(len(q))[:MOST]]
        at.append(k)
        km2.append(area[tuple(k.T)] * area[tuple(q.T)].sum() / area[tuple(k.T)].sum())
    squares, pit = np.unique(found[:, :2], axis=0, return_inverse=True)
    n = sum(map(len, at))
    at = np.concatenate([*at, squares])
    p, g = _places(((store, str(k), m, {key: v[r, c] for key, v in f.items()}) for k, (r, c) in enumerate(at)), "named", "mapped")
    return Gate(replace(p, to_channel=np.full(len(at), 275.0)), g, g["pr"].sum(-1), g["elevation"] > LOW_M, np.r_[np.concatenate(km2), np.zeros(len(squares))], n + pit.ravel(), found[:, 2] > 0, found[:, 3], at)


def engine(steps: int | None = None, **options) -> Depth:
    """The engine under grass in the average year, run until it repeats."""

    def depth(p: Places, g: dict) -> np.ndarray:
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", **({"steps": {"off": 1, "simple": steps, "fine": 20, "detailed": 20}} if steps else {}), **options)
        year = {k: np.asarray(g[k], float)[None] for k in ("tas", "pr", "pet")}
        for _ in range(YEARS):
            out = e.year(year)["water_depth"][0]
        return out[:, p.habitats.index("floodplain")]

    return depth


def between(x: np.ndarray, patch: np.ndarray) -> str:
    """The share, and nine in ten of the shares got when whole 20 km squares are drawn again."""
    each, rng = [x[patch == b] for b in np.unique(patch)], np.random.default_rng(0)
    got = [np.concatenate([each[k] for k in rng.integers(len(each), size=len(each))]).mean() for _ in range(1000)]
    return f"{x.mean():4.0%} ({np.quantile(got, 0.05):.0%} to {np.quantile(got, 0.95):.0%}) of {len(x)}"


def show(gate: Gate, name: str, depth: np.ndarray, full: bool = True) -> bool:
    """Prints the table and says if the mark is met."""
    winter = depth[:, WINTER].mean(1)
    wet = winter < WET_M
    share = lambda on: np.average(wet[on], weights=gate.km2[on]) if gate.km2[on].sum() > 0 else np.nan  # noqa: E731
    apart = share(gate.rain < DRY) - share(gate.rain >= RAINY)
    bands = [share((gate.rain >= a) & (gate.rain < b)) for a, b in BANDS]
    met = abs(apart) <= APART, min(bands) >= LEAST
    print(f"\n{name}: {'PASSES' if all(met) else 'FAILS'}. Wet {share(gate.rain < DRY):.0%} under {DRY} mm, {share(gate.rain >= RAINY):.0%} over {RAINY}; {abs(apart) * 100:.0f} points apart, {'within' if met[0] else 'over'} {APART * 100:.0f}. Driest band {min(bands):.0%} wet, {'not under' if met[1] else 'under'} a third."
          f" Chance that a gleyed pit stands wetter than another {ahead(-winter[gate.pit], gate.gleyed):.2f}")  # fmt: skip
    if full:
        for a, b in BANDS:
            on = (gate.rain >= a) & (gate.rain < b) & (gate.km2 > 0)
            o = np.argsort(winter[on])
            c = np.cumsum(gate.km2[on][o]) / gate.km2[on].sum()
            print(f"  {a:4d} to {b:4d} mm {gate.km2[on].sum():6.0f} km2  wet {share(on):4.0%}  winter water, middle {winter[on][o][np.searchsorted(c, 0.5)]:.2f} m")
    for what, on in (("under 10 m", ~gate.high), ("over 10 m", gate.high)):
        print(f"  {what:11s} wet {share(on & (gate.rain < DRY)):.0%} and {share(on & (gate.rain >= RAINY)):.0%}")
    return all(met)


def soils(gate: Gate) -> None:
    rain, high = gate.rain[gate.pit], gate.high[gate.pit]
    for what, on in (("all", np.ones(len(rain), bool)), ("under 10 m", ~high), ("over 10 m", high)):
        print(f"  pits {what:11s} gleyed under {DRY} mm {between(gate.gleyed[on & (rain < DRY)], gate.patch[on & (rain < DRY)])}; over {RAINY} {between(gate.gleyed[on & (rain >= RAINY)], gate.patch[on & (rain >= RAINY)])}")


    for a, b in BANDS:
        on = (rain >= a) & (rain < b)
        print(f"    {a:4d} to {b:4d} mm: {gate.gleyed[on].mean():.0%} of {on.sum()}")


def main(store: str, kinds: str, landis: str) -> None:
    gate = ground(store, kinds, landis)
    print(f"{(gate.km2 > 0).sum()} squares for {gate.km2.sum():.0f} km2 of floodplain off mapped peat; {len(gate.pit)} build pits on it")
    soils(gate)
    show(gate, "wold's default", engine()(gate.places, gate.fields))
    show(gate, "held_floodplain off", engine(held_floodplain=False)(gate.places, gate.fields), full=False)
    for what, depth in (("0.49 m everywhere", 0.49), ("10 m everywhere", 10.0)):
        show(gate, what, np.full((len(gate.rain), 12), depth), full=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
