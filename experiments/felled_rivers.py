"""How much more water do Britain's rivers carry for the felling of its woods? One square of land in twenty, under grass and under woods (felled_rivers.yaml).

uv run python experiments/felled_rivers.py gather STORE SQUARES.npz     STORE: a copy of wold-gb's `natural` folder on disk; read over the web it runs into the server's limit
uv run python experiments/felled_rivers.py SQUARES.npz                  15 s"""

import json
import sys
from pathlib import Path

import numpy as np
from water_books import reduced

from wold.engine import Engine
from wold.engine.core import FLUXES
from wold.engine.params import VALUE
from wold.engine.site import _places
from wold.store import fetch, load_manifest

SETTLE, YEARS = 4, 2
LEAVES = {"grass": 0.0, "broadleaf 0.10": 0.10, "broadleaf 0.175": 0.175, "broadleaf 0.25": 0.25, "conifer 0.30": 0.30}  # share of rain caught: Forest Research (Nisbet 2005), 0.10 to 0.25 for broadleaves; conifers as wold has them, checked at Coalburn
WILD, NOW = (0.5, 0.65, 0.8), 0.13  # share of the land under trees: early farmers' time, a range tried, and today


def gather(store: str, to: str) -> None:
    """One land square in twenty, by lot, with its fields; the manifest goes beside it."""
    got, top = [], 1_230_000
    for a in range(0, 1230, 82):
        f = fetch((0, top - (a + 82) * 1000, 660_000, top - a * 1000), "open", store).fields
        r, c = np.nonzero((np.nansum(np.asarray(f["site_fraction[class]"])[..., 1:], -1) > 0) & np.isfinite(np.asarray(f["pr"]).sum(-1)))
        on = np.random.default_rng(a).random(len(r)) < 0.05
        got.append({"sq": ((r + a) * 660 + c)[on]} | {f"f {k}": np.asarray(v)[r[on], c[on]] for k, v in f.items()})
    np.savez(to, **{k: np.concatenate([g[k] for g in got]) for k in got[0]})
    Path(to).with_suffix(".json").write_text(json.dumps(load_manifest(store, "open")))


def lost(p, g, pet: np.ndarray, share: float) -> np.ndarray:
    """mm a year to the air at each square, in a usual year."""
    was, VALUE["interception"] = VALUE["interception"], share or VALUE["interception"]
    try:
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="forest" if share else "grass", passes=2.0, bog=False)
        air = {"tas": np.asarray(g["tas"], float)[None], "pr": np.asarray(g["pr"], float)[None], "pet": pet[None]}
        for _ in range(SETTLE):
            e.year(air)
        start = e.books[0].copy()
        for _ in range(YEARS):
            e.year(air)
    finally:
        VALUE["interception"] = was
    f = dict(zip(FLUXES, ((e.books[0] - start) / YEARS).T, strict=True))
    return f["intercepted"] + f["evaporated"]


def main(path: str) -> None:
    with np.load(path) as z:
        f, sq = {k[2:]: z[k] for k in z.files if k.startswith("f ")}, z["sq"]
    ok = np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["rsds"].sum(-1)) & np.isfinite(f["dtr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0)
    f, sq = {k: v[ok] for k, v in f.items()}, sq[ok]
    release = json.loads(Path(path).with_suffix(".json").read_text())
    p, g = _places((("wold-gb", str(s), release, {k: v[i] for k, v in f.items()}) for i, s in enumerate(sq)), "named", "mapped")
    h = np.nan_to_num(f["elevation"].astype(float))
    lat = 49.8 + (1230 - sq // 660) / 111.2
    pet = np.concatenate([reduced(f["tas"][i:i + 1].astype(float), f["dtr"][i:i + 1].astype(float), f["rsds"][i:i + 1].astype(float), h[i:i + 1, None], lat[i]) for i in range(len(sq))])
    rain = np.asarray(g["pr"]).sum(-1)
    north = 1230 - sq // 660
    parts = {"Britain": rain > 0, "under 800 mm of rain": rain < 800, "800 to 1,500": (rain >= 800) & (rain < 1500), "over 1,500": rain >= 1500, "south of 400 km": north < 400, "north of 600 km": north >= 600}
    print(f"{len(sq):,} squares; rain {rain.mean():.0f}, asked {pet.sum(1).mean():.0f} mm a year")
    used = {k: lost(p, g, pet, v) for k, v in LEAVES.items()}
    for name, on in parts.items():
        river = {k: (rain - v)[on].mean() for k, v in used.items()}
        print(f"{name:22} {on.mean():4.0%} rain {rain[on].mean():5.0f}; river: " + ", ".join(f"{k} {v:.0f}" for k, v in river.items()))
    river = {k: (rain - v).mean() for k, v in used.items()}
    now = river["grass"] - NOW / 2 * (river["grass"] - river["broadleaf 0.175"]) - NOW / 2 * (river["grass"] - river["conifer 0.30"])
    for k in list(LEAVES)[1:4]:
        print(f"{k}: river gained, mm a year of the land and % of then, with wild woods on " + "; ".join(f"{w:.0%} {now - r:.0f}, {now / r - 1:.1%}" for w in WILD for r in [river["grass"] - w * (river["grass"] - river[k])]))


if __name__ == "__main__":
    gather(*sys.argv[2:]) if sys.argv[1] == "gather" else main(*sys.argv[1:])
