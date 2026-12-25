"""Where wold grows more bog than is mapped and where less, by ground, slope, height and region (bog_where.yaml). Reads runs already grown.

uv run python experiments/bog_where.py OUT RUNS NAME ...      OUT: the folder of stores; RUNS: the folder of grown bogs, NAME.npz, with in-*.npz beside"""

import sys
from pathlib import Path

import numpy as np
import peat_sample
from finer_peat import bogs

from wold.history.guard import BRITAIN, before
from wold.sources.ground import SUPERFICIAL, transmissivity
from wold.store import fetch

ROCK = {"sandstone": (3, 6), "mudstone, siltstone, coal rock": (4, 5, 7, 8), "granite, gneiss, quartzite": (9, 12, 14), "basalt, schist, ash": (10, 11, 13), "chalk, limestone, soft": (1, 2, 15, 0)}
REGIONS = {"south of 300 km": (0, 300), "300 to 550 km": (300, 550), "550 to 700 km": (550, 700), "north of 700 km, east": (700, 1230), "north of 700 km, west": (700, 1230)}
WEST_KM = 250


def main(out: str, runs: str, *arms: str) -> None:
    store = f"{out}/gb-68f4a91/natural"
    f, old, way = fetch(BRITAIN, "open", store).fields, before(store), np.load(f"{out}/burns/ways-29e2a945.npz")["mapped"]
    m = np.load("checks/data/peat_map.npz")
    r, c = np.load(peat_sample.PICKED)["at"].T
    assert (m["part"][r, c] == 1).all()
    at = lambda v: np.nan_to_num(np.asarray(v)[r, c])  # noqa: E731
    bed, sup, today = at(old["bedrock_class"]).astype(int), at(old["superficial_class"]).astype(int), at(f["superficial_class"]).astype(int)
    slope, high, free, km = at(f["slope"]), at(f["elevation"]), at(f["site_fraction[class]"])[:, 3:].sum(1), 1230 - r
    spare = at((f["pr"].astype(float) - f["pet"]).sum(-1))
    carries = transmissivity({"bedrock_class": bed, "superficial_class": sup}) * np.tan(np.radians(slope)) / (2 * way[r, c]) >= spare / 365_250
    mapped, bare, peat = at(m["percent"]) / 100, sup == 0, today == SUPERFICIAL.index("peat")
    cuts = {
        "ground": {"till": sup == 1, "other drift": sup > 1} | {f"no drift, {k}": bare & np.isin(bed, v) for k, v in ROCK.items()},
        "slope": {f"{a} to {b} degrees": (slope >= a) & (slope < b) for a, b in ((0, 1), (1, 3), (3, 6), (6, 11), (11, 90))},
        "height": {f"{a} to {b} m": (high >= a) & (high < b) for a, b in ((-99, 100), (100, 200), (200, 400), (400, 600), (600, 2000))},
        "region": {k: (km > a) & (km <= b) & ((c < WEST_KM) if "west" in k else (c >= WEST_KM) if "east" in k else True) for k, (a, b) in REGIONS.items()},
        "rock or drift, by wold's rule": {"cannot carry the rain, bog can start": ~carries, "can carry it, none can": carries},
        "spare rain": {f"{a} to {b} mm": (spare >= a) & (spare < b) for a, b in ((-999, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 9999))},
    }
    grown = {k: bogs(np.load(Path(runs) / f"{k}.npz"), free)[-1] for k in arms}
    print(f"{len(r)} build squares, mapped {100 * mapped.mean():.1f} % of ground (peat on half the square or more: {100 * (mapped >= 0.5).mean():.1f}); " + ", ".join(f"{k} {100 * v.mean():.1f}" for k, v in grown.items()))
    print("each row: squares; % mapped; % grown by each arm; then what the row adds to the whole miss, points of all ground")
    for cut, parts in cuts.items():
        print(cut)
        for name, on in parts.items():
            print(f"  {name}: {on.sum()}; {100 * mapped[on].mean():.0f}; " + ", ".join(f"{100 * v[on].mean():.0f}" for v in grown.values()) + "; " + ", ".join(f"{100 * (v - mapped)[on].sum() / len(r):+.1f}" for v in grown.values()))
    blocks = peat_sample.block(np.stack([r, c], 1), 50)
    last = list(grown.values())[-1]
    worst = sorted((100 * (last - mapped)[blocks == b].sum() / len(r), b) for b in np.unique(blocks))
    say = lambda b: f"{c[blocks == b].mean():.0f} E {km[blocks == b].mean():.0f} N"  # noqa: E731
    print("50 km blocks, last arm, most too much:", "; ".join(f"{say(b)} {v:+.2f}" for v, b in worst[::-1][:10]))
    print("  most too little:", "; ".join(f"{say(b)} {v:+.2f}" for v, b in worst[:10]))
    over, under = np.clip(last - mapped, 0, None).mean() * 100, np.clip(mapped - last, 0, None).mean() * 100
    print(f"  square by square: {over:.1f} points grown where none is mapped, {under:.1f} mapped where none is grown")
    hole = carries & bare & (high >= 200)
    want = mapped * hole
    print(f"the hole, bare rock over 200 m that can carry the rain: {hole.sum()} squares, {100 * mapped[hole].mean():.0f} % mapped; {100 * want[peat].sum() / want.sum():.0f} % of that peat is on squares whose drift map says peat, so that what lies under it is not known")


if __name__ == "__main__":
    main(*sys.argv[1:])
