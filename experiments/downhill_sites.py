"""Slopes that feed the ground below, in wold's own squares at places already read (downhill_sites.yaml). Average weather.

uv run python experiments/downhill_sites.py"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from wold import hub
from wold.engine import Engine
from wold.engine.core import STEPS
from wold.engine.site import read

SITES = {  # place, and the ground whose water was measured: summer, June to September, and winter, December to February, m
    "Bruntland Burn": ((331518, 794335), "lower_slope", "lower gley 0.30 and 0.22"), "Hunworth": ((606357, 336026), "floodplain", "0.10 to 0.57 and 0.04 to 0.10"),
    "Boxford": ((442879, 172000), "floodplain", "0.18 and 0.11"), "Wicken": ((555500, 270500), "floodplain", "0.33 to 0.48 and 0.11")}
TILL, LEAKS, LESS, WAY_M = 0.6, (0.05, 0.2, 1.0), 0.8, 275.0  # m of soil over the till; mm a day; share of the evaporation asked for, as at Bruntland Burn (461 of 582 mm); m to a stream where the map does not say, as in hill_leak.py
SUMMER, WINTER = [5, 6, 7, 8], [11, 0, 1]


def main() -> None:
    store = hub.data().store
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda kv: read([store], [(kv[0], *kv[1][0])]), SITES.items()))
    for (name, (_, kind, seen)), (p, g) in zip(SITES.items(), got, strict=True):
        h = p.habitats.index(kind)
        way = np.full(1, np.nan) if p.to_channel is None else np.asarray(p.to_channel, float)
        p = replace(p, to_channel=np.where(way > 0, way, WAY_M))
        print(f"{name}: {', '.join(f'{k} {a:.0%}' for k, a in zip(p.habitats, p.area[0], strict=True) if a > 0.005)}; {g['rock'][0]}, {g['cover'][0]}\n  {kind}, summer and winter; seen {seen}")
        dry = np.array([[k not in ("riverbank", "floodplain", "water") for k in p.habitats]])
        for title, leak in [("as wold has it", None), *((f"till that leaks {k}", k) for k in LEAKS)]:
            q = p if leak is None else replace(p, perch=np.where(dry, TILL, 0.0), perch_leak=np.where(dry, leak, 0.0))
            told = []
            for less in (1.0, LESS):
                for on in (False, True):
                    e = Engine(q, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 10}, downhill=on)
                    for _ in range(12):
                        y = e.year({"tas": g["tas"][None], "pr": g["pr"][None], "pet": less * g["pet"][None]})["water_depth"][0, 0, h]
                    assert np.abs(e.residual()).max() < 1e-6
                    told.append(f"{y[SUMMER].mean():5.2f} {y[WINTER].mean():5.2f}")
            print(f"    {title:22} off {told[0]}   on {told[1]}  | evaporation x {LESS}: off {told[2]}   on {told[3]}")


if __name__ == "__main__":
    main()
