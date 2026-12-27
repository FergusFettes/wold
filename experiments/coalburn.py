"""A hill valley in Northumberland under grass, then under conifers: rain less river, and what wold's soil and leaves lose there (coalburn.yaml).

uv run python experiments/coalburn.py FOLDER     the `data` folder of https://doi.org/10.5285/88d72918-324e-42a8-a4f2-bbbc322814ff (Birkinshaw 2025, Open Government Licence)"""

import csv
import sys
from pathlib import Path

import numpy as np

from wold import hub
from wold.engine import Engine
from wold.engine.core import FLUXES
from wold.engine.site import read

AT, SETTLE = ("Coalburn", 369_500, 578_300), 5
FILES = {"rainfall-discharge-pet-1967-1971-daily": 1967, "rainfall-discharge-pet-1976-1980-daily": 1976, "rainfall-discharge-pet-1986-1989-daily": 1986, "rainfall-pet-1993-2022-daily": 1993}
SPANS = ((1967, 1971, "grass"), (1976, 1980, "ploughed, trees young"), (1986, 1989, "trees young"), (1996, 2003, "closed conifers, four storage gauges"), (2004, 2014, "closed conifers, one tipping gauge"))
CHESS = 1.10  # the asked evaporation before 1990 is about this much over the later kind (the data's notes)


def months(folder: Path) -> dict[int, np.ndarray]:
    """Rain and asked evaporation, FAO-56, by year: (2, 12) mm."""
    out = {}
    for name, first in FILES.items():
        for x in csv.reader(open(folder / f"{name}.csv")):
            if x[0][:1].isdigit():
                y = int(x[0][6:10])
                out.setdefault(y, np.zeros((2, 12)))[:, int(x[0][3:5]) - 1] += float(x[1]), float(x[2]) / (CHESS if first < 1990 else 1)
    return out


def main(folder: str) -> None:
    folder = Path(folder)
    p, g = read([hub.data().store], [AT])
    print(f"wold's square: {', '.join(f'{k} {a:.0%}' for k, a in zip(p.habitats, p.area[0], strict=True) if a > 0.005)}; rain {g['pr'][0].sum():.0f}, asked by warmth {g['pet'][0].sum():.0f}")
    air = months(folder)
    year = {int(x[0]): (float(x[1]), float(x[2])) for x in csv.reader(open(folder / "water-balance-1967-2022-annual.csv")) if x[0][:1].isdigit()}
    for a, b, what in SPANS:
        ys = range(a, b + 1)
        rain, river = np.array([year[y] for y in ys]).T
        used, asked = rain - river, np.mean([air[y][1].sum() for y in ys])
        print(f"{a} to {b}, {what}: rain {rain.mean():.0f}, river {river.mean():.0f}, used {used.mean():.0f} ±{used.std(ddof=1) / len(used) ** 0.5:.0f}; asked {asked:.0f}, used over asked {used.mean() / asked:.2f}")
        for cover in ("grass", "forest"):
            e = Engine(p, ["simple"], ["simple"], ["off"], cover=cover, passes=2.0, bog=False)
            for y in [a] * SETTLE + list(ys):
                if y == a:
                    start = e.books[0, 0].copy()
                pr, pet = air[y][0] * year[y][0] / air[y][0].sum(), air[y][1]
                e.year({"tas": g["tas"][0][None, None], "pr": pr[None, None], "pet": pet[None, None]})
            f = dict(zip(FLUXES, (e.books[0, 0] - start) / len(ys), strict=True))
            print(f"    wold, {cover:6} leaves {f['intercepted']:.0f}, drawn {f['evaporated']:.0f}, all {f['intercepted'] + f['evaporated']:.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
