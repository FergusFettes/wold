"""The stores of clay and sand under woods and grass worked out from the summers they were measured in (deep_store.yaml).

uv run python experiments/deep_clay.py     WOLD_RAW_PATH set; seconds"""

import numpy as np
from deep_store import LENGTH, summer

from wold.sources import Raw
from wold.sources.records import haduk_years

FREE = 100.0  # mm given in full: oaks on clay loam in Lorraine; lent to sand
SEEN = {  # place, year, mm gone at the end under wood and grass
    "clay, Straits Inclosure": ((480_000, 140_000), 1995, 302, 235),
    "sand, Wellhouse Farm": ((451_000, 172_500), 1997, 266, 124),
}
RAIN, PET = np.array([80, 58, 62, 52, 52, 52, 48, 54, 62, 88, 86, 88.0]), np.array([10, 16, 34, 55, 82, 92, 97, 82, 50, 26, 12, 8.0])  # a usual year's months, mm


def main():
    raw = Raw.default(download=False)
    for name, ((x, y), year, wood, grass) in SEEN.items():
        at, v = haduk_years(raw, np.array([x], float), np.array([y], float), np.full((1, 12), 8.0), 1981, 2010)
        days = lambda m, y: np.repeat(m / LENGTH, LENGTH.astype(int))  # noqa: E731
        two = {k: np.concatenate([days(usual * v[k][q - 1981, 0], q) for q in (year - 1, year)]) for k, usual in (("pr", RAIN), ("pet", PET))}
        print(name, year, f"rain April to September {two['pr'][365 + 90 : 365 + 273].sum():.0f} mm, the air's demand {two['pet'][365 + 90 : 365 + 273].sum():.0f}")
        for cover, seen, caught in (("wood", wood, 0.3), ("grass", grass, 0.0)):
            p, e = (1 - caught) * two["pr"], np.maximum(two["pet"] - caught * two["pr"], 0)
            gone = {s: summer(p, e, 0.0, min(FREE, s / 2), float(s))[0][365:].max() for s in range(100, 1300, 10)}
            least = next((s for s, g in gone.items() if g >= seen), None)
            print(f"  {cover}: {seen} mm gone asks for a store of {least}; stores of 180, 270, 300, 360, 400, 500 give", [round(gone[s]) for s in (180, 270, 300, 360, 400, 500)], f"; without limit {summer(p, e, 0.0, 1e6, 2e6)[0][365:].max():.0f}")


if __name__ == "__main__":
    main()
