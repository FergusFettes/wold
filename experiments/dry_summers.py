"""Summer water tables under the Met Office's rain and under TerraClimate's, against wells (dry_summers.yaml).

uv run python experiments/dry_summers.py STORE     about a minute"""

import csv
import importlib.util
import sys
import warnings

import numpy as np
import wicken
from pyproj import Transformer
from wet_ground import ROOT

from wold.engine import Record
from wold.sources import Raw
from wold.sources.records import haduk_rain

spec = importlib.util.spec_from_file_location("c24", ROOT / "checks/c2_4_water_table.py")
c24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c24)
SUMMER = [5, 6, 7, 8]


def departures(pr):
    """Each month over what is usual for it now, as the engine's records are made."""
    one = np.ones_like(pr)
    return Record.of([{"years": np.arange(len(pr)), "tas": one, "pr": pr, "pet": one}]).pr[:, 0]


def fens(store):
    plain = wicken.terraclimate

    def mixed(raw, lon, lat):
        t, g = plain(raw, lon, lat), haduk_rain(raw, *wicken.CELL)
        both = np.intersect1d(t["years"], g["years"])
        return {k: v[np.isin(t["years"], both)] for k, v in t.items()} | {"pr": g["pr"][np.isin(g["years"], both)]}

    for name, how in (("TerraClimate", plain), ("Met Office", mixed)):
        wicken.terraclimate = how
        years, d = wicken.levels(store, 0.0, fen=True)
        s = d[:, SUMMER].mean(1)
        y = list(years).index(2010)
        print(f"  Wicken, {name:13s} summer 2010 {d[y, 5:8].mean():.2f} m (measured 0.48) | summers since 1991: middle {np.median(s[years >= 1991]):.2f}, five deepest {np.sort(s[years >= 1991])[-5:].mean():.2f}")


def main(store: str) -> None:
    fens(store)
    d = {k: v for k, v in np.load(ROOT / "checks/data/wells.npz").items()}
    meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells.csv"))}
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells_place.csv"))}
    print(list(d), list(next(iter(meta.values()))), list(next(iter(place.values()))))


if __name__ == "__main__":
    main(sys.argv[1])
