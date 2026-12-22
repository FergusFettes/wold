"""The fen's water table under grass and under forest, across the range of its supply, beside levels published for other fens (fens.yaml).

uv run python experiments/fens.py <store of the fen cell>     (WOLD_RAW_PATH set)

Wicken's cell stands in for Chippenham Fen, 10 km away on the same peat: its ground and average climate, with the year-to-year weather of Chippenham's own place.
Nothing measured at Wicken is used. Depths are month ends, m below ground; summer is June to August, winter December to February."""

import sys
from pathlib import Path

import numpy as np
import yaml
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

SPEC = yaml.safe_load((Path(__file__).parent / "fens.yaml").read_text())
SETTLE = 10


def depths(p, f, record, supply, cover):
    """(years, months) for the fen's floodplain."""
    n, h = len(record.years), p.habitats.index("floodplain")
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
    e = Engine(p, ["detailed"], ["river"], ["off"], cover=cover, fen_supply_mm=supply)
    assert e.fenny[0, h]
    out = []
    for y in range(-SETTLE, n):
        held = e.year(w.year(y % n), keep=True)["months"]["held"][0]
        if y >= 0:
            out.append([e.water_depth(held[..., m])[0, h] for m in range(12)])
    assert np.abs(e.residual()).max() < 1e-6
    return np.array(out)


def main():
    at = SPEC["building"]["chippenham"]
    p, f = read([Path(sys.argv[1])], [("fen", 555500, 270500)])
    record = Record.of([terraclimate(Raw.default(download=False), *Transformer.from_crs(27700, 4326, always_xy=True).transform(at["x"], at["y"]))])
    print(f"published: winter {at['winter_m']}, summer mean {at['summer_mean_m']}, falls to {at['falls_to_m']}\n")
    print("cover   supply, mm a month   winter   summer mean   lowest in a year: median, range")
    for cover in ("grass", "forest"):
        for supply in SPEC["supplies_mm_a_month"]:
            d = depths(p, f, record, supply, cover)
            low = d.max(1)
            print(f"{cover:7s} {supply:10d} {d[:, [11, 0, 1]].mean():18.2f} {d[:, 5:8].mean():11.2f} {np.median(low):19.2f}, {low.min():.2f} to {low.max():.2f}")


if __name__ == "__main__":
    main()
