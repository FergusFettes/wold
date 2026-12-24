"""Cells of 50 and 25 m on lidar against smoothed heights and the 1 km cut (lidar_cells.yaml).

uv run python experiments/lidar_cells.py OUT NAME [path|level]     NAME one of lakes, humber, breckland; WOLD_RAW_PATH set. A minute. fine_rivers.py then reads OUT/lidar and OUT/smooth"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from fine_cuts import BOXES

from wold import habitat
from wold.cut import cut
from wold.grid import Grid
from wold.sources import Raw
from wold.store import fetch


def main(out: str, name: str, rule: str = "path") -> None:
    raw, (x, y) = Raw.default(download=False), BOXES[name]
    box, context, base = (x, y, x + 5000, y + 5000), Grid("EPSG:27700", 50, x - 15000, y - 15000, x + 20000, y + 20000), None
    for how, res, terrain in (("smooth", 1000, None), ("smooth", 100, None), ("smooth", 50, "os_terrain50_smooth"), ("lidar", 100, "ea_lidar"), ("lidar", 50, "ea_lidar"), ("lidar", 25, "ea_lidar")):
        t, at = time.time(), Path(out) / how / f"{name}-{res}m"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = cut(Grid("EPSG:27700", res, *box), "open", at, raw, habitat_preset="mosaic", terrain=terrain, water="natural", floodplain=rule, context=context, use={"climate": ["hadukgrid"]}, overwrite=True)
        f = fetch(box, "open", at).fields
        share = np.nan_to_num(f["site_fraction[class]"])
        mean, wet = share.mean((0, 1)) * 100, (share * np.nan_to_num(f["wetness[class]"])).sum() / share.sum()
        base = base or (mean, wet)
        print(f"{name:9} {how} {res:4} m {time.time() - t:4.0f} s {sum(b['bytes'] for b in m['blocks']) / 1e6:.2f} MB | " + " ".join(f"{n[:7]} {v:.1f} ({v - w:+.1f})" for n, v, w in zip(habitat.NAMES, mean, base[0], strict=True))
              + f" | wetness {wet / base[1] - 1:+.1%} | largest catchment {m['habitat']['largest_catchment_km2']:.0f} km2, pixels without height {m['habitat']['missing_terrain']:.2%}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
