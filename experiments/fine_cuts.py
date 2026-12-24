"""Palimpsest's four boxes of 5 km cut at 1 km, 100, 50 and 25 m, and the smoothed heights against lidar (fine_cuts.yaml).

uv run python experiments/fine_cuts.py OUT BOX     BOX is lakes, humber, breckland or rannoch; WOLD_RAW_PATH set"""

import csv
import sys
import time
import warnings

import numpy as np

from wold import habitat
from wold.cut import cut
from wold.grid import Grid, block_mean
from wold.sources import Raw
from wold.sources.terrain import ea_lidar, os_terrain50, os_terrain50_smooth
from wold.store import fetch

BOXES = {"lakes": (327000, 507000), "humber": (480000, 418000), "breckland": (582000, 278000), "rannoch": (253000, 749000)}
SQUARES = {"lakes": ("NY20", "NY21", "NY30", "NY31"), "humber": ("SE81", "SE82"), "breckland": ("TL87", "TL88")}  # the lidar squares each touches


def against_lidar(raw: Raw, name: str, box: tuple) -> None:
    part = {r["square"]: r["part"] for r in csv.DictReader(open("checks/data/ground_split.csv"))}
    if any(part[s] != "build" for s in SQUARES[name]):
        raise SystemExit(f"{name}: not all of its squares may be looked at")
    true = block_mean(np.repeat(np.repeat(ea_lidar(raw, Grid("EPSG:27700", 10, *box)), 2, 0), 2, 1), 5)
    steep = habitat.slope_deg(true, 25)[0]
    ok = np.isfinite(true) & np.isfinite(steep)
    squares = os_terrain50(raw, Grid("EPSG:27700", 50, *box)).repeat(2, 0).repeat(2, 1)
    for how, z in {"50 m squares": squares, "smoothed": block_mean(os_terrain50_smooth(raw, Grid("EPSG:27700", 12.5, *box)), 2)}.items():
        print(f"{name:10} {how:13} against lidar: height {np.median(np.abs(z - true)[ok]):.2f} m, slope {np.median(np.abs(habitat.slope_deg(z, 25)[0] - steep)[ok]):.2f} degrees out in the middle", flush=True)


def main(out: str, name: str) -> None:
    raw = Raw.default()
    x, y = BOXES[name]
    box = (x, y, x + 5000, y + 5000)
    context = Grid("EPSG:27700", 50, x - 15000, y - 15000, x + 20000, y + 20000)
    base = None
    for res in (1000, 100, 50, 25):
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cut(Grid("EPSG:27700", res, *box), "open", f"{out}/{name}-{res}m", raw, habitat_preset="mosaic", terrain="os_terrain50_smooth" if res < 100 else None, water="natural",
                context=context, use={"climate": ["hadukgrid"]}, overwrite=True)
        f = fetch(box, "open", f"{out}/{name}-{res}m").fields
        share = np.nan_to_num(f["site_fraction[class]"])
        mean = share.mean((0, 1)) * 100
        wet = (share * np.nan_to_num(f["wetness[class]"])).sum() / share.sum()
        base = base or (mean, wet)
        far = np.abs(mean - base[0])
        print(f"{name:10} {res:5} m {time.time() - t:5.1f} s | " + " ".join(f"{n[:7]} {v:.1f}" for n, v in zip(habitat.NAMES, mean, strict=True))
              + f" | furthest {far.max():.1f} points ({habitat.NAMES[far.argmax()]}) | wetness {wet:.3f} {wet / base[1] - 1:+.1%}", flush=True)
    if name in SQUARES:
        against_lidar(raw, name, box)


if __name__ == "__main__":
    main(*sys.argv[1:])
