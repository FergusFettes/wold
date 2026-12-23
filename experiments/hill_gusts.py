"""Rules for how the 50-year gust grows with height, beside measured stations (hill_gusts.yaml).

uv run python experiments/hill_gusts.py [a csv of kept stations: name,easting,northing,altitude_m,gust50_ms,exposure]"""

import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from gusts import STATIONS
from storm_masts import SITES

from wold.engine import storm
from wold.engine.params import VALUE

RULES = yaml.safe_load((Path(__file__).parent / "hill_gusts.yaml").read_text())["rules"]


def building():
    for name, (x, y, z, seen, *_) in SITES.items():
        yield name, x, y, z, seen, "mast"
    for name, ((x, y, z), points) in STATIONS.items():
        yield name, x, y, z, float(np.mean([g / float(storm.gust(1.0, 1 - 1 / t)) for g, t in points])), "station"


def score(rows):
    logs = []
    print(f"{'':22s} height, m  measured  " + "  ".join(f"{r:>7s}" for r in RULES))
    for name, x, y, z, seen, exposure in rows:
        base = VALUE["gust_factor"] * float(storm.region(x, y))
        said = [base * r["offset"] * (1 + r["slope"] * z) for r in RULES.values()]
        logs.append((z, *np.log(np.array(said) / seen)))
        print(f"{name[:22]:22s} {z:9.0f} {seen:9.1f}  " + "  ".join(f"{g / seen - 1:+7.0%}" for g in said) + f"   {exposure}")
    logs = np.array(logs)
    for label, m in (("all", logs[:, 0] >= 0), ("above 200 m", logs[:, 0] >= 200)):
        if m.any():
            print(f"rms log error, {label:12s} n={m.sum():2d}          " + "  ".join(f"{e:7.3f}" for e in np.sqrt((logs[m, 1:] ** 2).mean(0))))


if __name__ == "__main__":
    score(building())
    if len(sys.argv) > 1:
        print()
        score((r["name"], float(r["easting"]), float(r["northing"]), float(r["altitude_m"]), float(r["gust50_ms"]), r["exposure"]) for r in csv.DictReader(open(sys.argv[1])))
