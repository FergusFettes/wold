"""Station gusts over ERA5 on low ground by the sea, Dutch and Irish (sea_wind.yaml).

uv run python experiments/sea_wind.py FOLDER build|test      FOLDER holds sea.json (yearly gusts, m/s) and era/era5/"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from hill_pairs import fifty

folder, part = Path(sys.argv[1]), sys.argv[2]
seen = json.loads((folder / "sea.json").read_text())
ratio, high = {}, {}
for s in csv.DictReader(open(Path(__file__).parent / "sea_stations.csv")):
    if s["part"] != part:
        continue
    era = {int(y): max(v) for y, v in json.loads((folder / "era/era5" / f"{s['id']}.json").read_text())["winters"].items()}
    g = {int(y): v for y, v in seen[s["id"]]["gust"].items()}
    both = sorted(era.keys() & g.keys())
    k = s["id"]
    ratio[k] = float(np.median([g[y] / era[y] for y in both]))
    high[k] = fifty([g[y] for y in both])[0] / fifty([era[y] for y in both])[0]
    print(f"{s['name']:22s} {len(both)} winters  {ratio[k]:.2f}  50-year {high[k]:.2f}")
for c, on in (("Dutch", "NL"), ("Irish", "IE"), ("all", "")):
    v = [ratio[k] for k in ratio if k.startswith(on)]
    print(f"{c:6s} middle {np.median(v):.3f}, 50-year {np.median([high[k] for k in high if k.startswith(on)]):.3f}")
