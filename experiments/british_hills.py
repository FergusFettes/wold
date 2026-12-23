"""The hill rule for gusts beside MIDAS wind stations (british_hills.yaml).

uv run python experiments/british_hills.py MIDAS_FOLDER build     two minutes the first time; winters' gusts are kept in out/"""

import csv
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wold.cut import HILL_REACH_M, LIFT_M
from wold.engine import storm
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import ELEVATION

ROOT = Path(__file__).parents[1]
KNOT, HOURS, SHARE = 0.5144, 182 * 24, 0.9
HILL_M, LOW_M, LOW_LIFT, REACH, MATES, WINTERS = 250, 200, 1.05, 150_000, 5, 4


def winters(folder: Path) -> dict[int, float]:
    """The strongest gust of each winter, m/s, by the year it starts, where nine hours in ten are there."""
    hours = {}
    for p in sorted(folder.glob("*.csv.gz")):
        rows = gzip.open(p, "rt", encoding="latin1").read().splitlines()
        for r in csv.DictReader(rows[rows.index("data") + 1:]):
            month = r["ob_end_time"][5:7]
            if month in ("10", "11", "12", "01", "02", "03") and r["ob_hour_count"] == "1" and r["max_gust_speed"] not in ("NA", "", None):
                year = int(r["ob_end_time"][:4]) - (month < "04")
                at = hours.setdefault(year, {})
                at[r["ob_end_time"][5:13]] = max(at.get(r["ob_end_time"][5:13], 0.0), float(r["max_gust_speed"]))
    return {y: max(v.values()) * KNOT for y, v in hours.items() if len(v) >= SHARE * HOURS}


def stand(raw: Raw, x: float, y: float, height: float) -> tuple[float, float]:
    """The lift and height of the square near a station that lies nearest to its height."""
    a, b = (np.floor(v / LIFT_M) * LIFT_M for v in (x, y))
    pad = HILL_REACH_M + 2 * LIFT_M
    g = Grid("EPSG:27700", LIFT_M, a - pad, b - pad, a + pad + LIFT_M, b + pad + LIFT_M)
    z = np.nan_to_num(ELEVATION["os_terrain50"](raw, g))
    up, m = storm.lift(z, LIFT_M), z.shape[0] // 2
    near = [(abs(z[r, c] - height), up[r, c], z[r, c]) for r in range(m - 1, m + 2) for c in range(m - 1, m + 2)]
    return min(near)[1:]


def one(job):
    folder, r = job
    return r["src_id"], winters(folder), stand(Raw.default(download=False), float(r["x"]), float(r["y"]), float(r["height_m"]))


def main(folder: str, part: str) -> None:
    keep = ROOT / f"out/midas-winters-{part}.csv"
    deal = {r["src_id"].zfill(5): r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv")) if r["part"] == part}
    if not keep.exists():
        jobs = [(p, deal[p.name[:5]]) for p in sorted((Path(folder) / "mean-wind").iterdir()) if p.name[:5] in deal]
        with ProcessPoolExecutor(3) as ex, open(keep, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("src_id winter gust lift square_m".split())
            for i, by, (up, z) in ex.map(one, jobs):
                w.writerows([i, y, round(g, 2), round(float(up), 4), round(float(z), 1)] for y, g in sorted(by.items()))
    gust, up = {}, {}
    for r in csv.DictReader(open(keep)):
        i = r["src_id"].zfill(5)
        gust.setdefault(i, {})[int(r["winter"])] = float(r["gust"])
        up[i] = float(r["lift"])
    xy = {i: (float(deal[i]["x"]), float(deal[i]["y"])) for i in gust}
    top, right = (np.array(storm.WIND_MAP.shape) - 1) * storm.GRID_M
    off = [i for i in gust if not (0 <= xy[i][0] <= right and 0 <= xy[i][1] <= top)]
    print("off the wind map, left out:", [(deal[i]["name"], *xy[i]) for i in off])
    gust = {i: v for i, v in gust.items() if i not in off}
    high = {i: float(deal[i]["height_m"]) for i in gust}
    low = [i for i in gust if high[i] < LOW_M and storm.on_hill(up[i]) < LOW_LIFT]
    wind = {i: float(storm.region(*xy[i])) for i in gust}
    rules = {"shape": lambda i: wind[i] * float(storm.on_hill(up[i])), "altitude": lambda i: wind[i] * (1 + 0.001 * high[i]), "none": lambda i: wind[i]}
    print(f"{len(gust)} stations with a whole winter, {len(low)} of them low")

    def seen(i):
        mates = sorted((np.hypot(xy[i][0] - xy[q][0], xy[i][1] - xy[q][1]), q) for q in low if q != i and len(gust[i].keys() & gust[q].keys()) >= WINTERS)
        mates = [q for d, q in mates if d < REACH][:MATES]
        return mates, [np.median([np.log(gust[i][w] / gust[q][w]) for w in gust[i].keys() & gust[q].keys()]) for q in mates]

    miss = {k: [] for k in rules}
    for i in sorted((i for i in gust if high[i] >= HILL_M), key=high.get):
        mates, logs = seen(i)
        if not mates:
            print(f"  {deal[i]['name'][:28]:28s} {high[i]:4.0f} m: no lowland neighbour with {WINTERS} winters")
            continue
        got = np.mean(logs)
        row = {k: np.log(f(i)) - np.mean([np.log(f(q)) for q in mates]) for k, f in rules.items()}
        for k, v in row.items():
            miss[k].append(v - got)
        print(f"  {deal[i]['name'][:28]:28s} {high[i]:4.0f} m, lift {up[i]:+.2f}, {len(gust[i])} winters, {len(mates)} neighbours: gust {np.exp(got):.2f} of theirs, shape {np.exp(row['shape']):.2f}, altitude {np.exp(row['altitude']):.2f}")
    for k, v in miss.items():
        print(f"  {k:9s} error {np.sqrt(np.mean(np.square(v))):.3f}, mean {np.mean(v):+.3f}, {len(v)} hills")
    flat = [np.mean([np.log(wind[i] / wind[q]) - g for q, g in zip(*seen(i), strict=True)]) for i in low if seen(i)[0]]
    print(f"  low stations against each other: error {np.sqrt(np.mean(np.square(flat))):.3f}, {len(flat)} stations")


if __name__ == "__main__":
    main(*sys.argv[1:3])
