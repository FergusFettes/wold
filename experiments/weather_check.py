"""Does drawn weather look like the record? Drift of the mean, lengths of dry spells, and the spread of the warmest month.

uv run python experiments/weather_check.py out/e1 [years] [block ...]
"""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Record, Weather, draw, spells
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

SEEDS = 20


def main():
    stores = Path(sys.argv[1])
    years, *blocks = map(int, sys.argv[2:] or (800, 1, 5))
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(__file__).with_name("places.csv")))]
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    _, f = read([stores / p[0] for p in points], points)
    series = [terraclimate(Raw.default(), *to.transform(x, y)) for _, x, y in points]
    rec = Record.of(series)
    n = len(rec.years)
    summer = slice(4, 9)
    pr, pet = (np.stack([s[k] for s in series], 1) for k in ("pr", "pet"))
    bal = f["pr"] * rec.pr - f["pet"] * rec.pet
    dry = bal[..., summer].sum(-1)
    limit = np.quantile(dry, 0.3, axis=0)
    got = [spells(dry[:, j] < limit[j]) for j in range(len(points))]
    pool = np.concatenate(got)
    print(f"{n} years. Runs of dry summers (May-Sep rain less evaporation in the driest 30 %), per century and place, by length:")
    show = lambda x, y: "  ".join(f"{k}{'+' if k == 4 else ''}: {((x == k) if k < 4 else (x >= k)).sum() / y * 100:5.2f}" for k in (1, 2, 3, 4))  # noqa: E731
    print(f"  record     {show(pool, n * len(points))}")
    for b in blocks:
        picks = [draw(s, n, years, b) for s in range(SEEDS)]
        x = np.concatenate([spells(dry[p, j] < limit[j]) for p in picks for j in range(len(points))])
        print(f"  runs of {b}  {show(x, SEEDS * years * len(points))}")
    lag = [np.corrcoef(dry[:-1, j], dry[1:, j])[0, 1] for j in range(len(points))]
    print(f"  year-to-year correlation of dry summers in the record: {np.mean(lag):.2f} (white noise: +-{2 / np.sqrt(n):.2f})")
    picks = np.stack([draw(s, n, years, 1) for s in range(SEEDS)])
    w = Weather(f["tas"], f["pr"], f["pet"], rec, picks, np.arange(SEEDS), ["simple"] * SEEDS)
    x = [w.year(y) for y in range(years)]
    t = np.stack([a["tas"] for a in x])
    drift = {k: np.abs(np.stack([a[k] for a in x]).mean(0) - f[k]).max() for k in ("tas", "pr", "pet")}
    print(f"Largest drift of any month, place and seed over {years} years: {drift['tas']:.3f} degC, rain {drift['pr']:.2f} mm, "
          f"evaporation {drift['pet']:.2f} mm")
    print("Warmest month, degC: average year | drawn mean and spread | record's own spread, trend removed | hottest in the record")
    warm = t.max(-1)
    own = np.stack([s["tas"].max(1) for s in series], 1)
    line = np.arange(n) - (n - 1) / 2
    left = own - own.mean(0) - np.outer(line, line @ own / (line @ line))
    cap = f["tas"].max(-1)
    for j, p in enumerate(points):
        print(f"  {p[0]:14} {cap[j]:5.1f} | {warm[..., j].mean():5.1f} {warm[..., j].std():4.2f} | {left[:, j].std(ddof=1):4.2f} | {own[:, j].max():5.1f}"
              f"   yearly rain spread {(pr[..., j, :].sum(-1).std() / pr[:, j].sum(-1).mean()):.0%}")


if __name__ == "__main__":
    main()
