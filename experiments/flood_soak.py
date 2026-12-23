"""Wicken's square as if it had a wild river that soaks its fen (flood_soak.yaml). A check for blunders, not a test.

uv run python experiments/flood_soak.py STORE     WOLD_RAW_PATH set"""

import sys
from pathlib import Path

import numpy as np
import stream
from fen_budget import ground
from wicken import SETTLE

from wold.engine import Engine, Weather
from wold.engine.flood import flood_months, river
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.sources import Raw


def main(store: str) -> None:
    stream.NATION = Path(store)
    p, g, rec, new = ground(Raw.default(download=False), store)
    n, h = len(rec.years), p.habitats.index("floodplain")
    for air, pet in {"warmth": g["pet"], "sun": new}.items():
        w = Weather(g["tas"], g["pr"], pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
        for whose, q in {"the square's own": river(p, w), "the stream's": stream.runoff(Path(store), "fen", rec, 0)[:-1, None]}.items():
            days = GAUGED_FLOOD_DAYS * flood_months(q)  # (years, 1, 12)
            year = days.sum((1, 2))
            print(f"{air}: flood days a year by {whose} flow {np.percentile(year, [0, 10, 33, 50, 67, 90, 100]).round(2)}, by month {days.mean((0, 1)).round(2)}")
        for title in ("no flood", "flood soaks"):
            e, out, took = Engine(p, ["simple"], ["limited"], ["grass"], fen=True, held_floodplain=True), [], []
            for q in range(-SETTLE, n):
                e.accept(np.zeros(e.seen.shape))
                y = max(q, q % SETTLE)
                c = w.year(y)
                if title == "flood soaks":
                    c = c | {"flooded": np.zeros((1, 1, 12))}
                    c["flooded"][0, 0] = days[y, 0]
                before = e.books[0, 0].copy()
                out.append(e.year(c)["water_depth"][0, 0, h])
                took.append(e.books[0, 0] - before)
            assert np.abs(e.residual()).max() < 1e-6
            d = np.array(out[SETTLE:])
            wet = d[:, [0, 1, 11]].mean(1)
            print(f"  {title:12s} winter {np.median(wet):.2f} (eight in ten {np.quantile(wet, 0.1):.2f} to {np.quantile(wet, 0.9):.2f}), summer {np.median(d[:, 5:8].mean(1)):.2f}, lowest {np.median(d.max(1)):.2f}; by month {np.median(d, 0).round(2)}; to the river {np.mean(took[SETTLE:], 0)[3]:+.0f} mm a year")


if __name__ == "__main__":
    main(sys.argv[1])
