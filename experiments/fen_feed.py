"""What a stream can push into a fen through its peat, and what a full fen on 1 January does to the year (fen_feed.yaml).

uv run python experiments/fen_feed.py STORE     WOLD_RAW_PATH set"""

import sys

import numpy as np
from fen_budget import ground
from wicken import SETTLE

from wold.engine import Engine, Weather
from wold.sources import Raw

THICK, HEAD = 1.5, 0.5


def main(store: str) -> None:
    for name, k in (("untouched", 4.84e-5 * 86400), ("drained a little", 4.18e-6 * 86400)):
        print(f"{name}, {k:.2f} m a day, mm a month by the way between streams:", ", ".join(f"{far} m {8 * k * THICK * HEAD / far**2 * 1000 * 30.4:.1f}" for far in (50, 100, 200, 500, 1000, 2000)),
              f"; 10 mm at {np.sqrt(8 * k * THICK * HEAD * 1000 * 30.4 / 10):.0f} m")
    p, g, rec, new = ground(Raw.default(download=False), store)
    n, h = len(rec.years), p.habitats.index("floodplain")
    for air, pet in {"warmth": g["pet"], "sun": new}.items():
        for title, every in {"as it is": 0, "full each January": 1, "every second January": 2}.items():
            w = Weather(g["tas"], g["pr"], pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
            e, out = Engine(p, ["simple"], ["limited"], ["grass"], fen=True, held_floodplain=True), []
            cap = e.cap.reshape(-1, len(p.habitats))[0, h]
            full = 1000 * e._base.reshape(-1, len(p.habitats))[0, h] * e._held_yield.reshape(-1, len(p.habitats))[0, h]
            for q in range(-SETTLE, n):
                e.accept(np.zeros(e.seen.shape))
                if every and q % every == 0:
                    e.state["soil"][0, 0, h], e.state["held"][0, 0, h] = cap, full
                out.append(e.year(w.year(max(q, q % SETTLE)))["water_depth"][0, 0, h])
            d = np.array(out[SETTLE:])
            print(f"{air:7s} {title:22s} winter {np.median(d[:, [0, 1, 11]].mean(1)):.2f}, summer {np.median(d[:, 5:8].mean(1)):.2f}, lowest {np.median(d.max(1)):.2f}; by month {np.median(d, 0).round(2)}")


if __name__ == "__main__":
    main(sys.argv[1])
