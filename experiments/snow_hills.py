"""What the melt rule does to snow, soil water and runoff by height, in the average year (snow.yaml).

uv run python experiments/snow_hills.py STORE"""

import sys

import numpy as np

from wold.engine import Engine, Record, Weather
from wold.engine.site import read_cells
from wold.store import fetch

BOUNDS = [0, 0, 660_000, 1_230_000]
BANDS = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1300)]
KEEP = [0, 1, 2, 3, 4, 5, 6]


def main(store: str) -> None:
    f = fetch(BOUNDS, "open", store).fields
    land = np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.5)
    rng = np.random.default_rng(1)
    for low, high in BANDS:
        at = rng.permutation(np.argwhere(land & (f["elevation"] >= low) & (f["elevation"] < high)))[:300]
        p, g = read_cells(store, BOUNDS, *at.T)
        c = {k: g[k].astype(float) for k in ("tas", "pr", "pet")}
        w = Weather(*c.values(), Record(np.arange(1), *(v[None] for v in c.values())), np.zeros((1, 1), int), np.zeros(1, int), ["off"])
        for cover in ("grass", "forest"):
            for rule in ("forclim", "degree_days"):
                e = Engine(p, ["detailed"], ["simple"], ["off"], cover=cover, melt=rule, bog=False)
                for _ in range(4):
                    before = e.books[0, :, 3].copy()
                    out = e.year(w.year(0), keep=True)
                mean = lambda x: np.median((x[0] * p.area[..., None]).sum(1), 0)  # noqa: B023, E731
                snow, soil = mean(out["months"]["snow"]), mean(out["months"]["soil"] + out["months"]["subsoil"])
                print(f"{low:4d}-{high:<5d}{len(at):4d} {cover:7s}{rule:12s} snow at month's end, mm: {' '.join(f'{v:4.0f}' for v in snow[KEEP])}"
                      f" | soil water: {' '.join(f'{v:4.0f}' for v in soil[KEEP])} | drought index {np.median((out['index'][0] * p.area).sum(1)):.3f} | runoff {np.median(e.books[0, :, 3] - before):.0f}")


if __name__ == "__main__":
    print("January to July")
    main(sys.argv[1])
