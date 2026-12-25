"""Rain on coastal squares that HadUK-Grid leaves out, CHELSA's or HadUK's own carried there (coast_rain.yaml).

uv run python experiments/coast_rain.py STORE      WOLD_RAW_PATH set; seconds"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.climate import carried_in, chelsa_v21, hadukgrid
from wold.store import fetch

FLAT_M, JUMP_MM, FOLDS = 50, 200, 5


def given(seen, layer, z, want):
    """`layer` (rows, columns, 12) on squares `want`, from those of `seen`."""
    (r, c), (i, j) = np.nonzero(seen), np.nonzero(want)
    return carried_in(layer[r, c].astype(float), np.c_[c + 0.5, 1229.5 - r], z[r, c], np.c_[j + 0.5, 1229.5 - i], z[i, j])


def jumps(year, fill, seen, z):
    n = worst = 0
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        on = (fill[a] & seen[b] | fill[b] & seen[a]) & (np.abs(z[a] - z[b]) < FLAT_M)
        gap = np.abs(year[a] - year[b])[on]
        n, worst = n + int((gap > JUMP_MM).sum()), max(worst, gap.max())
    return f"{n} jumps over {JUMP_MM} mm, the worst {worst:.0f}"


def main(store):
    f, raw, grid = fetch(BRITAIN, "open", store).fields, Raw.default(download=False), Grid("EPSG:27700", 1000.0, *BRITAIN)
    h, w = hadukgrid(raw, grid), chelsa_v21(raw, grid)
    z, land = np.nan_to_num(f["elevation"].astype(float)), np.nan_to_num(f["land_fraction"]) >= 0.5
    seen, fill = land & np.isfinite(h["pr"]).all(-1), land & ~np.isfinite(h["pr"]).all(-1) & np.isfinite(w["pr"]).all(-1)
    year = np.where(seen, h["pr"].sum(-1), w["pr"].sum(-1))
    mended = year.copy()
    mended[fill] = np.maximum(given(seen, h["pr"], z, fill), 0).sum(-1)
    print(f"{fill.sum()} squares left out: with CHELSA {jumps(year, fill, seen, z)}; carried {jumps(mended, fill, seen, z)}")
    rows = list(csv.DictReader(open(Path(__file__).parents[1] / "checks/data/haduk_split.csv")))
    key = next(k for k in rows[0] if k != "part")
    build = np.zeros(land.shape, bool)
    for q in rows:
        if q["part"] == "build":
            e, n = (int(v) for v in q[key].split("_"))
            build[max(1230 - (n + 1) * 100, 0):1230 - n * 100, e * 100:(e + 1) * 100] = True
    r, c = np.indices(land.shape)
    coast = seen & build & binary_dilation(~seen, np.ones((3, 3))) & np.isfinite(w["pr"]).all(-1)
    fold = np.random.default_rng(0).integers(FOLDS, size=(123, 66))[r // 10, c // 10]
    back = {k: np.full((*land.shape, 12), np.nan) for k in ("pr", "tas")}
    for i in range(FOLDS):
        hide = coast & (fold == i)
        for k, v in back.items():
            v[hide] = given(seen & build & ~hide, h[k], z, hide)
    block = np.unique((r // 100 * 100 + c // 100)[coast], return_inverse=True)[1]
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(block.max() + 1, size=block.max() + 1), minlength=block.max() + 1)[block] for _ in range(1000)]
    print(f"{coast.sum()} hidden squares in {block.max() + 1} building squares of 100 km")
    for k, how, unit in (("pr", np.sum, "mm a year"), ("tas", np.mean, "K")):
        true, a, b = how(h[k][coast], -1), how(w[k][coast], -1), how(back[k][coast], -1)
        fall = np.abs(a - true) - np.abs(b - true)
        print(f"{k}, {unit}: miss {np.abs(a - true).mean():.3g} by CHELSA, {np.abs(b - true).mean():.3g} carried; lean {(a - true).mean():+.3g}, {(b - true).mean():+.3g}; nine in ten under {np.quantile(np.abs(a - true), 0.9):.3g}, {np.quantile(np.abs(b - true), 0.9):.3g}; better in {np.mean([(fall * d).sum() > 0 for d in draws]):.1%} of draws")


if __name__ == "__main__":
    main(*sys.argv[1:])
