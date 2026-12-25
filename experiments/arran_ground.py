"""Arran at 100 m from 11,700 years ago: whether the squares' sums hold, what moves, and what a year costs (arran_ground.yaml).

uv run python experiments/arran_ground.py SQUARES CELLS PEAT_IN.npz BOGS.npz LINES.npz [usual]     WOLD_RAW_PATH set; a minute"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold.exchange import Dealt, MapGround, aged
from wold.finer import FineGround
from wold.history.coast import coast
from wold.history.grown import Grown
from wold.sources import Raw
from wold.store import fetch, load_manifest

BOX, START, FORESHORE = (185_000, 619_000, 207_000, 653_000), 11_700, 0.01


def ground(squares, cells, inputs, bogs, lines, usual=False, none=False, block=10, years=START, seed=1):
    raw, bare = Raw.default(download=False), MapGround(squares, BOX)
    base = aged(squares, BOX, bare.at, START)
    grown = Grown.read(Path(inputs), Path(bogs), *bare.squares, START, bare=True)
    grown = grown.in_parts() if usual else grown
    grown = replace(grown, bog=grown.bog * 0) if none else grown
    by_square = MapGround(squares, BOX, block, Dealt(raw, *bare.squares, bare.fields["dtr"], base, years, seed), 4, grown, lines)
    f, res = fetch(BOX, "open", cells).fields, load_manifest(cells, "open")["res"]
    shore = coast(raw, f["land_fraction"], f["elevation"], BOX, res, FORESHORE)
    at = np.nonzero((np.nan_to_num(f["site_fraction[class]"])[..., 1:].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1))
    return FineGround(by_square, cells, BOX, aged(cells, BOX, at, START), shore, storms=seed)


def main(squares, cells, inputs, bogs, lines, which=""):
    t = time.time()
    g = ground(squares, cells, inputs, bogs, lines, usual=which == "usual")
    s = g.under_squares
    print(f"made in {time.time() - t:.0f} s; {len(g.of):,} land cells in {len(s.at[0])} squares, {g.strays} cells in another's square; {g.lent:.2%} of the ground takes another kind's water")
    n = len(s.at[0])
    by = lambda v: np.stack([np.bincount(g.of, x, n) for x in v.T], 1) / 100  # noqa: E731
    print("  each kind's share, cells less square, most in any square:", dict(zip([c.name for c in g.classes], np.abs(by(g.area) - s.land_share[s.at])[np.bincount(g.of, minlength=n) >= 90].max(0).round(2), strict=False)))
    print("  cells stand over their square's height by", np.percentile(np.abs(g.above), [50, 90]).round(0), "m, middle and one in ten; January to July colder by up to", np.abs(g.fields["tas"] - fetch(BOX, "open", cells).fields["tas"][g.at]).max().round(1), "K")
    was, y0 = None, 0
    for age in (11_600, 11_000, 9_000, 7_000, 5_000, 3_000, 0):
        y0 = START - age - (10 if age == 0 else 0)
        t = time.time()
        s.last = None
        s.done = {}
        f = g.forcing(range(y0, y0 + 10))
        took = (time.time() - t) / 10
        share, bog = f["site_fraction"][0], f["site_fraction"][0][..., -1]
        coarse = s.share[s.at][:, -1]
        whole = np.bincount(g.of, minlength=n) >= 90
        off = np.abs(by(g.areas[:, -1:])[:, 0] - coarse)[whole]
        d = np.minimum(f["water_depth"][-1], 3)[g.at][..., 3:9].mean(-1)
        wet = (d < 0.3) & (g.areas > 0.05)
        flat = np.isfinite(f["water_depth"]).all() and np.isfinite(f["wetness"]).all() and np.isfinite(f["aet_pet_tm"]).all()
        print(f"{age:6,} years ago: land {1 - share[..., 0][g.at].mean():.3f}, bog {bog[g.at].mean():.3f} of it for {coarse.mean():.3f} by square, off by {off.max():.3f} at most in a whole square; cells with any bog {(bog[g.at] > 0).mean():.2f}, more than half {(bog[g.at] > 0.5).mean():.2f}; summer water within 0.3 m on {(wet * g.areas).sum() / g.areas.sum():.2f}; young soil {(f['soil_maturity'][0][g.at] < 1000).sum()} cells; gust {np.percentile(f['gust'][:, *g.at].max(0).max(-1), [50, 99]).round(0)}; all told {flat}; {took:.2f} s a year")
        g.accept(y0 + 9, {"crown_cover": np.where(np.isfinite(share), 0.6, 0)[...]})
        was = bog
    return was


if __name__ == "__main__":
    main(*sys.argv[1:])
