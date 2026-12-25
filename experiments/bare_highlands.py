"""Why the Highlands of a fast run have few trees: how much ground each set of bogs tells as bog, and the tree cover beside it (bare_highlands.yaml).

uv run python experiments/bare_highlands.py STORE NATION.npz PARTS.npz RUN.npz     WOLD_RAW_PATH set; seconds"""

import sys

import numpy as np
from peat_missed import scottish_soils

from wold.engine.core import FLOODED
from wold.history.grown import lasting
from wold.history.guard import BRITAIN
from wold.history.peat import BOG_M
from wold.sources import Raw
from wold.store import fetch, load_manifest

EVERY, NORTH_M, EAST_M = 4, 690_000, 350_000  # the Highlands and islands, roughly: north of Loch Lomond and west of the Cairngorms' east end


def main(store, nation, parts, run):
    f, kinds = fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")["classes"]
    with np.load(nation) as u, np.load(parts) as p, np.load(run) as h:
        at = p["at"]
        own = {tuple(a): i for i, a in enumerate(u["at"].tolist())}
        s = np.array([own[tuple(a)] for a in at.tolist()])
        age, whole, fifths = u["age"], lasting(u["bog"][:, 0][:, s] / 100, BOG_M), lasting(p["bog"], BOG_M)
        cell = {int(c): i for i, c in enumerate(h["cell"])}
        i = np.array([cell.get(int(r // EVERY * 165 + c // EVERY), -1) for r, c in at])
        cover, land, deep = h["layer/cover"][:, i] / 100, (h["land"][:, i] > 0) & (i >= 0), u["bog"][:, 0][:, s] / 100
        assert np.array_equal(h["years_bp"], age)
    r, c = at.T
    share = np.nan_to_num(f["site_fraction[class]"][r, c]).astype(float)
    dry = np.array([not k["treeless"] for k in kinds])
    hill = dry & ~np.isin([k["name"] for k in kinds], FLOODED)
    slopes, trees = share[:, hill].sum(1), share[:, dry].sum(1)
    high = (r < 1230 - NORTH_M // 1000) & (c < EAST_M // 1000)
    soil = scottish_soils(Raw.default(download=False))
    part = np.load("checks/data/peat_map.npz")["part"][r, c] == 1
    for t in (9000, 7000, 5000, 3000, 0):
        k = int(np.argmin(np.abs(age - t)))
        for name, where in (("Highlands", high), ("the rest", ~high)):
            on = land[k] & where & (slopes > 0)
            wet, fifth = whole[k][on], fifths[k][on].mean(1)
            g, w = slopes[on], np.ones(on.sum())
            cov = cover[k][on]
            print(f"{t:5} {name:10} {on.sum():5} squares: ground told bog, usual {(g * wet).mean():.2f}, parts {(g * fifth).mean():.2f}; bogs' squares {wet.mean():.2f} and {(fifth > 0).mean():.2f}. Tree cover {cov.mean():.2f}; with usual bog {cov[wet].mean() if wet.any() else np.nan:.2f}, without {cov[~wet].mean():.2f}")
            if t == 5000:
                d = deep[k][on]
                for lo, hi in ((0, 0.001), (0.001, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1, 9)):
                    q = (d >= lo) & (d < hi)
                    if q.any():
                        print(f"        usual peat {lo} to {hi} m: {q.sum():4} squares, cover {cov[q].mean():.2f}, ground no bog may take {(trees[on] - g)[q].mean():.2f}, parts bog on {(g * fifth)[q].mean():.2f}")
                left = (trees[on] - g)[wet]
                print(f"        in usual bog squares: cover {cov[wet].mean():.3f}, bank and floodplain {left.mean():.3f}; cover over that ground {np.minimum(cov[wet], left).sum() / cov[wet].sum():.2f} of all cover; rank with it {np.corrcoef(np.argsort(np.argsort(cov[wet])), np.argsort(np.argsort(left)))[0, 1]:.2f}")
                by = share[on][wet].mean(0)
                print("        their ground by kind, all but the first three told bog:", {k["name"]: round(float(v), 2) for k, v in zip(kinds, by, strict=True)})
                no = cov[~wet].sum() / trees[on][~wet].sum()
                would = no * (trees[on] - g * fifth)
                print(f"        if ground that is no bog had the cover of squares without, {no:.2f}: usual {(no * (trees[on] - g * wet)).mean():.2f}, parts {would.mean():.2f}")
    on = high & part & np.isfinite(soil["peat"][r, c]) & (slopes > 0)
    print(f"today, {on.sum()} building squares of the Highlands: mapped peat {soil['peat'][r, c][on].mean():.2f}, peaty tops {soil['peaty top'][r, c][on].mean():.2f}; usual bog {(slopes * whole[-1])[on].mean():.2f}, parts {(slopes * fifths[-1].mean(1))[on].mean():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
