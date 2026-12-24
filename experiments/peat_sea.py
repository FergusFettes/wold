"""Peat on floodplains with and without the sea behind their rivers, on the building squares of the peat maps (peat_sea.yaml).

uv run python experiments/peat_sea.py IN.npz STORE LINES.npz SQUARES FEN_FLOOR.npz       SQUARES drawn from each kind of land; FEN_FLOOR is fen_floor.py's"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from peat_nation import month, take
from peat_rules import BOG_M, BRITAIN, ROOT, START

from wold.history.peat import fens
from wold.history.sea import Behind, laid_since
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch, load_manifest

RULES = {"drowned": True, "roots": True, "told": False}


def one(args):
    path, lines, s, height, sea, silt, lower = args
    p, at = take(np.load(path), s)
    first = lambda age: {k: v[:1] if k == "pet" else v for k, v in at(age).items()}  # noqa: E731
    more = {}
    if sea is not None:
        b = Behind(lines, Raw.default(), np.load(path)["at"][s], lower=lower) if sea else lambda age: np.zeros(len(s))
        more = {"height": height, "river": b, "silt": b.silt() if silt else 0.0}
    return fens(p, first, **RULES, **more, **month(20))[:, 0]


def main(path: str, store: str, lines: str, many: str, floor: str) -> None:
    z, m, f = np.load(path), np.load(ROOT / "checks/data/peat_map.npz"), fetch(BRITAIN, "open", store).fields
    at = z["at"]
    here = lambda k: f[k][at[:, 0], at[:, 1]]  # noqa: E731
    names = [c["name"] for c in load_manifest(store, "open")["classes"]]
    height = np.nan_to_num(here("height_over_stream[class]")[:, names.index("floodplain")])
    rain, high, some = here("pr").sum(-1), here("elevation"), m["percent"][at[:, 0], at[:, 1]] >= 10
    ok = (m["part"][at[:, 0], at[:, 1]] == 1) & (z["floodplain"] > 0.1)
    b = Behind(lines, Raw.default(), at)
    held = np.max([b(a) for a in range(0, START, 500)], 0) > 0
    north = at[:, 0] < 570
    kinds = {"under 10 m, dry, peat mapped": ok & (high < 10) & (rain < 800) & some, "under 10 m, dry, none mapped": ok & (high < 10) & (rain < 800) & ~some,
             "the sea reaches, wetter, peat mapped": ok & held & (rain >= 800) & some & ~north, "the sea reaches, wetter, none mapped": ok & held & (rain >= 800) & ~some & ~north,
             "Scotland, the sea reaches, peat mapped": ok & held & north & some, "Scotland, the sea reaches, none mapped": ok & held & north & ~some,
             "the sea never reaches, over 10 m": ok & ~held & (high >= 10)}
    old, fen = np.load(floor), np.full(f["elevation"].shape, np.nan)
    fen[np.ix_(1229 - old["north"].astype(int) // 1000, old["east"].astype(int) // 1000)] = old["ground"]
    drift = np.array(SUPERFICIAL)[np.nan_to_num(f["superficial_class"]).astype(int)]
    lower = laid_since(drift, f["elevation"], f["elevation"] - fen)
    low = lower[at[:, 0], at[:, 1]]
    print("ground before under today's, dry squares under 10 m, tenths:", np.percentile(low[(high < 10) & (rain < 800)], [10, 50, 90]).round(1))
    rng = np.random.default_rng(2)
    s = {k: np.sort(rng.permutation(np.flatnonzero(v))[: int(many)]) for k, v in kinds.items()}
    every, ends = np.concatenate(list(s.values())), np.cumsum([len(v) for v in s.values()])[:-1]
    out = {}
    with ProcessPoolExecutor(2) as pool:
        for name, sea in {"no level": (None, False, None), "sea": (True, False, None), "sea and silt": (True, True, None), "before": (True, True, lower)}.items():
            parts = np.array_split(np.arange(len(every)), max(len(every) // 100, 1))
            out[name] = np.split(np.concatenate(list(pool.map(one, [(path, lines, every[q], height[every[q]], *sea) for q in parts])), 1), ends, axis=1)
    for i, k in enumerate(s):
        print(f"{k}: {kinds[k].sum():,} building squares, {len(s[k])} run")
        for name, runs in out.items():
            d = runs[i]
            on = d[-1] >= BOG_M
            begun = START - 100 * (1 + (d >= BOG_M).argmax(0)[on])
            print(f"  {name:12s} peat on {on.mean():4.0%}; depth, tenths {np.percentile(d[-1][on], [10, 50, 90]).round(2).tolist() if on.any() else '-'} m; begun {np.percentile(begun, [90, 50, 10]).round().tolist() if on.any() else '-'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
