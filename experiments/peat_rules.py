"""One rule of peat at a time on build squares of the peat maps, beside the plain run (peat_rules.yaml).

uv run python experiments/peat_rules.py IN.npz STORE SQUARES '{}' '{"drowned": true}' ..."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from bog_growth import BRITAIN
from peat_nation import month, take
from wet_ground import ROOT

from wold.history.peat import BOG_M, START, bogs, fens
from wold.store import fetch

KINDS = {  # name: metres above the sea, rain in mm a year, slope in degrees
    "low and dry, under 800 mm": lambda h, r, s: (h < 200) & (r < 800),
    "low and wet, under 1 degree": lambda h, r, s: (h < 200) & (r >= 800) & (s < 1),
    "low and wet, steeper": lambda h, r, s: (h < 200) & (r >= 800) & (s >= 1),
    "hills, under 3 degrees": lambda h, r, s: (h >= 200) & (r >= 800) & (s < 3),
    "hills, steeper": lambda h, r, s: (h >= 200) & (r >= 800) & (s >= 3),
}


def one(args):
    path, s, rule, wet = args
    p, at = take(np.load(path), s)
    first = lambda age: {k: v[:1] if k == "pet" else v for k, v in at(age).items()}  # noqa: E731
    options = json.loads(rule) | month(20)
    return fens(p, first, **options) if wet else bogs(p, first, **options)[0]


def main(path: str, store: str, many: str, *rules: str) -> None:
    z, m, f = np.load(path), np.load(ROOT / "checks/data/peat_map.npz"), fetch(BRITAIN, "open", store).fields
    at = z["at"]
    v = {k: f[k][at[:, 0], at[:, 1]] for k in ("pr", "pet", "elevation", "slope")}
    rain, spare = v["pr"].sum(-1), v["pr"].sum(-1) - v["pet"].sum(-1)
    built = np.flatnonzero(m["part"][at[:, 0], at[:, 1]] == 1)
    s = np.sort(built[np.random.default_rng(1).permutation(len(built))[: int(many)]])
    mapped = m["percent"][at[s, 0], at[s, 1]] >= 50
    wet = np.sort(s[z["floodplain"][s] > 0.01][:150])
    print(f"{len(s)} build squares, peat mapped on {mapped.mean():.0%}; {len(wet)} with floodplain")
    parts = lambda a: np.array_split(a, max(len(a) // 100, 1))  # noqa: E731
    with ProcessPoolExecutor(2) as pool:
        for rule in rules:
            depth = np.concatenate([d[:, 0] for d in pool.map(one, [(path, q, rule, False) for q in parts(s)])], 1)
            low = np.concatenate([d[:, 0] for d in pool.map(one, [(path, q, rule, True) for q in parts(wet)])], 1)
            bog, ever = depth[-1] >= BOG_M, (depth >= BOG_M).any(0)
            most = spare[s] >= np.sort(spare[s])[-max(bog.sum(), 1)]
            found = lambda a: f"finds {(a & mapped).sum() / mapped.sum():.0%}, right {(a & mapped).sum() / max(a.sum(), 1):.0%}"  # noqa: E731
            begun = START - 100 * (1 + (depth >= BOG_M).argmax(0)[ever])
            print(f"\n{rule}: bogs on {bog.mean():.1%}; {found(bog)}; as many of the wettest: {found(most)}; bogs over 0.5 m: {found(depth[-1] > 0.5)}")
            print(f"  begun, years ago, tenths: {np.percentile(begun, [90, 50, 10]).round().tolist()}; land with bog 9,000, 6,000 and 3,000 years ago: {[f'{(depth[(START - a) // 100 - 1] >= BOG_M).mean():.0%}' for a in (9000, 6000, 3000)]}")
            print(f"  fens: {np.mean(low[-1] >= BOG_M):.0%} of floodplains, tenths of depth {np.percentile(low[-1], [10, 50, 90]).round(2).tolist()} m")
            for name, kind in KINDS.items():
                k = kind(v["elevation"][s], rain[s], v["slope"][s])
                d = depth[-1][k & bog]
                print(f"  {name:28s} {k.sum():4d} squares: bogs {bog[k].mean():.0%}, mapped {mapped[k].mean():.0%}; depth, tenths {np.percentile(d, [10, 50, 90]).round(2).tolist() if len(d) else '-'} m")


if __name__ == "__main__":
    main(*sys.argv[1:])
