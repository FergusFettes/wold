"""One rule of peat at a time on build squares of the peat maps, beside the plain run (peat_rules.yaml).

uv run --with zarr python experiments/peat_rules.py IN.npz STORE RUN50.zarr SQUARES '{}' '{"drowned": true}' ..."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import zarr
from bog_growth import BRITAIN
from peat_nation import month, take
from scipy.interpolate import RegularGridInterpolator
from wet_ground import ROOT

from wold.history.peat import BOG_M, RULES, START, bogs, fens
from wold.store import fetch

KINDS = {  # name: metres above the sea, rain in mm a year, slope in degrees
    "low and dry, under 800 mm": lambda h, r, s: (h < 200) & (r < 800),
    "low and wet, under 1 degree": lambda h, r, s: (h < 200) & (r >= 800) & (s < 1),
    "low and wet, steeper": lambda h, r, s: (h < 200) & (r >= 800) & (s >= 1),
    "hills, under 3 degrees": lambda h, r, s: (h >= 200) & (r >= 800) & (s < 3),
    "hills, steeper": lambda h, r, s: (h >= 200) & (r >= 800) & (s >= 3),
}

CEILING = RegularGridInterpolator(  # Granlund 1932, figures 30 and 32, southern Sweden: width of a bog, m; rain, mm a year; greatest height over its edge, m
    ([100, 200, 400, 800, 1000], [500, 550, 600, 700, 800, 900, 1000]),
    [[0.3, 0.57, 0.83, 1.0, 1.17, 1.33, 1.5], [0.3, 0.9, 1.2, 1.48, 1.67, 1.9, 2.2], [0.5, 1.38, 1.7, 2.1, 2.28, 2.66, 3.13], [0.58, 1.62, 2.12, 2.75, 2.93, 3.55, 4.4], [0.6, 1.65, 2.2, 2.87, 3.1, 3.9, 4.75]])


def over(depth, rain, slope, far):
    """Of the bogs on ground under 1 degree and 1,000 mm of rain, how many there are and the share deeper than Granlund's highest of their width and rain."""
    k = (depth >= BOG_M) & (slope < 1) & (rain <= 1000)
    top = CEILING(np.c_[np.clip(4 * far[k], 100, 1000), np.clip(rain[k], 500, 1000)])
    return f"{k.sum()} bogs on flat ground under 1,000 mm, {np.mean(depth[k] > top) if k.any() else 0:.0%} over Granlund's ceiling"


def one(args):
    path, s, rule, wet = args
    p, at = take(np.load(path), s)
    first = lambda age: {k: v[:1] if k == "pet" else v for k, v in at(age).items()}  # noqa: E731
    options = {k: v for k, v in RULES["plain"].items() if k != "sea"} | {"told": True} | json.loads(rule) | month(20)
    if wet:
        return fens(p, first, **options)
    options.pop("told", None)  # of fens alone
    return bogs(p, first, **options)[0]


def main(path: str, store: str, old: str, many: str, *rules: str) -> None:
    z, m, f = np.load(path), np.load(ROOT / "checks/data/peat_map.npz"), fetch(BRITAIN, "open", store).fields
    at = z["at"]
    v = {k: f[k][at[:, 0], at[:, 1]] for k in ("pr", "pet", "elevation", "slope")}
    rain, spare = v["pr"].sum(-1), v["pr"].sum(-1) - v["pet"].sum(-1)
    built = np.flatnonzero(m["part"][at[:, 0], at[:, 1]] == 1)
    s = np.sort(built[np.random.default_rng(1).permutation(len(built))[: int(many)]])
    mapped = m["percent"][at[s, 0], at[s, 1]] >= 50
    wet = s[z["floodplain"][s] > 0.01]
    some, dry = m["percent"][at[wet, 0], at[wet, 1]] >= 10, rain[wet] < 800
    print(f"{len(s)} build squares, peat mapped on {mapped.mean():.0%}; {len(wet)} with floodplain, {dry.sum()} of them under 800 mm; a tenth of the square mapped as peat on {some[dry].mean():.0%} of these and {some[~dry].mean():.0%} of the others")
    found = lambda a: f"finds {(a & mapped).sum() / mapped.sum():.0%}, right {(a & mapped).sum() / max(a.sum(), 1):.0%}"  # noqa: E731
    wettest = lambda a: spare[s] >= np.sort(spare[s])[-max(a.sum(), 1)]  # noqa: E731
    flat = lambda d: over(d, rain[s], v["slope"][s], z["p_to_channel"][s])  # noqa: E731
    g = zarr.open_group(old, mode="r")
    theirs = np.where(g["wetland_type"][-1][at[s, 0] + 10, at[s, 1] + 250] == 255, 0, g["peat_depth"][-1][at[s, 0] + 10, at[s, 1] + 250] / 100)
    print(f"landsim, run50: peat on {np.mean(theirs >= BOG_M):.1%}; {found(theirs >= BOG_M)}; as many of the wettest: {found(wettest(theirs >= BOG_M))}; over 0.5 m: {found(theirs > 0.5)}; {flat(theirs)}")
    parts = lambda a: np.array_split(a, max(len(a) // 100, 1))  # noqa: E731
    with ProcessPoolExecutor(2) as pool:
        for rule in rules:
            depth = np.concatenate([d[:, 0] for d in pool.map(one, [(path, q, rule, False) for q in parts(s)])], 1)
            low = np.concatenate([d[:, 0] for d in pool.map(one, [(path, q, rule, True) for q in parts(wet)])], 1)
            bog, ever = depth[-1] >= BOG_M, (depth >= BOG_M).any(0)
            begun = START - 100 * (1 + (depth >= BOG_M).argmax(0)[ever])
            print(f"\n{rule}: bogs on {bog.mean():.1%}; {found(bog)}; as many of the wettest: {found(wettest(bog))}; bogs over 0.5 m: {found(depth[-1] > 0.5)}")
            print(f"  begun, years ago, tenths: {np.percentile(begun, [90, 50, 10]).round().tolist()}; land with bog 9,000, 6,000 and 3,000 years ago: {[f'{(depth[(START - a) // 100 - 1] >= BOG_M).mean():.0%}' for a in (9000, 6000, 3000)]}")
            print(f"  fens: {np.mean(low[-1] >= BOG_M):.0%} of floodplains, tenths of depth {np.percentile(low[-1], [10, 50, 90]).round(2).tolist()} m; {', '.join(f"{n}: on {np.mean(low[-1][k] >= BOG_M):.0%}, {np.mean(low[-1][k & some] >= BOG_M):.0%} where a tenth is mapped" for n, k in (("under 800 mm", dry), ("wetter", ~dry)))}")
            print(f"  {flat(depth[-1])}")
            for name, kind in KINDS.items():
                k = kind(v["elevation"][s], rain[s], v["slope"][s])
                d = depth[-1][k & bog]
                print(f"  {name:28s} {k.sum():4d} squares: bogs {bog[k].mean():.0%}, mapped {mapped[k].mean():.0%}; depth, tenths {np.percentile(d, [10, 50, 90]).round(2).tolist() if len(d) else '-'} m")


if __name__ == "__main__":
    main(*sys.argv[1:])
