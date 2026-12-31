"""Which bogs of the release stand on a brink: ground that turns to bog or from it for a change smaller than what is known (brink_bogs.yaml).

uv run python experiments/brink_bogs.py grow SQUARES.npz OUT.npz [MOST]     # build squares of the peat map grown under every nudge, bogs alone; MOST squares, 600 if left out
uv run python experiments/brink_bogs.py tell SQUARES.npz OUT.npz            # which change sides, where they lie, and how they score
uv run python experiments/brink_bogs.py sweep SQUARES.npz OUT.npz           # the brink squares by rain, from bare ground and from a bog
uv run python experiments/brink_bogs.py lines SQUARES.npz OUT.npz           # 600 of them by the depth of peat at which ground turns to a bog's"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
NUDGES = {  # of what is not known, or is only a way of working it out
    "rain 2 % less": {"rain": 0.98}, "rain 2 % more": {"rain": 1.02},
    "other years 1": {"seed": 1}, "other years 2": {"seed": 2}, "other years 3": {"seed": 3},
    "10 steps": {"steps": 10}, "80 steps": {"steps": 80},
    "0.05 m of peat at the start": {"given": 0.05},
}  # fmt: skip
PROBES = {"a bog of 0.3 m at the start": {"given": 0.3}, "a bog from 0.08 m": {"line": 0.08}, "a bog from 0.12 m": {"line": 0.12}}
ARMS = {"release": {}} | NUDGES | PROBES
BANDS = (0, 800, 1000, 1300, 1700, 9999)  # mm a year
SLOPES = (0, 2, 5, 10, 91)


def grown(job):
    """Depth of bog today, m, at squares `s`."""
    from wold.history import nation, peat
    from wold.history.peat import RULES

    path, s, how = job
    z, rules = np.load(path), {k: v for k, v in RULES["standard"].items() if k != "sea"}
    p, at = nation.take(z, s)

    def air(age):
        k = at(age)
        return k | {"pet": k["pet"][:1], "pr": k["pr"] * how.get("rain", 1.0)}

    with patch.object(peat, "BOG_M", how.get("line", peat.BOG_M)):
        bog, _ = peat.bogs(p, air, 1, seed=how.get("seed", 0), given=how.get("given", 0.0), **nation.month(how.get("steps", 20)), **rules)
    return bog[-1, 0]


def spread(path, s, hows, parts):
    """Every way in `hows` at the same squares, in `parts` parts each, four at a time and the longest first."""
    jobs = sorted(((k, i) for k in hows for i in range(parts)), key=lambda j: -hows[j[0]].get("steps", 20))
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(jobs, pool.map(grown, [(path, s[i::parts], hows[k]) for k, i in jobs]), strict=True))
    out = {k: np.zeros(len(s)) for k in hows}
    for (k, i), v in got.items():
        out[k][i::parts] = v
    return out


def grow(path, out, most="600"):
    at, m = np.load(path)["at"], np.load(ROOT / "checks/data/peat_map.npz")
    part, percent = (m[k][at[:, 0], at[:, 1]] for k in ("part", "percent"))
    s = np.random.default_rng(5).permutation(np.flatnonzero((part == 1) & np.isfinite(percent.astype(float))))
    print(len(s), "build squares")
    s = np.sort(s[: int(most)])
    np.savez(out, s=s, percent=percent[s], **spread(path, s, ARMS, 6))


def read(path, out):
    z, d = np.load(path), np.load(out)
    s = d["s"]
    side = {k: d[k] >= ARMS[k].get("line", 0.1) for k in ARMS}
    brink = np.any([side[k] != side["release"] for k in NUDGES], axis=0)
    return z, d, s, side, brink


def tell(path, out):
    from grass_roots import apart

    z, d, s, side, brink = read(path, out)
    base, real = side["release"], d["percent"] >= 50
    every = np.stack([d[k] for k in ("release", *NUDGES)])
    print(f"{len(s)} squares, {base.sum()} bogs in the release, {brink.sum()} on the brink ({brink.mean():.1%}): {(brink & base).sum()} bog in the release, {(brink & ~base).sum()} not")
    for k in ARMS:
        if k != "release":
            both = base & side[k]
            print(f"  {k:28s} lost {np.sum(base & ~side[k]):3d}, gained {np.sum(~base & side[k]):3d}; depth where both have bog {np.median(d[k][both] / d['release'][both] - 1):+.1%} in the middle")
    deepest, least = every.max(0)[brink], every.min(0)[brink]
    print("depth of a brink square when it is most a bog, m, 10, 50, 90 %:", np.quantile(deepest, [0.1, 0.5, 0.9]).round(2), "and least:", np.quantile(least, [0.1, 0.5, 0.9]).round(2))
    print("depth in the release, squares by m:", dict(zip(("0-.05", ".05-.1", ".1-.2", ".2-.5", ".5-1", "1-2", "2+"), np.histogram(d["release"], [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 99])[0].tolist(), strict=True)))
    for name, v, edges in (("rain, mm", z["k_pr"][s].sum(-1), BANDS), ("slope, degrees", np.degrees(np.arctan(z["p_slope"][s, 0])), SLOPES)):
        for a, b in zip(edges, edges[1:], strict=False):
            k = (v >= a) & (v < b)
            print(f"  {name} {a} to {b}: {k.sum()} squares, {(k & base).sum()} bogs, {(k & brink).sum()} on the brink")
    two = side["a bog of 0.3 m at the start"] & ~base
    rain = z["k_pr"][s].sum(-1)
    print(f"bare in the release, bog today if one stood there at the start: {two.sum()} ({two.mean():.1%}), {d['a bog of 0.3 m at the start'][two].mean():.2f} m deep; rain, mm, 10, 50, 90 %: {np.quantile(rain[two], [0.1, 0.5, 0.9]).round()}; peat on the map at {real[two].mean():.1%} of them, at {real[~base & ~two].mean():.1%} of the other bare squares, at {real[base].mean():.1%} of the bogs")
    print("peat on the map:", int(real.sum()), "squares")
    for name, k in (("named and right", base & real), ("named and wrong", base & ~real), ("missed", ~base & real), ("rightly none", ~base & ~real)):
        print(f"  {name}: {k.sum()}, on the brink {(k & brink).sum()} ({(k & brink).sum() / max(k.sum(), 1):.1%})")
    at = z["at"][s]
    block = at[:, 0] // 50 * 1000 + at[:, 1] // 50
    share = lambda v: v[1][v[0]].mean()  # noqa: E731
    print("named and right, all bogs, then without brink squares:", apart(share, (base, real), (base & ~brink, real), block))
    print("share on the brink, named and right, then named and wrong:", apart(share, (base & real, brink), (base & ~real, brink), block))


def lines(path, out):
    """Bogs of the first 600 squares by the depth of peat at which ground turns to bog ground."""
    s = np.random.default_rng(1).permutation(np.load(out)["s"])[:600]
    hows = {(g, x): {"line": x, "given": g} for g in (0.0, 0.3) for x in (0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3)}
    got = spread(path, s, hows, 2)
    for g in (0.0, 0.3):
        print(f"from {g} m, squares of {len(s)} with over 0.1 m today, by the line, m:", {x: int((got[g, x] >= 0.1).sum()) for x in (0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3)})
    never = got[0.0, 0.3]
    print("peat that gathers on ground that never turned, m, 50, 90, 100 %:", np.quantile(never[never < 0.3], [0.5, 0.9, 1]).round(3))


def sweep(path, out):
    _, d, s, side, brink = read(path, out)
    rains = (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
    pick = np.flatnonzero(brink)[:40]
    hows = {(g, r): {"given": g, "rain": r} for g in (0.0, 0.3) for r in rains}
    got = spread(path, s[pick], hows, 2)
    print(f"{len(pick)} brink squares: share that end as bog, and mean depth, m, by rain")
    for g in (0.0, 0.3):
        print(f"  from {g} m:", {r: (round(float((got[g, r] >= 0.1).mean()), 2), round(float(got[g, r].mean()), 2)) for r in rains})
    on = {g: np.stack([got[g, r] >= 0.1 for r in rains]) for g in (0.0, 0.3)}
    print("  squares where the start alone decides, by rain:", dict(zip(rains, (on[0.3] & ~on[0.0]).sum(1).tolist(), strict=True)))
    lows = np.stack([got[0.0, r] for r in rains])
    print("  from bare ground, share of all runs that end between 0.1 and 0.3 m:", round(float(((lows >= 0.1) & (lows < 0.3)).mean()), 3), "just under, 0.05 to 0.1:", round(float(((lows >= 0.05) & (lows < 0.1)).mean()), 3))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {f.__name__: f for f in (grow, tell, sweep, lines)}[sys.argv[1]](*sys.argv[2:])
