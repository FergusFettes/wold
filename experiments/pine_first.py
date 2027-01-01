"""How much deep peat could a wood keep off, if it stood on all ground from the first year? A bound. See pine_first.yaml. Runs on the engine's copy of fine_steps.diff.

grow CORES          three draws, open and six arms, seed 0, 20 mended steps
judge RIVALS WOLD_OUT STORE COUNTRIES TENTHS POINTS"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import error_bars as eb
import fine_steps as fs
import two_leaks as tl
import wet_hills as wh
import whole_range as wr
from wold.engine.params import CANOPY, VALUE

WOODS = {  # by wold's own rule or not; more of the rain caught than on open ground; more breathed, of what the air asks (wood_drinks.yaml)
    "own": (True, 0.0, 0.0),
    "pine": (False, 0.24, 0.18),
    "top": (False, VALUE["interception"], 0.0),
    "none": (False, 0.0, 0.0),
}
ARMS = [f"{w}-{how}" for w in ("own", "pine", "top") for how in ("ever", "until")]
SPLIT = ("none-ever", "own-moss")  # which half of `own-ever` does it: the moss's thirst off and no wood; the wood and the moss as on open ground
COLD, WET = 14.0, 400


def wooded(wood, how):
    own, caught, breathed = WOODS[wood]

    class Wood(fs.Last):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._wood = np.ones(self.seen.shape[1:], bool)

        def _canopy(self):
            c, d = super()._canopy()
            return (np.where(self._wood, VALUE["interception"] * CANOPY["forest"][0], c), np.where(self._wood, CANOPY["forest"][1], d)) if own else (c, d)

        def reshape(self, *a, **kw):
            got = super().reshape(*a, **kw)
            if how == "until":
                self._wood &= ~np.asarray(kw["bog"], bool).any(0)
            elif how == "ever":
                self._moss = np.zeros_like(self._moss)
            return got

        def year(self, climate, keep=False):
            w = self._wood.any(-1)[:, None]
            return super().year(climate | {"pr": climate["pr"] * np.where(w, 1 - caught, 1), "pet": climate["pet"] * np.where(w, 1 + breathed, 1)}, keep)

    return Wood


def one(job):
    u, rows, arm = job
    cls = fs.Last if arm == "open" else wooded(*arm.split("-"))
    with patch.object(eb, "Engine", cls), patch.dict(wr.CLOCK, steps=20):
        return wr.one(("s", u, "", rows, 0))


def lost(job):
    u, rows, arm = job
    made = []

    class Seen(wooded(*arm.split("-"))):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    with patch.object(eb, "Engine", Seen), patch.dict(wr.CLOCK, steps=20):
        wr.one(("s", u, "", rows, 0))
    return float(np.abs(made[0].residual()).max())


def grow(folder, kept, cores, arms=("open", *ARMS)):
    at, t, ground = np.load(Path(folder) / "out/whole-sample.npz")["at"].T, time.time(), str(Path(folder) / "out/prepared.npz")
    u = wh.drawn(folder)
    with ProcessPoolExecutor(int(cores), initializer=tl.loam, initargs=(ground,)) as pool:
        for n in wh.NEAR:
            for arm in arms:
                bits = np.array_split(np.arange(at.shape[1]), 25)
                got = list(pool.map(one, [(u[n], (at[0][b], at[1][b]), arm) for b in bits]))
                z = {v: np.concatenate([q[v] for q in got]) for v in got[0]}
                if arm == "open":
                    was = np.load(fs.path(kept, n, 20, 1, True))["deep"]
                    print(f"{n} open beside round 12's: same to the bit {bool((z['deep'] == was).all())}", flush=True)
                np.savez_compressed(Path(kept) / f"wood-{n}-{arm}.npz", **z)
    print(f"{time.time() - t:.0f} s")


def books(folder, cores):
    """Water and peat not accounted for, 60 fifths by lot."""
    at, ground, u = np.load(Path(folder) / "out/whole-sample.npz")["at"].T, str(Path(folder) / "out/prepared.npz"), wh.drawn(folder)
    rows = at[:, np.random.default_rng(13).choice(at.shape[1], 60, replace=False)]
    with ProcessPoolExecutor(int(cores), initializer=tl.loam, initargs=(ground,)) as pool:
        for arm, worst in zip(ARMS, pool.map(lost, [(u["d0083"], tuple(rows), a) for a in ARMS]), strict=True):
            print(f"{arm}: books out by {worst:.1e} mm at most")


def judge(folder, kept, rivals, out, store, countries, tenths, points):
    import whole_last as wl
    import whole_loam as lo

    f = Path(folder) / "out"
    t = wl.told([str(f / "prepared.npz"), rivals, out, store, countries, str(f), tenths, str(f / "whole-sample.npz"), str(f / "whole"), points])
    t.z["stands"] = np.ones(len(t.z["dated"]))
    r, w, rain = [wl.ratios(t, h) for h in range(3)], np.ones((len(t.z["at"]), 1)), lo.Rain(t)
    g = t.g
    hill = ((g["tas"].max(1) < COLD) & ((g["pr"] - g["sun"]).sum(1) >= WET))[t.n][t.r]
    nation, known = rain.nation[t.r], t.s.known[t.r]
    print("fifths of the sample that speak for cold wet ground, England, Wales, Scotland:", [int((hill & known & (nation == c)).sum()) for c in range(3)])
    won = {}
    for n in wh.NEAR:
        y, cold = {}, {}
        for arm in ("open", *ARMS, *SPLIT):
            z = np.load(Path(kept) / f"wood-{n}-{arm}.npz")
            got = np.array([[q[k] for k in wl.KEYS] for q in tl.Mixed(t, {v: np.nan_to_num(z[v].astype("f4"))[:, None] for v in lo.V})(w)])
            bog = (np.nan_to_num(z["deep"])[t.nat] >= t.cut) * t.z["share"] * known
            y[arm], cold[arm] = got[0][:3], np.array([bog[hill & (nation == c)].sum() for c in range(3)])
            print(f"{n} {arm:10s} whole, filter, test {', '.join(f'{v:.1f}' for v in lo.scores(got, r))}; {lo.by_mark(got, r)}")
        for arm in (*ARMS, *SPLIT):
            gone, far = 100 * (1 - y[arm] / y["open"]), 100 * (1 - cold[arm] / np.maximum(cold["open"], 1e-9))
            ok = gone[1] >= 25 and gone[2] <= gone[1] / 2
            won[arm] = won.get(arm, 0) + int(ok)
            print(f"    {n} {arm:10s} takes, % of deep peat, England, Wales, Scotland {gone.round().astype(int).tolist()}; on cold wet ground {far.round().astype(int).tolist()}; {'meets' if ok else 'misses'} the rule")
    print("draws of three that meet the rule:", won, "; worth following:", [a for a, v in won.items() if v >= 2] or "none")


if __name__ == "__main__":
    {"grow": grow, "books": books, "judge": judge, "split": lambda folder, kept, cores: grow(folder, kept, cores, SPLIT)}[sys.argv[1]](*sys.argv[2:])
