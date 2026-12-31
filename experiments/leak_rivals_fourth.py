"""Bogs by what sources say each rock carries, and over floors as measured (leak_rivals.yaml, fourth round). Building squares alone.

OUT, STORE, COUNTRIES as leak_rivals.py. ARMS is a folder with ways.npz (pan_nation.py `streams`) and its growths by the sun, sun-working-SEED.npz.
uv run python experiments/leak_rivals_fourth.py check OUT STORE ARMS                          a saved growth on tight soil, grown again on 250 fifths
uv run python experiments/leak_rivals_fourth.py grow OUT STORE ARMS TO.npz PROCESSES SEED [FLOOR ...]    tight fifths, shut or over GLEY:DEEP, mm a day
uv run --with scikit-learn python experiments/leak_rivals_fourth.py score OUT STORE COUNTRIES ARMS FLOORS.npz"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pan_nation
import peat_sample
import tight_leak
from bog_set import CLOGS, SIDE
from peat_early import CLAYEY, Sloping

from wold.engine.core import _look
from wold.engine.held import PERCH_DEPTH_M
from wold.history import nation, peat
from wold.history.guard import LAID, before
from wold.sources.ground import DRIFT_UNITS, ROCK_FLOW, ROCK_UNITS, SUPERFICIAL, flows

INPUT = "peat-nation-a1ade48-coast/in-sea-open.npz"
FLOORS = ("shut", "0.1:0.05", "0.3:0.15", "1.0:0.4")
DEEP_PEAT_M = 0.4
SOURCED = {"coal_bearing": 16.0, "mudstone_shale": 3.0, "siltstone_heterolithic": 3.0}
TIMES = ("older_hard_rock", "coal_bearing", "mudstone_shale", "siltstone_heterolithic")
ROCKS = {"now": {}, "sourced": SOURCED, "three times, no source": {k: 3 * ROCK_FLOW[k] for k in TIMES}}


def tight(path, f, way, rocks):
    """Which fifths shed less than their spare rain by the sun, with the flows of `rocks` changed; and whether there is any."""
    q = np.load(peat_sample.PICKED)
    r, c = q["at"].T
    rock, drift = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit"))
    drift = np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)
    own, below, down = flows(rock, drift)
    for name, flow in rocks.items():
        below = np.where(rock == ROCK_UNITS.index(name), flow, below)
    with np.load(path) as z:
        spare = (z["k_pr"][q["square"]] - z["k_sun"][q["square"]]).sum(1) / 365.25
    _, _, slope, there = f["parts"]
    fall = slope / (2 * way[:, None])
    return there & (1000 * (own[:, None] * fall + np.minimum(below[:, None] * fall, down[:, None])) < spare[:, None]), there


class Floored(Sloping):
    """Water sinks through the layer under wet mineral soil and thin peat at `gley`, and under deep peat at `deep`, mm a day."""

    gley = deep = None

    def _derive(self):
        super()._derive()
        thick = self.boggy & (self.places.soil_depth >= DEEP_PEAT_M)
        self._sink = np.ascontiguousarray(np.where(self._base > 0, np.where(thick, self.deep, self.gley), 0.0))


def one(args):
    path, s, way, tan, clayey, floor, seed = args
    if floor == "shut":
        return pan_nation.one((path, s, way, tan, clayey, "tight", "sun", "working", seed))[-1]
    gley, deep = map(float, floor.split(":"))
    with np.load(path) as z:
        p, at = nation.take(z, s)
    n = (len(s), 1)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.zeros(n, bool), perch=np.full(n, PERCH_DEPTH_M), perch_leak=np.full(n, gley))
    Working = type("Working", (Floored,), {"clayey": clayey[:, None], "clogs": CLOGS, "side": float(SIDE) * 1000 / _look(p.texture, (2,))[..., 0], "gley": gley, "deep": deep})
    with patch.object(peat, "Engine", Working):
        bog, lost = peat.bogs(p, lambda age: {k: v[1:2] if k == "pet" else v for k, v in at(age).items()}, 1, seed=seed, washes=peat.WASHED, **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def ready(out, store, arms):
    f = tight_leak.ground(store)
    q = np.load(peat_sample.PICKED)
    r, c = q["at"].T
    clayey = np.isin(np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int), [SUPERFICIAL.index(k) for k in CLAYEY])
    with np.load(Path(arms) / "ways.npz") as w:
        assert (w["at"] == q["at"]).all()
        ways = {k: w[k].astype(float) for k in ("mapped", "undug")}
    return Path(out) / INPUT, f, q["square"], clayey, ways


def check(out, store, arms):
    path, f, s, clayey, ways = ready(out, store, arms)
    r, k = np.nonzero(tight(path, f, ways["mapped"], {})[0])
    b = np.random.default_rng(5).permutation(len(r))[:250]
    r, k = r[b], k[b]
    way, tan, _, _ = f["parts"]
    t = time.time()
    got = pan_nation.one((path, s[r], way[r, k], tan[r, k], clayey[r], "tight", "sun", "working", 0))[-1]
    was = np.load(Path(arms) / "sun-working-0.npz")["bog"][0, -1, r, k]
    print(f"250 tight fifths grown again in {time.time() - t:.0f} s: apart by {np.abs(got - was).max():.2e} m at most; middle {np.median(was):.2f} m; deep {100 * (got >= 0.4).mean():.0f} % and {100 * (was >= 0.4).mean():.0f} %")


def grow(out, store, arms, to, processes, seed, *floors):
    path, f, s, clayey, ways = ready(out, store, arms)
    r, k = np.nonzero(tight(path, f, ways["mapped"], {})[0] | tight(path, f, ways["undug"], {})[0])
    way, tan, _, there = f["parts"]
    floors, t = floors or FLOORS, time.time()
    bits = np.array_split(np.random.default_rng(0).permutation(len(r)), max(1, len(r) // 250))
    bog, jobs = np.full((len(floors), *way.shape), np.nan, "f4"), [(i, b) for i in range(len(floors)) for b in bits]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (i, b), got in zip(jobs, pool.map(one, [(path, s[r[b]], way[r[b], k[b]], tan[r[b], k[b]], clayey[r[b]], floors[i], int(seed)) for i, b in jobs]), strict=True):
            bog[i][r[b], k[b]] = got
    np.savez_compressed(to, at=np.load(peat_sample.PICKED)["at"], floors=np.array(floors), bog=bog)
    print(f"seed {seed}: {len(r)} of {there.sum()} fifths, {time.time() - t:.0f} s; over 0.4 m, % of them:", {a: round(100 * float((v[r, k] >= 0.4).mean()), 1) for a, v in zip(floors, bog, strict=True)}, flush=True)


def score(out, store, countries, arms, floors):
    import leak_rivals as lr
    import leak_rivals_deep as ld

    d = ld.Deep(out, store, countries)
    path, f, _, _, ways = ready(out, store, arms)
    on, t = d.known, (d.deep >= 0.5).astype(float)
    least = np.where(d.scots, 0.5, 0.4)[:, None]
    wild = (d.high >= 350) | (d.g.slope >= 11)
    grown = [np.load(Path(arms) / f"sun-working-{n}.npz") for n in range(3)]
    for z in grown:
        assert (z["at"] == d.g.at).all()
    grown = [(np.nan_to_num(z["bog"][:, -1]) >= least).astype(float) for z in grown]
    fl = np.load(floors)
    over = {k: (np.nan_to_num(v) >= least).astype(float) for k, v in zip(fl["floors"].tolist(), fl["bog"], strict=True)}
    got, there = {}, f["parts"][3]
    share = lambda v: (v * there).mean(1) * d.free  # noqa: E731
    for road, way in ways.items():
        for name, rocks in ROCKS.items():
            held = tight(path, f, way, rocks)[0]
            for n, b in enumerate(grown):
                got[road, name, n] = share(np.where(held, b[0], b[1]))
            print(f"{road}, {name}: tight, % of fifths", {k: round(100 * float(held[i & on].sum() / there[i & on].sum())) for k, i in {**d.nations, "all": on}.items()})
        held = tight(path, f, way, {})[0]
        got |= {(road, f"floors {k}", 0): share(np.where(held, v, grown[0][1])) for k, v in over.items()}
        coal = tight(path, f, way, {"coal_bearing": SOURCED["coal_bearing"]})[0]
        got |= {(road, f"floors {k}, and coal's flow, looked at after", 0): share(np.where(coal, v, grown[0][1])) for k, v in over.items()}
        got |= {(road, f"looked at after: {leak} mm until 0.1 m of peat, then shut", n): share(np.where(held, b[j], b[1])) for j, leak in ((2, 0.2), (3, 1.0)) for n, b in enumerate(grown)}
    own = np.load(Path(arms) / "tight-working-0.npz")  # tight_leak.py `grow`: on `undug` streams alone
    held = tight(path, f, ways["undug"], {})[0]
    lone = own["bog"][own["arms"].tolist().index("0.35:shut")]
    print(f"floor at 0.35 m and shut: {100 * np.isfinite(lone[held]).mean():.1f} % of the tight fifths were grown")
    got["undug", "looked at after: shut, floor at 0.35 m for 0.5", 0] = share(np.where(held & np.isfinite(lone), np.nan_to_num(lone) >= least, grown[0][1]))
    places = {**d.nations, "all": np.ones(len(on), bool)}
    kinds = {"": on, "never ploughed ": on & wild, "the rest of ": on & ~wild}
    right = lambda v, i: ld.right(v + 1e-6 * np.argsort(np.argsort(d.spare)) / len(v), t, i) - ld.right(d.g.drained, t, i)  # noqa: E731
    print("known squares, deep by map %, squares half deep:", {a + b: (int((i & j).sum()), round(100 * float(d.deep[i & j].mean()), 1), int(t[i & j].sum())) for a, i in kinds.items() for b, j in places.items()})
    print("right, rain drained by slope:", {k: round(float(ld.right(d.g.drained, t, np.flatnonzero(on & i))), 1) for k, i in places.items()})
    for (road, name, n), v in got.items():
        base = got[road, "now", n]
        text = []
        for k, i in places.items():
            j = np.flatnonzero(i & on)
            text.append(f"{k} {100 * v[j].mean():.1f}, lead {right(v, j):+.1f}")
            if name.startswith("floors"):
                base = got[road, "floors shut", 0]
            if n == 0 and name not in ("now", "floors shut"):
                moved = [right(v, q) - right(base, q) for dr in d.draws for q in [dr[(i & on)[dr]]] if t[q].any()]
                text[-1] += " (moved {:+.1f}; {:+.1f} to {:+.1f})".format(right(v, j) - right(base, j), *np.nanquantile(moved, (0.05, 0.95)))
        print(f"{road}, {name}, seed {n}: " + "; ".join(text), flush=True)
        if n == 0:
            print("    grown for mapped:", {a + b: f"{100 * v[i & j].mean():.1f} for {100 * d.deep[i & j].mean():.1f}, lead {right(v, np.flatnonzero(i & j)):+.1f}" for a, i in kinds.items() if a for b, j in places.items()})
    v = got["mapped", "now", 0]
    for k, i in places.items():
        a, b = (i & on & w for w in (wild, ~wild))
        print(f"grown less mapped, {k}: never ploughed {lr.ranged(d, lambda q, a=a: 100 * (v - d.deep)[q[a[q]]].mean())}, the rest {lr.ranged(d, lambda q, b=b: 100 * (v - d.deep)[q[b[q]]].mean())}")
        for text, warm in (("July 14.5 or under", d.g.warm <= 14.5), ("July over 14.5", d.g.warm > 14.5)):
            print(f"    {text}, grown for mapped:", {n: f"{(j & warm).sum()} squares, {100 * v[j & warm].mean():.1f} for {100 * d.deep[j & warm].mean():.1f}" for n, j in (("never ploughed", a), ("the rest", b)) if (j & warm).any()})


if __name__ == "__main__":
    {"check": check, "grow": grow, "score": score}[sys.argv[1]](*sys.argv[2:])
