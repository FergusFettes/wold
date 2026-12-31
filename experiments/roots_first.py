"""Rain spills before roots draw in two layers of soil: what the right order changes (roots_first.yaml, #168).

uv run python experiments/roots_first.py free STORE             # 900 squares, all ground without a floor, by steps a month, against 200 steps
uv run python experiments/roots_first.py floors STORE           # the same squares with bogs, fens and floodplains on their floors, the order changed over floors or not
uv run python experiments/roots_first.py peat SQUARES.npz       # 600 build squares of the peat map grown for 11,700 years, as the release does and with the order right
uv run python experiments/roots_first.py finer SQUARES.npz      # the same at 80 steps, to see which is nearer; five minutes

WOLD_RAW_PATH set. Average climate of each square, grass, the third year."""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wold.engine import DRY_GROUND, Engine
from wold.engine.core import ROOTS_FIRST, STEPS

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def ground(store):
    from grass_roots import BANDS

    from wold.engine.site import _places
    from wold.history.guard import BRITAIN
    from wold.store import fetch, load_manifest

    about, f = load_manifest(store, "open"), fetch(BRITAIN, "open", store).fields
    rain, land = f["pr"].sum(-1), np.nansum(f["site_fraction[class]"][..., 1:], -1)
    ok, rng = (land > 0.5) & np.isfinite(rain) & np.isfinite(f["bedrock_class"]), np.random.default_rng(0)
    at = np.concatenate([(k := np.argwhere(ok & (rain >= a) & (rain < b)))[rng.permutation(len(k))[:150]] for a, b in BANDS])
    p, g = _places(((store, str(n), about, {k: v[r, c] for k, v in f.items()}) for n, (r, c) in enumerate(at)), "named", "mapped")
    return replace(p, to_channel=np.full(len(at), 275.0)), {k: g[k][None].astype(float) for k in ("tas", "pr", "pet")}


def run(p, air, steps, first, rules):
    """What each place sends its streams, mm a month, (places, 12); depth to water and evaporation of each habitat."""
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", steps=STEPS | {"detailed": steps}, roots_first=first, **rules)
    for _ in range(2):
        e.year(air)
    out, evap = np.zeros((len(p.names), 12)), 0.0
    deep = np.zeros((*p.area.shape, 12))
    for m in range(12):
        was = e.books[0, :, 3].copy()
        f = e.month(*(air[k][..., m] for k in ("tas", "pr", "pet")))
        out[:, m], evap = e.books[0, :, 3] - was, evap + f["evap"][0]
        deep[..., m] = f["deep"][0]
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    return out, deep, evap, e._base > 0


def table(jobs, p, air, rules, truth):
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(partial(_job, p, air, rules), [truth, *jobs]))
    (q0, d0, e0, floor), day = got[0], 365.25 / 2 / np.pi
    on = (p.area > 0) & np.isfinite(d0).all(-1)
    wave = lambda q: np.angle((q * np.exp(-2j * np.pi * (np.arange(12) + 0.5) / 12)).sum(-1))  # noqa: E731
    print("steps, roots first | flow of a month out, mm: mean, 95 % of squares under | days late, middle | year's flow, mm | depth to water out, m, mean of months: no floor, over a floor | evaporation, mm a year: no floor, over a floor")
    for (n, first), (q, d, e, _) in zip(jobs, got[1:], strict=True):
        miss = np.abs(q - q0).mean(1)
        late = ((wave(q0) - wave(q) + np.pi) % (2 * np.pi) - np.pi) * day
        gap = np.abs(np.minimum(d, 5) - np.minimum(d0, 5)).mean(-1)
        two = lambda v, floor=floor: ", ".join(f"{v[on & k].mean():+.3f}" if (on & k).any() else "none" for k in (~floor, floor))  # noqa: E731
        print(f"{n:4d} {first:12s} | {miss.mean():.2f}, {np.quantile(miss, 0.95):.2f} | {np.median(late):+.1f} | {(q.sum(1) - q0.sum(1)).mean():+.1f} | {two(gap)} | {two(e - e0)}")


def _job(p, air, rules, job):
    return run(p, air, *job, rules)


def free(store):
    p, air = ground(store)
    table([(n, first) for n in (1, 4, 20) for first in ("never", "free ground")], p, air, dict(DRY_GROUND) | {"bog": False}, (200, "free ground"))


def floors(store):
    p, air = ground(store)
    for title, rules in (("as the engine is", {}), ("with spill_last", {"spill_last": True})):
        print(title)
        table([(n, first) for n in (4, 20) for first in ROOTS_FIRST], p, air, rules, (200, "everywhere"))


def _peat(job):
    from wold.history import nation, peat
    from wold.history.peat import RULES

    how, steps, squares, s = job
    with patch.object(peat, "Engine", partial(Engine, **how)):
        _, bog, fen, _ = nation.one((squares, s, steps, 2, RULES["standard"]))
    return bog[-1, 0], fen[-1, 0]


def finer(squares):
    """The same squares at 80 steps a month over floors, in both orders, and how far each order at 20 steps lies from that."""
    at, m = np.load(squares)["at"], np.load(ROOT / "checks/data/peat_map.npz")
    part, percent = (m[k][at[:, 0], at[:, 1]] for k in ("part", "percent"))
    s = np.sort(np.random.default_rng(5).permutation(np.flatnonzero((part == 1) & np.isfinite(percent.astype(float))))[:600])
    jobs = [(how, n) for n in (80, 20) for how in ("never", "everywhere")]
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(_peat, [({"roots_first": how}, n, squares, s[k::12]) for how, n in jobs for k in range(12)]))
    got = {j: np.concatenate([v[0] for v in made[12 * i : 12 * i + 12]]) for i, j in enumerate(jobs)}
    side = lambda j: got[j] >= 0.1  # noqa: E731
    print("bog, 80 steps, the two orders: mean", {how: round(float(np.nanmean(got[how, 80])), 4) for how in ("never", "everywhere")}, "sides apart", int(np.sum(side(("never", 80)) != side(("everywhere", 80)))))
    for truth in ("never", "everywhere"):
        for how in ("never", "everywhere"):
            t, v = got[truth, 80], got[how, 20]
            on = (t >= 0.1) & (v >= 0.1)
            print(f"  20 steps {how:10s} against 80 {truth:10s}: sides wrong {np.sum(side((how, 20)) != (t >= 0.1))}; mean depth {np.nanmean(v) - np.nanmean(t):+.4f} m; where both have bog, share out, middle and 90 %: {np.round(np.quantile(np.abs(v / t - 1)[on], [0.5, 0.9]), 4)}")
    odd = np.flatnonzero(np.any([side(j) != side(jobs[0]) for j in jobs], axis=0))
    print("  squares that change sides, depth m", {f"{h} {n}": got[h, n][odd].round(2).tolist() for h, n in jobs})


def peat(squares):
    from grass_roots import apart

    at, m = np.load(squares)["at"], np.load(ROOT / "checks/data/peat_map.npz")
    part, percent = (m[k][at[:, 0], at[:, 1]] for k in ("part", "percent"))
    s = np.sort(np.random.default_rng(5).permutation(np.flatnonzero((part == 1) & np.isfinite(percent.astype(float))))[:600])
    arms = {"never": {}, "free ground": {"roots_first": "free ground"}, "everywhere": {"roots_first": "everywhere"}}
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(_peat, [(how, 20, squares, k) for how in arms.values() for k in np.array_split(s, 4)]))
    got = {a: [np.concatenate([v[k] for v in made[4 * i : 4 * i + 4]]) for k in (0, 1)] for i, a in enumerate(arms)}
    real, block = percent[s] >= 50, at[s, 0] // 50 * 1000 + at[s, 1] // 50
    b0, f0 = got["never"]
    for a, (b, f) in got.items():
        print(f"{a}: bog {np.nanmean(b):.4f} m in the mean, fen {np.nanmean(f):.4f}; bogs over 0.1 m that changed sides {np.sum((b >= 0.1) != (b0 >= 0.1))} of {len(s)}; most a square moved {np.nanmax(np.abs(b - b0)):.3f} m, fen {np.nanmax(np.abs(f - f0)):.3f}")
        if a != "never":
            print("   named and right:", apart(lambda v: v[1][v[0]].mean(), (b0 >= 0.1, real), (b >= 0.1, real), block))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {f.__name__: f for f in (free, floors, peat, finer)}[sys.argv[1]](*sys.argv[2:])
