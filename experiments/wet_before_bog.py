"""Days from April to September with water within 0.3 m on Arran's ground before it is bog, 11,000 years ago, without a wood and under pine (wood_drinks.yaml, "can pine stand there").

uv run python experiments/wet_before_bog.py IN.npz READY.npz BOGS.npz     as wood_drinks.py; BOGS: the parts grown on open ground, on READY's squares; seconds"""

import sys

import numpy as np
import peat_early
import wood_drinks

from wold.engine.params import CANOPY
from wold.history import nation, peat

AGE, DAYS, WET_M, YEARS = 11_000, 30.5, 0.3, 40
WOODS = {"no wood": (0, 0), "pine": (0.24, 0.18), "pine, less caught": (0.16, 0.18)}


def depths(p, climate, runs=1, every=100, years=20, seed=0, **engine):
    """In place of peat.bogs: the water under bare ground of AGE, m, (years x months, 1, places), its soil clogged as far as it is by then."""
    engine = {k: v for k, v in engine.items() if k not in ("washes", "by_plant", "drowned", "roots", "wastes", "given")}
    e = peat.Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    none = np.zeros((1, len(p.names)))
    for _ in range((peat.START - AGE) // every):
        e.reshape(bog=(none > 0)[..., None], **peat.ground(none, peat.SOIL_M, p.texture))
    rng, k = np.random.default_rng(seed), climate(AGE)
    for _ in range(10):
        e.year(peat.weather(k, 1, rng))
    d = np.stack([e.year(peat.weather(k, 1, rng))["water_depth"][0, :, 0] for _ in range(YEARS)])
    return np.moveaxis(d, 2, 1).reshape(-1, 1, len(p.names)), 0.0


def tell(name, d, tight, kinds=("tight", "free")):
    d = d.reshape(YEARS, 12, -1)[:, 3:9]
    days = (d <= WET_M).sum(1) * DAYS
    for kind, q in zip(kinds, (tight, ~tight), strict=True):
        if q.sum() < 20:
            continue
        m = days[:, q].mean(0)
        print(f"  {name:18s} {kind} {q.sum():4d}: days, middle {np.median(m):.0f}; share of ground at or under 7 days {np.mean(m <= 7):.2f}, 15 {np.mean(m <= 15):.2f}, 21 {np.mean(m <= 21):.2f}, wet all six months every year {np.mean(m > 182):.2f}; depth April to September {np.median(d[..., q].mean((0, 1))):.2f} m, in its driest month {np.median(d[..., q].mean(0).max(0)):.2f}")


def main(path, ready, bogs):
    z, r, b = np.load(path), np.load(ready), np.load(bogs)
    on = lambda at: np.flatnonzero((at[:, 1] >= 185) & (at[:, 1] < 207) & (1229 - at[:, 0] >= 619) & (1229 - at[:, 0] < 653))  # noqa: E731
    s, q = on(z["at"]), on(r["at"])
    tight = r["b_tight"][q].ravel()
    there = r["b_there"][q].ravel()
    if not np.array_equal(b["at"], r["at"]):
        raise ValueError("the bogs were grown on other squares")
    begun = (b["bog"][b["age"] >= AGE][:, q] >= peat.BOG_M).any(0).ravel()[there]
    peat.bogs = depths
    for name, more in WOODS.items():
        print(name)
        p, at = wood_drinks.TAKE(z, s)
        peat.Engine = wood_drinks.Engine
        d, _ = depths(p, lambda age: wood_drinks.dried({v: a[:1] if v == "pet" else a for v, a in at(age).items()}, more), **nation.month(20))
        tell("whole squares", d[:, 0], z["p_tight"][s, 0].astype(bool))

        def take(z, k):
            p, at = wood_drinks.TAKE(z, k)
            return p, lambda age: wood_drinks.dried(at(age), more)

        nation.take = take
        many = r["b_way"].shape[1]
        got = peat_early.one((ready, np.repeat(q, many)[there], None, wood_drinks.bog_set.SIDE, wood_drinks.bog_set.CLOGS, np.repeat(r["b_clayey"][q], many)[there], np.stack([r["b_way"][q].ravel(), r["b_tan"][q].ravel()], 1)[there], tight[there]))
        tell("in five parts", got[1], tight[there])
        tell("parts, tight", got[1][..., tight[there]], begun[tight[there]], ("bog by then", "no bog yet"))


if __name__ == "__main__":
    main(*sys.argv[1:])
