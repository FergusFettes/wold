"""How deep is an empty bog? The depth to water that history.peat gets when thin peat's store is dry, and caps on it. Synthetic; see empty_bog.yaml.

    uv run python experiments/groundwater/empty_bog.py [same|frozen|foretell|growth|half|history|hills]     all of them without a word

Peat is frozen at H. The engine keeps a bog's water over a floor at max(H, 0.3 m) down; when none is held it tells the depth of the table under the place.
"""

import sys
from dataclasses import replace

import numpy as np
from mound_length import strips
from mound_slope import DAYS, FIRST, LENGTHS, PET, RAINS, SLOPES, STEPS, TAS, YEARS, engine, given, make, rains, rules, side_by_side, sky, walk

from wold.engine import Engine
from wold.engine.params import CANOPY
from wold.history import peat

HILLS = ((800.0, 0.05, 100.0), (800.0, 0.2, 300.0), (1140.0, 0.2, 100.0))  # rain, slope, length: the three that lost their peat in mound_slope.yaml
THICK, TABLES, SEEDS = (0.1, 0.3, 0.6), (1.0, 5.0, 10.0), range(4)  # peat m; table under the ground m; histories
WARM = np.full(1, TAS.mean())
AIR = peat.OXIC * peat.warmth(TAS.mean())  # rot of peat in air, a year
SUMMER = slice(5, 8)


def ground(hill, thick, table):
    _, slope, length = hill
    p = given(make([length], [slope], max(thick, peat.LITTER_M)), "both")
    return replace(p, height=np.full((1, 1), table))


def water(hill, thick, table, seed, steps=STEPS, told=None):
    """`walk` over the scored years, (number, years, months)."""
    e = engine(ground(hill, thick, table), steps)
    out, _, lost = walk(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, rains(hill[0], seed).ravel(), PET, *sky(e), steps, thick if told is None else told)
    assert abs(lost) < 1e-7
    return out[:, 12 * FIRST :].reshape(len(out), -1, 12)


def cases():
    return [(h, t, s) for h in HILLS for t in THICK for s in SEEDS]


def same():
    print("walk against Engine.year: most apart in reported depth m and yearly outflow mm; numbers of water that change by a bit when the depth told is another: ")
    worst, moved = np.zeros(2), 0
    for h in HILLS:
        for t in THICK:
            for table in TABLES:
                e, pr = engine(ground(h, t, table)), rains(h[0], 0)
                out, _, _ = walk(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, pr.ravel(), PET, *sky(e), STEPS, t)
                other, _, _ = walk(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, pr.ravel(), PET, *sky(e), STEPS, 99.0)
                moved += int((out[4:9] != other[4:9]).sum())
                for y in range(YEARS):
                    was = e.books[0, 0, 3]
                    got = e.year({k: np.broadcast_to(v, (1, 1, 12)) for k, v in (("tas", TAS), ("pr", pr[y]), ("pet", PET))})
                    at = slice(12 * y, 12 * y + 12)
                    worst = np.maximum(worst, [np.abs(got["water_depth"][0, 0, 0] - out[1, at]).max(), abs(e.books[0, 0, 3] - was - out[4, at].sum())])
                assert np.abs(e.residual()).max() < 1e-7
    print(f"  {worst[0]:.0e} {worst[1]:.0e}; {moved}")


def frozen():
    print("mean of 4 histories: hill, peat m; for the table at 1, 5 and 10 m: year's depth as told, no deeper than the store, no deeper than the peat; share of summer and of the year with the store empty; evaporation and outflow mm a year")
    for h in HILLS:
        for t in THICK:
            row = []
            for table in TABLES:
                v = np.mean(side_by_side(lambda s, h=h, t=t, table=table: water(h, t, table, s), SEEDS), 0)
                row.append(f"{v[1].mean():.3f} {v[0].mean():.3f} {v[9].mean():.4f}  {v[8][:, SUMMER].mean():.3f} {v[8].mean():.3f}  {v[7].sum(1).mean():.1f} {v[4].sum(1).mean():.1f}")
            print(f"  {h[0]:5.0f} {h[1]:4} {h[2]:4.0f} {t:4}  ", " | ".join(row))
    print("  by month, 0.3 m, table at 5 m: share of time empty")
    for h in HILLS:
        print("   ", *h, " ".join(f"{x:.3f}" for x in np.mean([water(h, 0.3, 5.0, s)[8].mean(0) for s in SEEDS], 0)))


def foretell():
    """Loss by hand, a year: rot in air x integral of min(d, H) dt. The rate cancels in a relative error."""
    got = {(h, t, s, g): v for g in TABLES for (h, t, s), v in zip(cases(), side_by_side(lambda c, g=g: water(*c[:2], g, c[2]), cases()), strict=True)}
    mean = {k: (v[9].mean(), v[8][:, SUMMER].mean(), v[8].mean(), v[1].mean()) for k, v in got.items()}
    print(f"loss by hand is {1000 * AIR:.2f} mm a year for each m of peat in air. Most it changes with the table: " + ", ".join(f"{a:.0f} to {b:.0f} m {100 * max(abs(mean[(h, t, s, b)][0] / mean[(h, t, s, a)][0] - 1) for h, t, s in cases()):.2f} %" for a, b in ((1.0, 5.0), (5.0, 10.0))))
    ways = {"empty summers alone, H f / 4": lambda t, f, c: t * f / 4, "and the rest at c H": lambda t, f, c: t * (f / 4 + c * (1 - f / 4)), "and the rest at min(c, H)": lambda t, f, c: t * f / 4 + min(c, t) * (1 - f / 4)}
    miss = lambda how, c, keys: np.array([how(k[1], mean[k][1], c) / mean[k][0] - 1 for k in keys])  # noqa: E731
    for tables in (TABLES, TABLES[1:]):
        learn, test = ([k for k in mean if (k[2] < 2) == first and k[3] in tables] for first in (True, False))
        print("  c chosen on histories 0 and 1, tried on 2 and 3, tables at", *tables)
        for name, how in ways.items():
            c = min(np.linspace(0.01, 1, 991), key=lambda c, how=how, learn=learn: np.abs(miss(how, c, learn)).max())
            e = miss(how, c, test)
            yearly = np.concatenate([[how(k[1], y[8][SUMMER].mean(), c) / y[9].mean() - 1 for y in np.moveaxis(got[k], 1, 0)] for k in test])
            print(f"    {name:28} c {c:.3f}: worst {100 * np.abs(e).max():.1f} %, within 10 % {np.sum(np.abs(e) <= 0.1)} of {len(e)}; single years within 10 % {100 * np.mean(np.abs(yearly) <= 0.1):.0f} %, worst {100 * np.abs(yearly).max():.0f} %")
    print("  the peat run's own loss from old peat, share a year, all seeds and hills: by peat, table 1, 5 and 10 m; least and most")
    for t in THICK:
        rot = [np.array([-np.log1p(change(got[(h, t, s, g)], t, "reported")[1] / t) for h in HILLS for s in SEEDS]) for g in TABLES]
        print(f"    {t}: " + " | ".join(f"{r.min():.5f} {r.max():.5f}" for r in rot))


def change(v, thick, way):
    """What a year brings and takes, m, from `walk`'s numbers through history.peat.thicken, each year's depth given apart as peat.bogs does."""
    told, store, peat_deep, dry = v[1].mean(-1), v[0].mean(-1), v[9].mean(-1), v[8].mean(-1)
    depth, rot = {
        "reported": (told, peat.ROT),
        "year at peat": (np.minimum(told, thick), peat.ROT),
        "step at peat": (peat_deep, peat.ROT),
        "step at store": (store, peat.ROT),
        "store, dry rots": (store, (dry * peat.OXIC + (1 - dry) * peat.ROT)[:, None]),
    }[way]
    depth = depth[:, None]
    after = peat.thicken(np.full(1, thick), depth, WARM, 1, rot=rot)[0]
    rots = (np.where(depth > max(thick, peat.LITTER_M), peat.OXIC, rot).mean(0) * peat.warmth(WARM))[0]
    lost = thick * np.expm1(-rots)
    return after - thick - lost, lost, after - thick


CAPS = ("reported", "year at peat", "step at peat", "step at store", "store, dry rots")


def growth():
    print("a year's change of peat, mm, mean of 4 histories: hill, peat m, table m; for each way of telling the depth: litter in, old peat out, both:", "; ".join(CAPS))
    count = {c: 0 for c in CAPS}
    for h in HILLS:
        for t in THICK:
            for g in TABLES:
                vs = side_by_side(lambda s, h=h, t=t, g=g: water(h, t, g, s), SEEDS)
                row = {c: 1000 * np.mean([change(v, t, c) for v in vs], 0) for c in CAPS}
                for c in CAPS:
                    count[c] += row["reported"][2] < 0 < row[c][2]
                print(f"  {h[0]:5.0f} {h[1]:4} {h[2]:4.0f} {t:4} {g:.0f}  ", " | ".join(" ".join(f"{x:+7.3f}" for x in row[c]) for c in CAPS))
    print("  shrinking as reported and growing with the cap, of", len(HILLS) * len(THICK) * len(TABLES), count)
    print("  a store that is empty all year, 0.3 m of peat, table at 5 m, by each way:", end=" ")
    v = np.zeros((10, 20, 12))
    v[0], v[1], v[8], v[9] = 0.3, 5.0, 1.0, 0.3
    print("; ".join(f"{c} {1000 * change(v, 0.3, c)[2]:+.3f}" for c in CAPS))


def half():
    print("steps halved, 20 to 40 a month: most apart over hills, peat, tables, history 0: depth told, to the store, to the peat m; share of the year empty; outflow mm a year; growth mm a year as reported, at the store, dry rots")
    keys = [(h, t, g) for h in HILLS for t in THICK for g in TABLES]
    a, b = (side_by_side(lambda c, n=n: water(*c, 0, n), keys) for n in (STEPS, 2 * STEPS))
    apart = lambda i: max(abs(x[i].mean() - y[i].mean()) for x, y in zip(a, b, strict=True))  # noqa: E731
    grew = [max(1000 * abs(change(x, k[1], c)[2] - change(y, k[1], c)[2]) for x, y, k in zip(a, b, keys, strict=True)) for c in ("reported", "step at store", "store, dry rots")]
    print("  ", " ".join(f"{apart(i):.5f}" for i in (1, 0, 9, 8)), f"{12 * apart(4):.3f}  ", " ".join(f"{x:.4f}" for x in grew))
    worst = 0.0
    for v, (_, t, _) in zip(a, keys, strict=True):
        told = v[1].mean(-1)[:, None]
        rots = (np.where(told > max(t, peat.LITTER_M), peat.OXIC, peat.ROT).mean(0) * peat.warmth(WARM))[0]
        once = peat.thicken(np.full(1, t), told, WARM, 1)[0]
        twice = peat.thicken(peat.thicken(np.full(1, t), told, WARM, 0.5), told, WARM, 0.5)[0]
        comes = rots * peat.thicken(np.zeros(1), told, WARM, 1e6)[0] if t > peat.LITTER_M else np.nan  # litter in, from the depth at which in and out are even
        middle = (t - comes / rots) * -np.expm1(-rots) / rots + comes / rots  # peat's mean over the year
        worst = np.nanmax([worst, abs(twice - once), abs(once - t - comes + rots * middle)])
    print(f"  peat: two half years against one, and in less out against the change, most apart {worst:.0e} m")


def grown(hills, table, way, seed, drains="both", every=100, years=10):
    """history.peat.bogs with the depth told as is, `cap`: each month's mean no deeper than the store; `dry`: that, and old peat rots by the share of time the store is empty, read off the month's depth."""
    rain, slope, length = (np.array(v) for v in zip(*hills, strict=True))
    n = len(hills)
    p = strips(length, "loam", 0.0, peat.SOIL_M, tight=np.ones((n, 1), bool), bog=np.zeros(n, bool))
    p = given(replace(p, slope=slope[:, None], height=np.full((n, 1), table)), drains)
    k = {"tas": np.broadcast_to(TAS, (n, 12)), "pet": np.broadcast_to(PET, (n, 12)), "pr": rain[:, None] / 12 * np.ones(12)}
    if way == "library":
        return peat.bogs(p, lambda age: k, every=every, years=years, seed=seed)[0][-1, 0]
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    deep, rng, warm = np.zeros((1, n)), np.random.default_rng(seed), k["tas"].mean(-1)
    for _ in range(peat.START, 0, -every):
        floor = e._base[None, :, 0, None]
        told = np.stack([e.year(peat.weather(k, 1, rng))["water_depth"][:, :, 0] for _ in range(years)])
        depth, rot = told, peat.ROT
        if way != "told":
            depth = np.minimum(told, floor)
        if way == "dry":
            rot = np.where(table > floor + 0.1, np.clip((told - floor) / np.maximum(table - floor, 0.1), 0, 1), 0.0).mean(-1)  # peat as deep as the table is never found empty here
            rot = rot * peat.OXIC + (1 - rot) * peat.ROT
        deep = np.maximum(peat.thicken(deep, depth.mean(-1), warm, every, rot=rot), 0)
        e.reshape(bog=(deep >= peat.BOG_M)[..., None], **peat.ground(deep, peat.SOIL_M, p.texture))
    assert np.abs(e.residual()).max() < 1e-6
    return deep[0]


def history():
    print("peat after 11,700 years on the three hills, m, seeds 0 to 3: both drains mended; table m; told as it is, each month capped at the store, capped and dry time rots")
    print("  this loop against peat.bogs:", np.abs(grown(HILLS, 5.0, "told", 0) - grown(HILLS, 5.0, "library", 0)).max())
    jobs = [(g, w, s) for g in TABLES for w in ("told", "cap", "dry") for s in SEEDS]
    got = dict(zip(jobs, side_by_side(lambda j: grown(HILLS, *j), jobs), strict=True))
    for i, h in enumerate(HILLS):
        print(f"  {h[0]:5.0f} {h[1]:4} {h[2]:4.0f}  ", " | ".join(f"{g:.0f} m " + "; ".join(" ".join(f"{got[(g, w, s)][i]:.3f}" for s in SEEDS) for w in ("told", "cap", "dry")) for g in TABLES))
    print("  read off the month: share of the year empty and depth capped, most off what every step gives, frozen peat, table 5 m")
    off = np.zeros(2)
    for h, t, s in cases():
        v, floor = water(h, t, 5.0, s), max(t, peat.LITTER_M)
        off = np.maximum(off, [abs(np.clip((v[1] - floor) / (5.0 - floor), 0, 1).mean() - v[8].mean()), abs(np.minimum(v[1], floor).mean() - v[0].mean())])
    print(f"    {off[0]:.4f} {off[1]:.4f} m")


def hills():
    every = [(r, s, x) for r in RAINS for s in SLOPES for x in LENGTHS]
    slope = np.array([s for _, s, _ in every])
    print("36 hills, seed 0: drains, table m; way of telling; mean peat m at slopes", *SLOPES, "; hills under 0.25 m; most a hill moves from its told depth")
    jobs = [(d, g, w) for d in ("now", "mound", "both") for g in TABLES for w in ("told", "cap", "dry")]
    got = dict(zip(jobs, side_by_side(lambda j: grown(every, j[1], j[2], 0, j[0]), jobs), strict=True))
    for d, g, w in jobs:
        v = got[(d, g, w)]
        print(f"  {d:6} {g:.0f} {w:5}", " ".join(f"{v[slope == s].mean():.3f}" for s in SLOPES), f"  {np.sum(v < 0.25):2}   {np.abs(v - got[(d, g, 'told')]).max():.3f}")
    for a, b in ((1.0, 5.0), (5.0, 10.0)):
        for w in ("told", "cap", "dry"):
            print(f"  table {b:.0f} m for {a:.0f}, {w}, both: most a hill moves {np.abs(got[('both', b, w)] - got[('both', a, w)]).max():.3f} m")


if __name__ == "__main__":
    assert DAYS > 30
    ways = {"same": same, "frozen": frozen, "foretell": foretell, "growth": growth, "half": half, "history": history, "hills": hills}
    for word in sys.argv[1:] or ways:
        ways[word]()
