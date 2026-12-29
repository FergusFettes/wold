"""Hill bogs again with the mound's length mended, water that leaves a slope twice as fast, and a layer that shuts as peat thickens over it (thin_floor.yaml).

uv run python experiments/thin_floor.py grow IN.npz STORE OUT.npz PROCESSES SEEDS ARM ... [squares=N]     SEEDS as 0,1,2; ARM is DOUBLE:SOIL:CLOSES[:WARMEST], 0 or 1; `shut` or mm a day; m of peat; degC. 1:0.2:0.05:14.5
uv run python experiments/thin_floor.py named IN.npz OUT.npz PROCESSES SEEDS RULES ... [squares=N]        sets of peat.RULES just as `wold peat run` grows them: one part a square, no added layer, no washing, by either evaporation
uv run python experiments/thin_floor.py score IN.npz STORE WAYS.npz COUNTRIES.geojson FREE.npz OUT.npz     FREE of pan_nation.py `grow`, for ground with nothing under it, where next to no bog grows
uv run python experiments/thin_floor.py gain IN.npz STORE WAYS.npz COUNTRIES.geojson FREE.npz OUT.npz ...
uv run python experiments/thin_floor.py warm IN.npz COUNTRIES.geojson NAMED.npz                           squares mapped as peat, and grown as bog by `named`, on either side of the limit

`score` tells the lead over the wettest ground (and over rain less evaporation and what slope drains), then over both kept to ground no warmer than the limit.
What lies under each fifth is laid on afterwards by the rules of pit_layer.py. The peat map's building part alone is read."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import tight_leak
from bog_set import CLOGS, SIDE
from finer_peat import right
from peat_early import CLAYEY, Sloping

from wold.engine.core import _look
from wold.engine.held import PERCH_DEPTH_M
from wold.history import nation, peat
from wold.history.guard import before
from wold.sources.ground import SUPERFICIAL

WET_MM = 600  # rain less evaporation in a year, for a look at squares that are wet alike
HILL_SIDE = 0.81  # m a day sideways over 200 m today, Maesnant (hill_side.yaml); SIDE under it


def one(args):
    path, s, way, tan, clayey, high, arm, seed = args
    double, soil, closes, *warm = arm.split(":")
    with np.load(path) as z:
        p, at = nation.take(z, s)
    n = (len(s), 1)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.full(n, soil == "shut"))
    if soil != "shut":
        p = replace(p, perch=np.full(n, PERCH_DEPTH_M), perch_leak=np.full(n, float(soil)))
    side = np.where(high, HILL_SIDE, float(SIDE))[:, None] * 1000 / _look(p.texture, (2,))[..., 0]
    Working = type("Working", (Sloping,), {"clayey": clayey[:, None], "clogs": CLOGS, "side": side})
    with patch.object(peat, "Engine", Working):
        bog, lost = peat.bogs(p, lambda age: {k: v[1:2] if k == "pet" else v for k, v in at(age).items()}, 1, seed=seed, washes=peat.WASHED, closes=float(closes), warmest=float((warm or ["inf"])[0]), double_slope=double == "1", **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def grow(path, store, out, processes, seeds, *arms):
    q, f = np.load(peat_sample.PICKED), tight_leak.ground(store)
    few = [int(a.split("=")[1]) for a in arms if a.startswith("squares=")]
    arms, seeds = [a for a in arms if "=" not in a], [int(v) for v in seeds.split(",")]
    r, c = q["at"].T
    s, (way, tan, _, there), high = q["square"], f["parts"], f["elevation"][r, c] >= peat_sample.HILL_M
    clayey = np.isin(np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int), [SUPERFICIAL.index(k) for k in CLAYEY])
    some = np.zeros(len(s), bool)
    some[np.random.default_rng(1).permutation(len(s))[: (few or [None])[0]]] = True
    i, k = np.nonzero(there & some[:, None])
    bits = np.array_split(np.random.default_rng(0).permutation(len(i)), max(1, len(i) // 250))
    bog = np.full((len(seeds), len(arms), *way.shape), np.nan, "f4")
    with ProcessPoolExecutor(int(processes)) as pool:
        for a, seed in enumerate(seeds):
            t, jobs = time.time(), [(n, b) for n in range(len(arms)) for b in bits]
            for (n, b), got in zip(jobs, pool.map(one, [(path, s[i[b]], way[i[b], k[b]], tan[i[b], k[b]], clayey[i[b]], high[i[b]], arms[n], seed) for n, b in jobs]), strict=True):
                bog[a, n][i[b], k[b]] = got
            np.savez_compressed(out, at=q["at"], arms=np.array(arms), seeds=np.array(seeds[: a + 1]), bog=bog[: a + 1])
            print(f"seed {seed}: {some.sum():,} squares, {len(i):,} fifths, {time.time() - t:.0f} s; % of fifths with bog, and with {peat_deep.DEEP} m:", {v: [round(100 * float((bog[a, n][i, k] >= d).mean()), 1) for d in (peat.BOG_M, peat_deep.DEEP)] for n, v in enumerate(arms)}, flush=True)


def whole(args):
    path, s, name, seed = args
    use = dict(peat.RULES[name])
    del use["sea"]  # of the fens alone, as in nation.whole
    with np.load(path) as z:
        p, at = nation.take(z, s)
    bog, lost = peat.bogs(p, at, len(nation.ARMS), seed=seed, **nation.month(20), **use)
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1]


def named(path, out, processes, seeds, *names):
    q = np.load(peat_sample.PICKED)
    few = [int(a.split("=")[1]) for a in names if a.startswith("squares=")]
    names, seeds, s = [a for a in names if "=" not in a], [int(v) for v in seeds.split(",")], q["square"]
    order = np.random.default_rng(1).permutation(len(s))[: (few or [None])[0]]
    bits = np.array_split(order, max(1, len(order) // 250))
    bog = np.full((len(seeds), len(names) * len(nation.ARMS), len(s), 1), np.nan, "f4")
    t, jobs = time.time(), [(a, n, b) for a in range(len(seeds)) for n in range(len(names)) for b in bits]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (a, n, b), got in zip(jobs, pool.map(whole, [(path, s[b], names[n], seeds[a]) for a, n, b in jobs]), strict=True):
            for e in range(len(nation.ARMS)):
                bog[a, n * len(nation.ARMS) + e, b, 0] = got[e]
    arms = [f"{n} by {e}" for n in names for e in nation.ARMS]
    np.savez_compressed(out, at=q["at"], arms=np.array(arms), seeds=np.array(seeds), bog=bog)
    print(f"{len(order):,} squares, {time.time() - t:.0f} s; % of squares with bog:", {v: [round(100 * float((bog[a, n, order] >= peat.BOG_M).mean()), 1) for a in range(len(seeds))] for n, v in enumerate(arms)})


def rules(g, shut, layer, free):
    """Share of each square that is bog, by what is held to lie under its fifths. `layer`: grown over the leaking layer."""
    tight, high = g.tight[1], g.high
    pits = np.where(high, g.held * layer + (1 - g.held) * free, free)
    out = {"tight and pits": np.where(tight, layer, pits), "tight alone": np.where(tight, layer, free), "all ground": layer}
    if shut is not None:
        out["tight shut, pits"] = np.where(tight, shut, pits)
    return {k: (v * g.there).mean(1) * g.free for k, v in out.items()}


def score(path, store, ways, countries, free, out):
    g, m, z = pit_layer.Ground(path, store, ways, countries), np.load(pan_nation.PEAT), np.load(out)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all() and (z["at"] == g.at).all()
    peaty, high, ok = (m["percent"][r, c] >= 50).astype(float), g.high[:, 0], ~peat_deep.shut(g.at)
    eng, wales = (v & ok for v in peat_deep.england(g.at, countries))
    d = np.load(peat_deep.OUT)
    where = {tuple(v): n for n, v in enumerate(d["at"])}
    row = np.array([where.get(tuple(v), -1) for v in g.at])
    deep = np.where(eng, (row >= 0) & (d["share"][row, list(peat_deep.CUTS).index(peat_deep.DEEP)] >= 0.5), peaty).astype(float)
    everywhere = np.ones(len(r), bool)
    parts = {"all": (everywhere, peaty, peat.BOG_M), "Scotland": (g.regions["Scotland"], peaty, peat.BOG_M), "its hills": (g.regions["Scotland"] & high, peaty, peat.BOG_M),
             "England and Wales, deep": (eng | wales, deep, peat_deep.DEEP), "England, deep": (eng, deep, peat_deep.DEEP), "its hills, deep": (eng & high, deep, peat_deep.DEEP), "Wales, deep": (wales, deep, peat_deep.DEEP)}
    print("squares, mapped:", {k: (int(on.sum()), int(t[on].sum())) for k, (on, t, _) in parts.items()})
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    with np.load(path) as v:
        cool = v["k_tas"][np.load(peat_sample.PICKED)["square"]].max(1) <= peat.BLANKET_WARMEST
    cold = {k: np.where(cool, v, v - 1e5) for k, v in (("wet", g.wet), ("drained", g.drained))}  # the same rivals, with warm ground put last
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(300)]
    lead = lambda b, t, i, by: float(np.subtract(*right(b[i], t[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    with np.load(free) as y:
        bare = np.nan_to_num(y["bog"][1, -1])
    arms = z["arms"].tolist()
    for a, seed in enumerate(z["seeds"]):
        for n, arm in enumerate(arms):
            double, soil, _, *warm = arm.split(":") if ":" in arm else (None,) * 3
            if soil == "shut":
                continue
            at = ":".join([double, "shut", "0", *warm]) if double else None
            shut = z["bog"][a, arms.index(at)] if at in arms else None
            by = {d: {"as it stands": (z["bog"][a, n, :, 0] >= d) * g.free} if soil is None else rules(g, *(None if v is None else np.nan_to_num(v) >= d for v in (shut, z["bog"][a, n], bare))) for d in (peat.BOG_M, peat_deep.DEEP)}
            for name in by[peat.BOG_M]:
                text = []
                for k, (on, t, cut) in parts.items():
                    b, i = by[cut][name], np.flatnonzero(on)
                    text.append(f"{k} {b[i].sum():.0f} for {t[i].sum():.0f}, right {right(b[i], t[i], g.wet[i])[0]:.0f}, lead {lead(b, t, i, g.wet):+.1f} ({lead(b, t, i, g.drained):+.1f}); on cool ground {lead(b, t, i, cold['wet']):+.1f} ({lead(b, t, i, cold['drained']):+.1f})")
                    if k in ("all", "England and Wales, deep"):
                        two = np.array([(lead(b, t, j, g.wet), lead(b, t, j, g.drained), lead(b, t, j, cold["wet"]), lead(b, t, j, cold["drained"])) for w in draws for j in [w[on[w]]]])
                        text[-1] += " " + str(np.nanpercentile(two, [5, 95], axis=0).T.round(1).tolist())
                print(f"seed {seed}, {arm}, {name}: " + "; ".join(text), flush=True)


def gain(path, store, ways, countries, free, *files):
    """What the limit does to the lead over the wettest ground, on the same blocks and seeds, by 'tight and pits'."""
    g, m = pit_layer.Ground(path, store, ways, countries), np.load(pan_nation.PEAT)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all()
    peaty = (m["percent"][r, c] >= 50).astype(float)
    with np.load(free) as y:
        bare = np.nan_to_num(y["bog"][1, -1]) >= peat.BOG_M
    ground = lambda arm, v: rules(g, None, v >= peat.BOG_M, bare)["tight and pits"] if ":" in arm else (v[:, 0] >= peat.BOG_M) * g.free  # noqa: E731
    limited = lambda arm: f"{arm}:{peat.BLANKET_WARMEST}" if ":" in arm else arm.replace("standard", "cool")  # noqa: E731
    grown = {(int(seed), arm): ground(arm, np.nan_to_num(z["bog"][a, n])) for z in map(np.load, files) for a, seed in enumerate(z["seeds"]) for n, arm in enumerate(z["arms"].tolist())}
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(tight_leak.DRAWS)]
    lead = lambda b, i, by: float(np.subtract(*right(b[i], peaty[i], by[i])[:2]))  # noqa: E731
    for (seed, arm), b in sorted(grown.items()):
        if limited(arm) != arm and (seed, limited(arm)) in grown:
            cool, every = grown[seed, limited(arm)], np.arange(len(r))
            two = [lead(cool, d, g.wet) - lead(b, d, g.wet) for d in draws]
            print(f"seed {seed}, {arm}: bog {100 * b.mean():.1f} to {100 * cool.mean():.1f} % of ground, {100 * peaty.mean():.1f} mapped; lead {lead(b, every, g.wet):+.1f} to {lead(cool, every, g.wet):+.1f}, more by {np.percentile(two, [5, 95]).round(1).tolist()}")


def warm(path, countries, grown):
    q, m, z = np.load(peat_sample.PICKED), np.load(pan_nation.PEAT), np.load(grown)
    (r, c), s = q["at"].T, q["square"]
    assert (m["part"][r, c] == 1).all() and (z["at"] == q["at"]).all()
    with np.load(path) as v:
        hot, wet = v["k_tas"][s].max(1) > peat.BLANKET_WARMEST, (v["k_pr"][s] - v["k_pet"][s]).sum(1) >= WET_MM
    peaty, bog = m["percent"][r, c] >= 50, z["bog"][0, z["arms"].tolist().index("standard by warmth"), :, 0] >= peat.BOG_M
    eng, wales = peat_deep.england(q["at"], countries)
    for name, on in {"Britain": eng | ~eng, "England": eng, "Wales": wales, "Scotland": ~eng & ~wales}.items():
        for of, i in (("all", on), (f"with {WET_MM} mm or more to spare", on & wet)):
            print(f"{name}, {of}: " + "; ".join(f"{k} {(i & j).sum():,} squares, {(peaty & i & j).sum():,} mapped as peat or {100 * peaty[i & j].mean():.1f} %, bog grown on {100 * bog[i & j].mean():.0f} %" for k, j in (("cool", ~hot), ("warm", hot))) + f"; {100 * (peaty & i & hot).sum() / (peaty & i).sum():.0f} % of the peat is on warm ground")


if __name__ == "__main__":
    {"grow": grow, "named": named, "score": score, "gain": gain, "warm": warm}[sys.argv[1]](*sys.argv[2:])
