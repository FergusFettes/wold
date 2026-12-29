"""Hill bogs at Svartberget's hillside drainage speed (6 m a day everywhere, no 200 m cliff), using the library's own `side_k` and `clogs` settings, crossed with `double_slope` and tight-ground floor (hill_drain.yaml).

uv run python experiments/hill_drain.py grow IN.npz STORE OUT.npz PROCESSES SEEDS ARM ... [squares=N]   SEEDS as 0,1,2; ARM is DOUBLE:SOIL:SIDE[:WARMEST], e.g. 1:shut:6.0:14.5 or 0:0.2:6.0:14.5
uv run python experiments/hill_drain.py score IN.npz STORE WAYS.npz COUNTRIES.geojson FREE.npz OUT.npz [REF0.npz REF12.npz]
uv run python experiments/hill_drain.py norway IN.npz OUT.npz PROCESSES SEEDS ARM ...                    grow the same rule on southern Norway's terrain and climate (no mire map read)
uv run python experiments/hill_drain.py norway_told IN.npz OUT.npz FORECAST.npz                         freeze Norway's forecast shares and rivals

Only the peat map's building part (`part == 1`) is read in `score`. `norway` reads no mire map."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import thin_floor
import tight_leak
from finer_peat import right
from peat_early import CLAYEY

from wold.engine import Places
from wold.engine.held import PERCH_DEPTH_M
from wold.history import climate, nation, peat
from wold.history.guard import before
from wold.sources.ground import ROCK_UNITS, SUPERFICIAL, flows

SLOPE_BINS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 90))


def _parse(arm: str):
    double, soil, side, *warm = arm.split(":")
    return double == "1", soil, float(side), float((warm or ["inf"])[0])


def one(args):
    path, s, way, tan, clayey, arm, seed = args
    double, soil, side_k, warmest = _parse(arm)
    with np.load(path) as z:
        p, at = nation.take(z, s)
    n = (len(s), 1)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.full(n, soil == "shut"))
    if soil != "shut":
        leak = peat.SHUT if soil == "shut35" else float(soil)
        p = replace(p, perch=np.full(n, PERCH_DEPTH_M), perch_leak=np.full(n, leak))
    bog, lost = peat.bogs(
        p,
        lambda age: {k: v[1:2] if k == "pet" else v for k, v in at(age).items()},
        1,
        seed=seed,
        washes=peat.WASHED,
        warmest=warmest,
        side_k=side_k,
        clogs=peat.CLOG_YR,
        clayey=clayey,
        double_slope=double,
        **nation.month(20),
    )
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def grow(path, store, out, processes, seeds, *arms):
    q, f = np.load(peat_sample.PICKED), tight_leak.ground(store)
    few = [int(a.split("=")[1]) for a in arms if a.startswith("squares=")]
    arms, seeds = [a for a in arms if "=" not in a], [int(v) for v in seeds.split(",")]
    r, c = q["at"].T
    s, (way, tan, _, there) = q["square"], f["parts"]
    clayey = np.isin(np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int), [SUPERFICIAL.index(k) for k in CLAYEY])
    some = np.zeros(len(s), bool)
    some[np.random.default_rng(1).permutation(len(s))[: (few or [None])[0]]] = True
    i, k = np.nonzero(there & some[:, None])
    bits = np.array_split(np.random.default_rng(0).permutation(len(i)), max(1, len(i) // 250))
    bog = np.full((len(seeds), len(arms), *way.shape), np.nan, "f4")
    with ProcessPoolExecutor(int(processes)) as pool:
        for a, seed in enumerate(seeds):
            t, jobs = time.time(), [(n, b) for n in range(len(arms)) for b in bits]
            for (n, b), got in zip(jobs, pool.map(one, [(path, s[i[b]], way[i[b], k[b]], tan[i[b], k[b]], clayey[i[b]], arms[n], seed) for n, b in jobs]), strict=True):
                bog[a, n][i[b], k[b]] = got
            np.savez_compressed(out, at=q["at"], arms=np.array(arms), seeds=np.array(seeds[: a + 1]), bog=bog[: a + 1])
            print(f"seed {seed}: {some.sum():,} squares, {len(i):,} fifths, {time.time() - t:.0f} s; % fifths >=0.1m / >=0.4m:", {v: [round(100 * float((bog[a, n][i, k] >= d).mean()), 1) for d in (peat.BOG_M, peat_deep.DEEP)] for n, v in enumerate(arms)}, flush=True)


def score(path, store, ways, countries, free, out, *refs):
    g, m, z = pit_layer.Ground(path, store, ways, countries), np.load(pan_nation.PEAT), np.load(out)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all() and (z["at"] == g.at).all()
    peaty, ok = (m["percent"][r, c] >= 50).astype(float), ~peat_deep.shut(g.at)
    eng, wales = (v & ok for v in peat_deep.england(g.at, countries))
    d = np.load(peat_deep.OUT)
    where = {tuple(v): n for n, v in enumerate(d["at"])}
    row = np.array([where.get(tuple(v), -1) for v in g.at])
    deep = np.where(eng, (row >= 0) & (d["share"][row, list(peat_deep.CUTS).index(peat_deep.DEEP)] >= 0.5), peaty).astype(float)
    everywhere = np.ones(len(r), bool)
    parts = {
        "all": (everywhere, peaty, peat.BOG_M),
        "Scotland": (g.regions["Scotland"], peaty, peat.BOG_M),
        "England and Wales, deep": (eng | wales, deep, peat_deep.DEEP),
        "England, deep": (eng, deep, peat_deep.DEEP),
        "Wales, deep": (wales, deep, peat_deep.DEEP),
    }
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(300)]
    with np.load(path) as v:
        cool = v["k_tas"][np.load(peat_sample.PICKED)["square"]].max(1) <= peat.BLANKET_WARMEST
    cold = {k: np.where(cool, v, v - 1e5) for k, v in (("wet", g.wet), ("drained", g.drained))}
    lead = lambda b, t, i, by: float(np.subtract(*right(b[i], t[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    with np.load(free) as y:
        bare = np.nan_to_num(y["bog"][1, -1])

    # Optional reference (PR 85 `0:0.2:0:14.5`, tight and pits) for paired deltas over the same 50 km block draws
    ref_bog = {}
    for rp in refs:
        rz = np.load(rp)
        rarms = rz["arms"].tolist()
        if "0:0.2:0:14.5" in rarms:
            rn = rarms.index("0:0.2:0:14.5")
            for ra, rseed in enumerate(rz["seeds"]):
                ref_bog[int(rseed)] = thin_floor.rules(g, None, np.nan_to_num(rz["bog"][ra, rn]) >= peat.BOG_M, bare >= peat.BOG_M)["tight and pits"]

    arms = z["arms"].tolist()
    deg = np.degrees(np.arctan(g.tan))
    for a, seed in enumerate(z["seeds"]):
        for n, arm in enumerate(arms):
            double, soil, side, *warm = arm.split(":")
            if soil in ("shut", "shut35"):
                continue
            shut_arm = ":".join([double, "shut", side, *warm])
            shut = z["bog"][a, arms.index(shut_arm)] if shut_arm in arms else None
            by = {cut: thin_floor.rules(g, *(None if v is None else np.nan_to_num(v) >= cut for v in (shut, z["bog"][a, n], bare))) for cut in (peat.BOG_M, peat_deep.DEEP)}
            if shut is not None:
                for cut in (peat.BOG_M, peat_deep.DEEP):
                    by[cut]["tight shut alone"] = (np.where(g.tight[1], np.nan_to_num(shut) >= cut, bare >= cut) * g.there).mean(1) * g.free
            for name in ("tight shut, pits", "tight shut alone", "tight and pits", "tight alone"):
                if name not in by[peat.BOG_M]:
                    continue
                text = []
                for k, (on, t, cut) in parts.items():
                    b, i = by[cut][name], np.flatnonzero(on)
                    s_line = f"{k} {b[i].sum():.0f} ({100 * b[i].mean():.1f}%) for {t[i].sum():.0f}, right {right(b[i], t[i], g.wet[i])[0]:.1f}, wet {lead(b, t, i, g.wet):+.1f} dr {lead(b, t, i, g.drained):+.1f} cwet {lead(b, t, i, cold['wet']):+.1f} cdr {lead(b, t, i, cold['drained']):+.1f}"
                    if k in ("all", "England and Wales, deep"):
                        two = np.array([(lead(b, t, j, g.wet), lead(b, t, j, g.drained), lead(b, t, j, cold["wet"]), lead(b, t, j, cold["drained"])) for w in draws for j in [w[on[w]]]])
                        s_line += " " + str(np.nanpercentile(two, [5, 95], axis=0).T.round(1).tolist())
                    text.append(s_line)
                if int(seed) in ref_bog:
                    b0, br = by[peat.BOG_M][name], ref_bog[int(seed)]
                    d_wet = [lead(b0, peaty, w, g.wet) - lead(br, peaty, w, g.wet) for w in draws]
                    d_cdr = [lead(b0, peaty, w, cold["drained"]) - lead(br, peaty, w, cold["drained"]) for w in draws]
                    text.append(f"vs PR85 wet {np.nanpercentile(d_wet, [5, 95]).round(1).tolist()} cdr {np.nanpercentile(d_cdr, [5, 95]).round(1).tolist()}")
                print(f"seed {seed}, {arm}, {name}: " + "; ".join(text), flush=True)
                if seed == z["seeds"][0] and name in ("tight shut, pits", "tight and pits"):
                    b = by[peat.BOG_M][name]
                    bins = []
                    for lo, hi in SLOPE_BINS:
                        ii = cool & (deg >= lo) & (deg < hi)
                        bins.append(f"{lo}-{hi}deg: {100 * b[ii].mean():.1f}% (map {100 * peaty[ii].mean():.1f}%)")
                    print("  cool slopes: " + ", ".join(bins), flush=True)


def _norway_one(args):
    path, s, fifth, arm, seed = args
    double, soil, side_k, warmest = _parse(arm)
    with np.load(path) as z:
        n, one = len(s), np.ones((len(s), 1))
        way = z["way"][s, fifth]
        tan = z["drain"][s, fifth] * way
        now = {"tas": z["tas"][s], "pr": z["pr"][s], "pet": z["sun"][s][None]}
        change = z["change"][..., s].astype(float)
    p = Places(
        [str(i) for i in range(n)],
        ["lower_slope"],
        one,
        one * peat.SOIL_M,
        one * 5.0,
        one * 0,
        np.full((n, 1), "sandy_loam"),
        bog=np.zeros(n, bool),
        to_channel=way,
        slope=tan[:, None],
        tight=np.full((n, 1), soil == "shut"),
    )
    if soil != "shut":
        leak = peat.SHUT if soil == "shut35" else float(soil)
        p = replace(p, perch=one * PERCH_DEPTH_M, perch_leak=one * leak)
    past = climate.Past.__new__(climate.Past)
    past.now, (past.warm, past.rain, past.pet) = now, change
    bog, lost = peat.bogs(
        p,
        past.at,
        1,
        seed=seed,
        washes=peat.WASHED,
        warmest=warmest,
        side_k=side_k,
        clogs=peat.CLOG_YR,
        clayey=np.zeros(n, bool),
        double_slope=double,
        **nation.month(20),
    )
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def norway(path, out, processes, seeds, *arms):
    with np.load(path) as z:
        there, seeds = np.isfinite(z["way"]) & np.isfinite(z["drain"]), [int(v) for v in seeds.split(",")]
    i, k = np.nonzero(there)
    bits = np.array_split(np.random.default_rng(0).permutation(len(i)), max(1, len(i) // 250))
    bog, t = np.full((len(seeds), len(arms), *there.shape), np.nan, "f4"), time.time()
    jobs = [(a, n, b) for a in range(len(seeds)) for n in range(len(arms)) for b in bits]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (a, n, b), got in zip(jobs, pool.map(_norway_one, [(path, i[b], k[b], arms[n], seeds[a]) for a, n, b in jobs]), strict=True):
            bog[a, n][i[b], k[b]] = got
    np.savez_compressed(out, arms=np.array(arms), seeds=np.array(seeds), bog=bog)
    print(f"Norway: {len(there):,} squares, {len(i):,} fifths, {time.time() - t:.0f} s; % fifths>=0.1m:", {v: [round(100 * float((bog[a, n][i, k] >= peat.BOG_M).mean()), 1) for a in range(len(seeds))] for n, v in enumerate(arms)}, flush=True)


def norway_told(path, out, to):
    """Build `tight shut, pits` and `tight and pits` forecast shares on Norway, matching norway_bogs.py's format."""
    from wold.grid import YEAR_DAYS

    z, g = np.load(path), np.load(out)
    spare = z["pr"].sum(1) - z["sun"].sum(1)
    own, below, down = (float(v[0]) for v in flows(np.array([ROCK_UNITS.index("gneiss_migmatite")]), np.array([0])))
    fall = z["slope"] / (2 * np.nanmean(z["way"], 1)[:, None])
    tight = 1000 * (own * fall + np.minimum(below * fall, down)) < spare[:, None] / YEAR_DAYS
    held = np.where((z["high"] >= peat_sample.HILL_M)[:, None], 1 / (1 + np.exp(-(pit_layer.HELD[0] + pit_layer.HELD[1] * z["slope"]))), 0.0)
    there = np.isfinite(z["way"]) & np.isfinite(z["drain"])
    arms = g["arms"].tolist()
    bogs_out, names_out = [], []
    for n, arm in enumerate(arms):
        double, soil, side, *warm = arm.split(":")
        if soil in ("shut", "shut35"):
            continue
        layer = (np.nan_to_num(g["bog"][:, n]) >= peat.BOG_M) * there
        shut_arm = ":".join([double, "shut", side, *warm])
        if shut_arm in arms:
            shut = (np.nan_to_num(g["bog"][:, arms.index(shut_arm)]) >= peat.BOG_M) * there
            lies = np.where(tight, shut, held * layer)
            bogs_out.append(lies.sum(-1) / there.sum(1) * z["free"])
            names_out.append(f"{arm} tight_shut_pits")
        lies = np.where(tight, layer, held * layer)
        bogs_out.append(lies.sum(-1) / there.sum(1) * z["free"])
        names_out.append(f"{arm} tight_and_pits")
    bog = np.stack(bogs_out, 1)  # (seeds, rules, squares)
    rain = z["pr"].sum(1)
    drained = spare - 365_250 * 2.1 * z["tan"] / (2 * 140)
    np.savez_compressed(to, x=z["x"].astype("i4"), y=z["y"].astype("i4"), rain=rain.astype("f4"), warmest=z["tas"].max(1).astype("f4"), wet=(rain - z["pet"].sum(1)).astype("f4"), drained=drained.astype("f4"), bog=bog.astype("f4"), arms=np.array(names_out))
    on = rain >= 1000
    for n, name in enumerate(names_out):
        print(f"{name}: all {(100 * bog[:, n].mean(1)).round(1).tolist()}, wet {(100 * bog[:, n, on].mean(1)).round(1).tolist()}")


if __name__ == "__main__":
    {"grow": grow, "score": score, "norway": norway, "norway_told": norway_told}[sys.argv[1]](*sys.argv[2:])
