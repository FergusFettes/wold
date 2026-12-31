"""Tight ground lets down what its own rock and drift can carry away, in place of nothing (tight_leak.yaml).

uv run python experiments/tight_leak.py check IN.npz STORE WAYS.npz COUNTRIES.geojson                              what that leak is, with no bog grown and no peat map read
uv run python experiments/tight_leak.py grow IN.npz STORE WAYS.npz OUT.npz PROCESSES SPEED SEED ARM ... [squares=N]     ARM is DEPTH:LEAK[:LEVEL], m and mm a day; LEAK own, shut or a number; LEVEL of the flows, low, middle or high
uv run python experiments/tight_leak.py score IN.npz STORE WAYS.npz COUNTRIES.geojson NAME=PAN.npz,TIGHT.npz ...    PAN of pan_nation.py `grow`, TIGHT of `grow` here, the same speed and seed

`peat_ground.tight` calls ground tight where drift and rock carry less down the slope than the spare rain, and the engine then drops what they do carry. Here that is the leak:
the same sum, from the same measured flows, with nothing new to choose."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pan_nation
import peat_sample
from bog_set import CLOGS, SIDE
from finer_peat import right
from peat_early import CLAYEY, Sloping

from wold.engine.core import _look
from wold.engine.held import perch_shares
from wold.history import nation, peat
from wold.history.guard import LAID, before
from wold.sources.ground import DRIFT_UNITS, SUPERFICIAL, flows, part_till
from wold.store import fetch

ROAD, SHUT, DRAWS = "undug", 1e-12, 1000  # SHUT: virtually nothing sinks, but the soil keeps the layer's depth (tight_floor.py)


def carried(path, f, ways, road=ROAD, level="middle"):
    """What drift and rock carry down the slope of each fifth of the sampled squares, and the year's spare rain by the sun, both mm a day; `peat_ground.tight`'s two sides."""
    q, w = np.load(peat_sample.PICKED), np.load(ways)
    at, s = q["at"], q["square"]
    r, c = at.T
    assert (w["at"] == at).all()
    rock, drift = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit"))
    drift = np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)
    own, below, down = (v[:, None] for v in flows(rock, drift, level))
    with np.load(path) as z:
        spare = (z["k_pr"][s] - z["k_sun"][s]).sum(1)[:, None] / 365.25
    _, _, slope, there = f["parts"]
    fall = slope / (2 * w[road][:, None])
    return 1000 * (own * fall + np.minimum(below * fall, down)), spare, there


def ground(store, *, till="stored"):
    f = dict(fetch(pan_nation.BRITAIN, "open", store).fields)
    if till != "stored":
        # Undo either split before replaying an archived store.
        key = {"first": "texture_first", "coarsest": "texture_coarsest"}[till]
        drift = f["drift_unit"]
        raw = np.where(drift == DRIFT_UNITS.index("clayey_till"), DRIFT_UNITS.index("till"), drift)
        f["drift_unit"] = part_till(raw, f[key])
    q = np.load(peat_sample.PICKED)
    return f | {"parts": pan_nation.parts(store, q["at"])}


def check(path, store, ways, countries):
    f, at = ground(store), np.load(peat_sample.PICKED)["at"]
    r, c = at.T
    scots, high = pan_nation.scotland(countries, at), f["elevation"][r, c] >= peat_sample.HILL_M
    regions = {"all": scots | ~scots, "Scotland": scots, "England and Wales, 200 m and over": ~scots & high, "England and Wales, under": ~scots & ~high}
    for level in ("low", "middle", "high"):
        got, spare, there = carried(path, f, ways, level=level)
        on = there & (got < spare)
        for name, here in regions.items():
            k = on & here[:, None]
            print(f"{level}, {name}: tight {100 * k.sum() / there[here].sum():.0f} % of fifths; leak, mm a day, tenth to nine tenths", np.percentile(got[k], [10, 25, 50, 75, 90]).round(3).tolist(),
                  f"; as a part of the spare rain {np.median((got / spare)[k]):.2f}; under 0.2 mm {100 * (got[k] < 0.2).mean():.0f} %")


def one(args):
    path, s, way, tan, clayey, depth, leak, speed, seed = args
    with np.load(path) as z:
        p, at = nation.take(z, s)
    n = (len(s), 1)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.zeros(n, bool), perch=np.full(n, depth), perch_leak=leak[:, None])
    Working = type("Working", (Sloping,), {"clayey": clayey[:, None], "clogs": CLOGS, "side": float(SIDE) * 1000 / _look(p.texture, (2,))[..., 0]})
    with patch.object(peat, "Engine", Working if speed == "working" else peat.Engine):
        bog, lost = peat.bogs(p, lambda age: {k: v[1:2] if k == "pet" else v for k, v in at(age).items()}, 1, seed=seed, washes=peat.WASHED, **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def grow(path, store, ways, out, processes, speed, seed, *arms):
    t, q, f = time.time(), np.load(peat_sample.PICKED), ground(store)
    few = [int(a.split("=")[1]) for a in arms if a.startswith("squares=")]
    arms, s, at = [a for a in arms if "=" not in a], q["square"], q["at"]
    way, tan, _, there = f["parts"]
    some = np.zeros(len(s), bool)
    some[np.random.default_rng(1).permutation(len(s))[: (few or [None])[0]]] = True
    clayey = np.isin(np.nan_to_num(before(store)["superficial_class"][at[:, 0], at[:, 1]]).astype(int), [SUPERFICIAL.index(k) for k in CLAYEY])
    bog, jobs = np.full((len(arms), *way.shape), np.nan, "f4"), []
    for i, arm in enumerate(arms):
        depth, leak, *level = arm.split(":")
        got, spare, _ = carried(path, f, ways, level=(level or ["middle"])[0])
        r, k = np.nonzero(there & (got < spare) & some[:, None])
        lets = np.maximum(got[r, k], SHUT) if leak == "own" else np.full(len(r), SHUT if leak == "shut" else float(leak))
        jobs += [(i, r[b], k[b], float(depth), lets[b]) for b in np.array_split(np.random.default_rng(0).permutation(len(r)), max(1, len(r) // 250))]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (i, r, k, *_), got in zip(jobs, pool.map(one, [(path, s[r], way[r, k], tan[r, k], clayey[r], depth, lets, speed, int(seed)) for i, r, k, depth, lets in jobs]), strict=True):
            bog[i][r, k] = got
    np.savez_compressed(out, at=at, arms=np.array(arms), bog=bog)
    print(f"{speed}, seed {seed}: {some.sum():,} squares, {time.time() - t:.0f} s; bog today, % of the tight fifths:", {a: round(100 * float((v[np.isfinite(v)] >= peat.BOG_M).mean()), 1) for a, v in zip(arms, bog, strict=True)}, flush=True)


def score(path, store, ways, countries, *pairs):
    q, f, m = np.load(peat_sample.PICKED), ground(store), np.load(pan_nation.PEAT)
    at, s = q["at"], q["square"]
    r, c = at.T
    assert (m["part"][r, c] == 1).all()
    mapped, free = (m["percent"][r, c] >= 50).astype(float), np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
    scots, high = pan_nation.scotland(countries, at), f["elevation"][r, c] >= peat_sample.HILL_M
    regions = {"all": scots | ~scots, "England and Wales": ~scots, "its hills": ~scots & high, "its low ground": ~scots & ~high, "Scotland": scots}
    with np.load(path) as z:
        wet, tan = (z["k_pr"][s] - z["k_pet"][s]).sum(1).astype(float), z["p_slope"][s, 0]
        drained = (z["k_pr"][s] - z["k_sun"][s]).sum(1) - 365_250 * 2.1 * tan / (2 * 140)  # peat_quarter.py's year high
    share, blocks, rng = perch_shares(tan)[..., None], peat_sample.block(at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]
    lead = lambda b, i, by=wet: float(np.subtract(*right(b[i], mapped[i], by[i])[:2]))  # noqa: E731
    print("mapped, %:", {k: round(100 * float(mapped[on].mean()), 1) for k, on in regions.items()})
    for pair in pairs:
        name, files = pair.split("=")
        pan, own = (np.load(v) for v in files.split(","))
        assert (pan["at"] == at).all() and (own["at"] == at).all()
        on, there = pan["bog"][:, -1] >= peat.BOG_M, f["parts"][3]
        layer = (1 - share.sum(0)) * on[1] + (share * on[2:]).sum(0)
        tight = {v: (lambda g: there & (g[0] < g[1]))(carried(path, f, ways, level=v)) for v in ("low", "middle", "high")}
        soils = {"tight": on[0], "0.35:0.2": on[2]} | dict(zip(own["arms"].tolist(), np.where(np.isfinite(own["bog"]), own["bog"], 0) >= peat.BOG_M, strict=True))
        base = {}
        for arm, v in soils.items():
            for rest, under in (("no layer", on[1]), ("layer", layer)):
                level = arm.split(":")[2] if arm.count(":") == 2 else "middle"
                b = (np.where(tight[level], v, under) * there).mean(1) * free
                base.setdefault(rest, b)
                text = []
                for region, here in regions.items():
                    i = np.flatnonzero(here)
                    mine, rain = right(b[i], mapped[i], wet[i])[:2]
                    text.append(f"{region} {100 * b[i].mean():.1f} %, right {mine:.1f}, lead {mine - rain:+.1f}, over rain drained by slope {lead(b, i, drained):+.1f}")
                    if region in ("all", "England and Wales"):
                        got = np.array([(lead(b, j), lead(base[rest], j)) for d in draws for j in [d[here[d]]]])
                        text[-1] += f" (lead {np.percentile(got[:, 0], [5, 95]).round(1).tolist()}, less the shut arm's {np.percentile(got[:, 0] - got[:, 1], [5, 95]).round(1).tolist()})"
                print(f"{name}, {arm}, {rest} on the rest: " + "; ".join(text), flush=True)


if __name__ == "__main__":
    {"check": check, "grow": grow, "score": score}[sys.argv[1]](*sys.argv[2:])
