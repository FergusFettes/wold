"""wold's peat over all Britain, 11,700 years at 1 km (peat_nation.yaml).

uv run python experiments/peat_nation.py prepare STORE LINES IN.npz     WOLD_RAW_PATH set; what the run reads, with no raw map in it
uv run python experiments/peat_nation.py sea STORE LINES IN.npz OUT.npz [FLOOR.npz]   IN with the sea behind the rivers, for a run with "sea" among its rules. FLOOR, from fen_floor.py: on the ground as it was, given and never scored in the lowlands
uv run python experiments/peat_nation.py climate IN.npz MODEL OUT.npz     IN under another of climate.MODELS; TraCE's in a folder of its own
uv run python experiments/peat_nation.py clock IN.npz century|month     ground moved every century against every ten years, 400 squares
uv run python experiments/peat_nation.py run IN.npz OUT.npz PROCESSES STEPS [ARMS RULES]   bogs and fens; the standard rules need the sea"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wold.engine import Places
from wold.grid import Grid
from wold.history.climate import Past, lattice
from wold.history.guard import BRITAIN
from wold.history.peat import BOG_M, RULES, START, bogs, fens
from wold.history.sea import Behind, behind, laid_since
from wold.history.start import places
from wold.settings import NAMED
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch

BLOCK, FLOODPLAIN = 500, 2  # squares a process takes at once
ARMS = ["warmth", "sun"]
KEYS = ("area", "soil_depth", "height", "wetness", "to_channel", "slope", "tight", "texture")


def prepare(store: str, lines: str, out: str) -> None:
    f, raw = fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    share = f["site_fraction[class]"]
    at = np.argwhere(np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (share[..., 1:].sum(-1) > 0))
    p, k = places(store, at[:, 0], at[:, 1], lines)
    sun = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float)))[at[:, 0], at[:, 1]]
    lost = ~np.isfinite(sun).all(-1)
    sun[lost] = k["pet"][lost]
    np.savez_compressed(out, at=at, **{f"p_{n}": getattr(p, n) for n in KEYS}, **{f"k_{n}": v.astype("f4") for n, v in k.items()}, k_sun=sun.astype("f4"),
                        change=lattice(BRITAIN, raw), floodplain=np.nan_to_num(share[at[:, 0], at[:, 1], FLOODPLAIN]))
    print(f"{len(at):,} squares; {lost.sum()} without the grids of sun and wind take Thornthwaite's evaporation; floodplain on {(share[at[:, 0], at[:, 1], FLOODPLAIN] > 0.01).mean():.0%}")


def ground_before(fields, floor: str) -> np.ndarray:
    """How far (m) each square of the map lay under today's: the Fens by `floor` (fen_floor.py), other low ground by its drift."""
    old, fen = np.load(floor), np.full(fields["elevation"].shape, np.nan)
    fen[np.ix_(1229 - old["north"].astype(int) // 1000, old["east"].astype(int) // 1000)] = old["ground"]
    return laid_since(np.array(SUPERFICIAL)[np.nan_to_num(fields["superficial_class"]).astype(int)], fields["elevation"], fields["elevation"] - fen)


def sea(store: str, lines: str, path: str, out: str, floor: str = "") -> None:
    z, f = dict(np.load(path)), fetch(BRITAIN, "open", store).fields
    lower = ground_before(f, floor) if floor else np.zeros(f["elevation"].shape)
    b = behind(lines, Raw.default(download=False), z["at"], lower=lower)
    height = np.nan_to_num(f["height_over_stream[class]"][z["at"][:, 0], z["at"][:, 1], FLOODPLAIN])
    np.savez_compressed(out, **z, s_height=height.astype("f4"), s_lower=lower[z["at"][:, 0], z["at"][:, 1]].astype("f4"), **{f"s_{k}": v.astype("f4") for k, v in vars(b).items()})
    print(f"the sea reaches {np.mean(np.max([b(a) for a in range(0, START, 500)], 0) > 0):.0%} of squares at some time")


def climate(path: str, model: str, out: str) -> None:
    z = dict(np.load(path))
    was = np.stack([z.pop(k) for k in ("warm", "rain", "evap")]) if "warm" in z else z["change"]
    z["change"] = lattice(BRITAIN, Raw.default(download=False), model)
    np.savez_compressed(out, **z, climate=model)
    print(f"{model}: {len(z['change'][0])} dates; " + (f"off the old by {np.abs(was - z['change']).max():.1e} at most" if was.shape == z["change"].shape else "of another length"))


def take(z, s):
    """The ground and climate of squares `s`: Places, and `at(age)` giving climate by arm (warmth, sun), (2, places, 12)."""
    p = Places([str(i) for i in s], ["lower_slope"], bog=np.zeros(len(s), bool), plain_m=1000 * z["floodplain"][s], **{n: z[f"p_{n}"][s] for n in KEYS})
    now = {"tas": z["k_tas"][s].astype(float), "pr": z["k_pr"][s].astype(float), "pet": np.stack([z["k_pet"][s], z["k_sun"][s]]).astype(float)}
    change = z["change"] if "change" in z else np.stack([z["warm"], z["rain"], z["evap"]])
    return p, Past(now, z["at"][s, 1] * 1000 + 500, (1229 - z["at"][s, 0]) * 1000 + 500, change).at


def one(args):
    path, s, steps, arms, rules = args
    z = np.load(path)
    first = lambda at: lambda age: {k: v[:arms] if k == "pet" else v for k, v in at(age).items()}  # noqa: E731
    p, at = take(z, s)
    rules, wet = dict(rules), {"told": True}
    if rules.pop("sea"):  # of the fens alone
        b = Behind(*(z[f"s_{k}"].astype(float) for k in ("z", "sill", "far", "levels"))).some(s[z["floodplain"][s] > 0.01])
        wet = {"told": False, "river": b, "silt": b.silt(), "height": z["s_height"][s[z["floodplain"][s] > 0.01]]}
    bog, lost = bogs(p, first(at), arms, **month(steps), **rules)
    f, plain = np.zeros(bog.shape, "f4"), np.flatnonzero(z["floodplain"][s] > 0.01)
    if len(plain):
        q, at = take(z, s[plain])
        f[:, :, plain] = fens(q, first(at), arms, **month(steps), **rules, **wet)
    return s, bog.astype("f4"), f, lost


def run(path: str, out: str, processes: str, steps: str, arms: str = "1", rules: str = "standard") -> None:
    """`arms`: how many of ARMS, from the first. `rules`: one of peat.RULES, or JSON of what differs from the plain ones."""
    use = RULES[rules] if rules in RULES else RULES["plain"] | json.loads(rules)
    n, t = len(np.load(path)["at"]), time.time()
    order = np.random.default_rng(0).permutation(n)
    peat = {k: np.zeros((START // 100, int(arms), n), "f4") for k in ("bog", "fen")}
    with ProcessPoolExecutor(int(processes)) as pool:
        for i, (s, b, f, lost) in enumerate(pool.map(one, [(path, np.sort(order[j:j + BLOCK]), int(steps), int(arms), use) for j in range(0, n, BLOCK)])):
            assert lost < 1e-6
            peat["bog"][..., s], peat["fen"][..., s] = b, f
            if i % 40 == 0:
                print(f"{i * BLOCK:,} of {n:,} squares, {time.time() - t:.0f} s", flush=True)
    z = np.load(path)
    np.savez_compressed(out, at=z["at"], floodplain=z["floodplain"], arms=ARMS[: int(arms)], rules=json.dumps(use), age=np.arange(START - 100, -1, -100), **{k: np.round(v * 100).astype("u2") for k, v in peat.items()})
    print(f"done in {time.time() - t:.0f} s")


def month(steps):
    """The engine's options for a month in `steps` steps."""
    return NAMED["standard"].but(peat_steps=steps).peat()


def timed(args):
    path, every, years, seed, steps = args
    z, t = np.load(path), time.time()
    p, at = take(z, np.sort(np.random.default_rng(3).permutation(len(z["at"]))[:400]))
    return bogs(p, at, len(ARMS), every, years, seed, **month(steps))[0], time.time() - t


CLOCKS = {  # years between moves of the ground, years of water at each, weather, steps a month; the first is the truth
    "century": ((10, 10, 0, 20), (10, 10, 1, 20), (10, 3, 0, 20), (100, 20, 0, 20), (100, 10, 0, 20), (100, 10, 1, 20), (100, 5, 0, 20)),
    "finer": ((100, 20, 0, 40), (100, 20, 0, 20), (100, 20, 0, 80)),
    "month": ((100, 20, 0, 20), (100, 20, 0, 10), (100, 20, 0, 4), (100, 20, 0, 2), (100, 20, 1, 4)),
}


def clock(path: str, which: str) -> None:
    ways = [(path, *w) for w in CLOCKS[which]]
    with ProcessPoolExecutor(len(ways)) as pool:
        got = list(pool.map(timed, ways))
    truth = got[0][0]
    for (_, every, years, seed, steps), (peat, s) in zip(ways, got, strict=True):
        a, b = peat[-1] >= BOG_M, truth[-1] >= BOG_M
        both, first = a & b, lambda v: START - 100 * (v >= BOG_M).argmax(0)
        off = np.abs(peat[-1][both] / truth[-1][both] - 1)
        print(f"every {every}, {years} years of water, weather {seed}, {steps} steps a month: {s:.0f} s; bogs {a.mean(1).round(3)} for {b.mean(1).round(3)}, alike {np.mean(a == b):.1%}; depth {np.median(peat[-1][a]):.2f} m, off by {np.median(off):.1%}, nine in ten under {np.quantile(off, 0.9):.1%}; start off by {np.quantile(np.abs(first(peat) - first(truth))[both], 0.9):.0f} years at nine in ten", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "sea": sea, "climate": climate, "clock": clock, "run": run}[sys.argv[1]](*sys.argv[2:])
