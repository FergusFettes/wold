"""Fingerprints of what wold works out, to show that a change of form changes no result.

uv run python scripts/same.py            compares with scripts/same.json, and names each piece and field that differs
uv run python scripts/same.py --write    keeps today's fingerprints, for a change that is meant to change results
uv run python scripts/same.py PIECE ...  only these pieces
WOLD_SAME_BY=warmth uv run ...           told evaporation by warmth throughout, and mapped bog dry under trees; its fingerprints are kept apart

Needs the national stores under WOLD_OUT and the raw files under WOLD_RAW_PATH, so it is for the machine that has them. In a worktree, start it from the checkout
that does, for data/raw and the climates' extracts, out/snapshots-britain-*.npz and out/modern-step.npz, are looked for under the folder the run starts in:

cd CHECKOUT && WOLD_OUT=$PWD/out WOLD_RAW_PATH=OTHER/raw uv run --project WORKTREE python WORKTREE/scripts/same.py

A piece whose input is not there says so, is not compared, and nothing is written. Another kind of processor rounds
otherwise: fingerprints are kept by kind."""

import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("WOLD_OUT", "out"))
STORE = OUT / "gb-01851de-sun/natural"  # gb-01851de with evaporation by the sun laid in it: `wold sun`
WARMTH = os.environ.get("WOLD_SAME_BY") == "warmth"  # everything told evaporation by warmth, which must keep the digits it had while it was the default
ASK = {"evaporation": "warmth"} if WARMTH else {}
BOG = {"bog_water": False} if WARMTH else {}
LINES = OUT / "rivers/britain-280331b6.npz"
SQUARES, PEAT = OUT / "peat-nation/in-sea-open.npz", OUT / "nation-sea-open/out/peat-nation/nation-sea-open.npz"
KEPT = Path(__file__).with_suffix(".json")
TILE = (540_000, 290_000, 560_000, 310_000)  # low ground behind the Wash: fen, clay, river and sea
HILL = (243_000, 716_000, 259_000, 732_000)  # Highland glens, for a cut


def raw():
    from wold.sources import Raw

    return Raw.default(download=False)


def joined():
    """Four years of a tile 7,000 years ago: peat, sea, rivers, storms, dealt weather, crowns handed back each year."""
    from wold.exchange import Dealt, MapGround, aged
    from wold.history.grown import Grown

    start, at = 7000, MapGround(STORE, TILE, **ASK)
    rows, columns = at.at[0] + at.grid.y0, at.at[1] + at.grid.x0
    weather = Dealt(raw(), rows, columns, np.full((len(rows), 12), 7.0), aged(STORE, TILE, at.at, start, raw(), **(ASK or {"peat_evaporation": "warmth"})), 4, seed=3)
    g = MapGround(STORE, TILE, weather=weather, water_steps=4, grown=Grown.read(SQUARES, PEAT, rows, columns, start, bare=True), rivers=LINES, storms=1, peat_evaporation=None if WARMTH else "own", **BOG)
    out, rng = {f"static {k}": v for k, v in g.static().items()}, np.random.default_rng(1)
    for year in range(4):
        out |= {f"year {year} {k}": v for k, v in g.forcing(range(year, year + 1)).items()}
        g.accept(year, {"crown_cover": rng.uniform(0, 1, g.share.shape).astype("f4")})
    return out


def nation():
    """One year of the whole country with its rivers, in average weather, without the shore: as it was before 26 December 2026, when the shore became the default."""
    from wold.exchange import MapGround
    from wold.history.guard import BRITAIN

    return MapGround(STORE, BRITAIN, rivers=LINES, shore=False, **ASK, **BOG).forcing(range(1))


def peat():
    """Today's depth of bogs and fens on 150 squares, grown over 11,700 years with the sea."""
    from wold.history import nation
    from wold.history.peat import RULES

    s = np.sort(np.random.default_rng(5).permutation(len(np.load(SQUARES)["at"]))[:150])
    _, bog, fen, lost = nation.one((SQUARES, s, 20, 2, RULES["standard"]))
    return {"bog": bog[::20], "fen": fen[::20], "bog now": bog[-1], "fen now": fen[-1], "lost": np.array(lost)}


def climates():
    """The climates through time, at five places; those whose data are at hand."""
    from wold.history import climate

    x, y = np.array([587e3, 480e3, 355e3, 325e3, 250e3]), np.array([283e3, 190e3, 559e3, 786e3, 60e3])
    out = {}
    for model in climate.MODELS:
        warm, rain, pet = climate.changes(x, y, raw(), model)
        out |= {f"{model} warmth": warm, f"{model} rain": rain, f"{model} evaporation": pet}
    return out


def cut():
    """A new cut of 16 km of hills at 1 km from the raw maps, with habitats."""
    from wold.cut import cut
    from wold.grid import Grid
    from wold.store import fetch

    with tempfile.TemporaryDirectory() as d:
        cut(Grid("EPSG:27700", 1000, *HILL), "open", d, raw(), habitat_preset="mosaic", water="natural", sun=False if WARMTH else None)
        return fetch(HILL, "open", d).fields


def rivers():
    """Lines cut from made-up hills, and the size of the country's own."""
    from wold import rivers

    a = np.linspace(0, 6, 240)
    z = (np.add.outer(np.linspace(80, 5, 240), 6 * np.abs(np.sin(a))) + 2 * np.sin(3 * np.add.outer(a, 2 * a))).astype("float32")
    d8 = rivers.directions(z, np.zeros(z.shape, bool))
    n = rivers.network(z, d8, 50 + 40 * np.cos(np.arange(12) / 6 * np.pi)[:, None, None] * np.ones((12, 12, 12)), (0, 0, 12000, 12000), 20)
    whole = rivers.Network.load(LINES)
    k = np.linspace(0, len(whole.cell) - 1, 5000).astype(int)
    out = {"ways": d8} | {k: v for k, v in vars(n).items() if isinstance(v, np.ndarray)}
    out |= {f"nation {q} {at}": getattr(whole, q)(at=at)[k] for q in ("depth", "speed") for at in ("run", "riffle")} | {"nation width": whole.width()[k]}
    tas, pr, pet = (np.array(v, float) for v in (8 - 6 * np.cos(np.arange(12) / 6 * np.pi), np.full(12, 90.0), 45 - 40 * np.cos(np.arange(12) / 6 * np.pi)))
    return out | {"runoff": rivers.monthly_runoff(*(np.tile(v, (3, 1)) * np.array([1, 0.8, 1.2])[:, None] for v in (tas, pr, pet)))}


def gates():
    """Traffic and gates over made-up ground."""
    from wold import gates

    a = np.linspace(0, 9, 90)
    z = 30 * np.sin(np.add.outer(a, 0.7 * a)) + 20 * np.cos(np.subtract.outer(a, a))
    cost = np.where(np.abs(np.add.outer(a, -a)) < 0.15, 25.0, 1.0 + 0.5 * np.sin(np.add.outer(2 * a, a)) ** 2)
    p = gates.starts(cost, 50.0)
    out = {"traffic": gates.traffic(cost, 50.0, p, z=z, climb=2.0), "starts": p}
    for i, g in enumerate(gates.gates(cost, 50.0, p, top=4, z=z, climb=2.0)):
        out |= {f"gate {i} {k}": np.asarray(v) for k, v in vars(g).items() if v is not None and np.asarray(v).dtype != object}
    return out


def site():
    """Water and chemistry of thirty points of the store, at each level of detail and with each named option."""
    from wold.engine import Engine
    from wold.engine.chemistry import Chemistry
    from wold.engine.site import read

    points = [(f"p{i}", 245_500.0 + 13_000 * i, 95_500.0 + 29_000 * (i % 5) * (1 + i % 3)) for i in range(30)]
    points = [p for p in points if p[1] < 640_000]
    keep = []
    for p in points:
        try:
            read([STORE], [p], **ASK)
            keep.append(p)
        except (KeyError, ValueError, IndexError):
            continue
    p, f = read([STORE] * len(keep), keep, **ASK)
    climate, out = {k: np.asarray(f[k], float)[None] for k in ("tas", "pr", "pet")}, {}
    for name, soil, table, canopy, how in (
        ("simple", "simple", "simple", "on", {}), ("detailed", "detailed", "simple", "on", {}), ("river", "simple", "river", "on", {}), ("no table", "simple", "off", "off", {}),
        ("mean level", "simple", "simple", "on", {"level": "mean"}), ("drains", "simple", "simple", "on", {"bog": False, "fen": False, "held_floodplain": False}),
        ("rock", "simple", "simple", "on", {"rock_table": True}), ("forclim", "simple", "simple", "on", {"melt": "forclim"}), ("drawn days", "simple", "simple", "on", {"snow": "drawn_days"})):  # fmt: skip
        e = Engine(p, [soil], [table], [canopy], **how)
        for _ in range(3):
            got = e.year(climate)
        out |= {f"{name} {k}": v for k, v in got.items()} | {f"{name} stored": e.stored()}
    n = len(p.names)
    c = Chemistry(p, (["chalk", "mudstone", "sandstone"] * n)[:n], (["none", "till", "blown_sand"] * n)[:n], np.full(n, 9.0), np.array([0.0, 0.35]), carbonate=np.full((n, 2), 0.01), start=0.9) if n else None
    shape = (2, *p.area.shape)
    for _ in range(200):
        got = c.year(np.full(shape[:2], 0.9), np.stack([np.full(shape, 0.6), np.full(shape, 0.4)], -1))
    return out | {f"chemistry {k}": v for k, v in got.items()} | {"measured ph": c.measured()}


PIECES = {f.__name__: f for f in (joined, nation, peat, climates, cut, rivers, gates, site)}


def mark(v) -> str:
    v = np.ascontiguousarray(v)
    return hashlib.sha256(f"{v.dtype} {v.shape}".encode() + v.tobytes()).hexdigest()[:16]


def work(name):
    t = time.time()
    try:
        return name, {k: mark(v) for k, v in PIECES[name]().items()}, time.time() - t
    except FileNotFoundError as e:
        return name, {"missing": str(e)}, time.time() - t
    except Exception as e:  # one broken piece does not hide the rest
        traceback.print_exc()
        return name, {"broken": repr(e)}, time.time() - t


def main():
    ask = [a for a in sys.argv[1:] if a != "--write"] or list(PIECES)
    kept, here = json.loads(KEPT.read_text()) if KEPT.exists() else {}, f"{platform.system()} {platform.machine()}{', by warmth' if WARMTH else ''}"
    old, bad, gone = kept.get(here, {}), 0, []
    with ProcessPoolExecutor(2) as pool:
        for name, got, s in pool.map(work, ask):
            if "missing" in got:
                gone.append(name)
                print(f"{name:9s} INPUT MISSING, not compared: {got['missing']}", flush=True)
                continue
            was = old.get(name, {})
            off = sorted(k for k in got.keys() | was.keys() if got.get(k) != was.get(k))
            bad += bool(off)
            print(f"{name:9s} {len(got):4d} fields {s:5.0f} s  " + ("the same" if not off else f"{len(off)} DIFFER: {', '.join(off[:6])}"), flush=True)
            old[name] = got
    broken = [k for k, v in old.items() if "broken" in v]
    if "--write" in sys.argv and (gone or broken):
        sys.exit(f"nothing written: {', '.join(gone + broken)} could not be worked out")
    if "--write" in sys.argv:
        KEPT.write_text(json.dumps(kept | {here: dict(sorted(old.items()))}, indent=1, sort_keys=True) + "\n")
    elif bad or gone:
        sys.exit(1)


if __name__ == "__main__":
    main()
