"""How finely must a month be cut for ground that holds water (month_steps.yaml)? Against twenty steps a month.

uv run python experiments/month_steps.py STORE     WOLD_RAW_PATH set"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import stream
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.core import STEPS
from wold.engine.flood import flood_months
from wold.engine.params import TEXTURES
from wold.engine.site import read_cells
from wold.engine.stream import lag, under_plain
from wold.sources import Raw
from wold.sources.records import haduk_rain, terraclimate
from wold.store import fetch, load_manifest

NEAR = {"hunworth": (606357, 336026), "boxford": (442879, 172000), "wicken": (555500, 270500)}  # recorded years, already on disk
SETTLE, SUMMER, WINTER = 5, [5, 6, 7, 8], [0, 1, 11]
WAYS = {"one step, as now": (1, "start"), "one step, mean": (1, "mean"), "two steps, mean": (2, "mean"), "four steps": (4, "start"), "four steps, mean": (4, "mean"), "twenty": (20, "start")}


def main(store: str) -> None:
    stream.NATION, raw = Path(store), Raw.default()
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    recs, flows = [], []
    for name, (x, y) in NEAR.items():
        s, rain = terraclimate(raw, *to.transform(x, y)), haduk_rain(raw, x, y)
        both = np.arange(1985, 2026)
        both = both[np.isin(both, s["years"]) & np.isin(both, rain["years"])]
        recs.append({k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]})
        flows.append(stream.runoff(Path(store), name, Record.of(recs[-1:]), 0)[:-1])
    bounds = load_manifest(store, "open")["bounds"]
    ncol = round((bounds[2] - bounds[0]) / 1000)
    rng = np.random.default_rng(1)
    f = fetch(bounds, "open", store).fields
    land = f["site_fraction[class]"][..., 1:].sum(-1)
    i = rng.permutation(np.flatnonzero((land > 0.3) & np.isfinite(f["pr"]).all(-1)))[:6000]
    p, g = read_cells(store, bounds, i // ncol, i % ncol)
    h = p.habitats.index("floodplain")
    good = (p.area[:, h] > 0.02) & np.isfinite(g["pr"]).all(-1)
    fen = np.flatnonzero(good & p.fen)[:60]
    every = np.r_[np.flatnonzero(good & ~p.fen)[:120], fen]
    print(f"{len(every)} squares, {len(fen)} of fen")
    pick = lambda q: replace(q, **{k: ([v[j] for j in every] if isinstance(v, list) else v[every]) for k, v in vars(q).items() if k != "habitats" and v is not None and len(v) == len(q.names)})  # noqa: E731
    p, tas, pr, pet = pick(p), g["tas"][every], g["pr"][every], g["pet"][every]
    who = rng.integers(0, 3, len(every))
    rec = Record.of([recs[k] for k in who])
    flow = np.stack([flows[k] for k in who], 1).reshape(len(recs[0]["pr"]), len(every), 12)
    n, half = flow.shape[0], 500 * p.area[:, h]
    opens = np.isin(np.asarray(p.rock), ["chalk", "limestone", "sandstone", "sand"])
    q = np.zeros(p.area.shape)
    q[:, h] = np.where(opens, [TEXTURES[str(t)][2] for t in p.texture[:, h]], 0.0)
    head = np.where(opens[None, :, None], under_plain(flow, np.full(len(every), 0.5), lag(half), 5.0), np.inf)
    days, kinds = 2.2 * flood_months(flow), [(o, f) for o in ("shut", "open") for f in ("no flood", "floods soak")]
    got = {}
    for way, (steps, level) in WAYS.items():
        got[way], at = {}, time.perf_counter()
        for kind in kinds:
            e = Engine(replace(p, through=q) if kind[0] == "open" else p, ["simple"] * 2, ["limited"] * 2, ["off", "grass"], steps=STEPS | {"simple": steps}, level=level)
            w = Weather(tas, pr, pet, rec, np.arange(n)[None], np.zeros(2, int), ["simple"] * 2)
            deep, index, wet = [], [], []
            for t in range(-SETTLE, n):
                e.accept(np.zeros(e.seen.shape))
                j = max(t, t % SETTLE)
                more = {"flow": flow[None, j]} | ({"head": head[None, j]} if kind[0] == "open" else {}) | ({"flooded": days[None, j]} if kind[1] != "no flood" else {})
                y = e.year(w.year(j) | {k: np.broadcast_to(v, (2, *v.shape[1:])) for k, v in more.items()})
                if t >= 0:
                    deep.append(y["water_depth"][:, :, h]), index.append(y["index"][:, :, h]), wet.append(y["wetness"][:, :, h])
            assert np.abs(e.residual()).max() < 1e-6
            d = np.array(deep)
            on = slice(None) if kind[0] == "shut" else opens
            got[way][kind] = [np.median(d[..., m].mean(-1), 0)[:, on] for m in (SUMMER, WINTER)] + [np.array(index)[:, :, on], np.array(wet)[:, :, on]]
        print(f"{way}: {time.perf_counter() - at:.1f} s")
    line = lambda a, b: f"{np.median(np.abs(a - b)):.3f} {np.quantile(np.abs(a - b), 0.9):.3f} ({np.mean(a - b):+.3f})"  # noqa: E731
    for kind in kinds:
        print("\n" + ", ".join(kind) + "; middle miss, nine in ten under, (mean): summer m | winter m | drought index | roots under water")
        for way in list(WAYS)[:-1]:
            print(f"  {way:18s}" + " | ".join(line(a, b) for a, b in zip(got[way][kind], got["twenty"][kind], strict=True)))


if __name__ == "__main__":
    main(*sys.argv[1:])
