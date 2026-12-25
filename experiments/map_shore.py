"""How far water moves on maps with the river's level under the bank, the sea's floor and the reach of streams, which the level `lent` leaves out (map_shore.yaml).

uv run python experiments/map_shore.py STORE LINES     (today's ground; WOLD_RAW_PATH set)
uv run python experiments/map_shore.py STORE LINES INPUTS PEAT AGE     (peat and sea grown to AGE, years before 1950)"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

from wold.engine.stream import beside, reach
from wold.exchange import Dealt, MapGround, aged
from wold.history.grown import Grown
from wold.sources import Raw

BOXES = {"the Wash": (510000, 300000, 570000, 350000), "Humber": (460000, 400000, 520000, 440000), "Somerset": (315000, 125000, 355000, 165000),
         "Lancashire": (330000, 420000, 370000, 460000), "Broads": (610000, 290000, 660000, 340000)}
SETTLE, YEARS, COVER = 5, 10, 0.9
SEASONS = {"summer": [5, 6, 7, 8], "winter": [11, 0, 1]}
ARMS = ("as now", "bank", "bank and floor", "bank, floor and reach")


def fed(g: MapGround, lines: Path, box, raw) -> np.ndarray:
    """The share of each square's land behind its bank that its streams reach."""
    p = g.engine.places
    d = beside(lines, raw, box)[0]
    k = d.reshape(d.shape[0] // 20, 20, d.shape[1] // 20, 20)[g.at[0], :, g.at[1]]
    bank = p.area[:, [h == "riverbank" for h in p.habitats]].sum(1)
    share = np.exp(-k / np.maximum(reach(p), 1e-6)[:, None, None]).mean((1, 2))
    return np.maximum(share - bank, 0) / np.maximum(1 - bank, 1e-6)


def run(arm: str, store: str, lines: Path, box, weather, raw, grown) -> dict:
    g = MapGround(store, box, 1, weather, 4, rivers=lines, grown=grown, shore=arm != "as now")
    e = g.engine
    if arm != "as now":
        if arm == "bank":
            e.sea_floor = False
            e.reshape()
        if "reach" in arm:
            e.places.near = fed(g, lines, box, raw)
    crowns = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")}
    out = {k: 0.0 for k in SEASONS} | {"index": 0.0}
    for y in range(SETTLE + YEARS):
        f = g.forcing(range(y, y + 1), slow=False)
        g.accept(y, crowns)
        if y >= SETTLE:
            for k, months in SEASONS.items():
                out[k] = out[k] + g.levels[-1][..., months].mean(-1) / YEARS
            out["index"] = out["index"] + f["aet_pet_tm"][0][g.at] / YEARS
    return out


def main(store: str, lines: str, *peat: str) -> None:
    raw, lines, got = Raw.default(download=False), Path(lines), []
    for box in BOXES.values():
        g = MapGround(store, box, rivers=lines)
        base, grown = partial(lambda b, y: b, {k: g.fields[k] for k in ("tas", "pr", "pet")}), None
        p, sea = g.engine.places, np.isfinite(g.engine._sea).reshape(-1)
        if peat:
            grown = Grown.read(Path(peat[0]), Path(peat[1]), *g.squares, int(peat[2]), bare=True)
            base, sea = aged(store, box, g.at, int(peat[2]), raw), np.isfinite(grown.at(int(peat[2]))[2])
        weather = Dealt(raw, *g.squares, g.fields["dtr"], base, SETTLE + YEARS)
        got.append({"area": p.area, "tidal": sea, "free": g.passes} | {a: run(a, store, lines, box, weather, raw, grown) for a in ARMS})
    habitats = np.array(g.engine.places.habitats)
    area, tidal, free = (np.concatenate([x[k] for x in got]) for k in ("area", "tidal", "free"))
    print(f"{len(area)} squares with land, {tidal.sum()} the tide reaches, {free.sum()} with no limit on the stream, {(area[:, habitats == 'riverbank'] > 0).sum()} with a riverbank")
    v = {a: {k: np.concatenate([x[a][k] for x in got]) for k in (*SEASONS, "index")} for a in ARMS}
    for name, on in {"tidal squares": tidal, "other squares with a riverbank": ~tidal & (area[:, habitats == "riverbank"].sum(1) > 0)}.items():
        print(f"\n{name}, {on.sum()}. Depth to water, m, then its change; the share of squares that move by over 0.1 m; change of the drought index")
        for h in habitats:
            j = int(np.flatnonzero(habitats == h)[0])
            q = on & (area[:, j] > 0)
            if h == "water" or q.sum() < 20:
                continue
            w, old = area[q, j], v["as now"]
            print(f"  {h}, {q.sum()} squares, now {np.average(old['summer'][q, j], weights=w):.2f} in summer, {np.average(old['winter'][q, j], weights=w):.2f} in winter, index {np.average(old['index'][q, j], weights=w):.2f}")
            for a in ARMS[1:]:
                d = {k: v[a][k][q, j] - old[k][q, j] for k in (*SEASONS, "index")}
                print(f"    {a:22s} " + "  ".join(f"{k} {np.average(d[k], weights=w):+.2f} ({np.average(np.abs(d[k]) > 0.1, weights=w):.0%})" for k in SEASONS) + f"  index {np.average(d['index'], weights=w):+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
