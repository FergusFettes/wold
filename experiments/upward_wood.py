"""Building. Repeat the wet bench with the weather and rivers of bare_chalk_floor.

uv run --with WEALD python experiments/upward_wood.py STORE LINES OUT.csv [YEARS [ARM]]
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from bare_chalk_floor import station_record
from boxford_stage import WEED_SEASON
from flood_winters import basin
from open_floor import BANKFULL, permeable
from scipy.spatial import cKDTree

from wold import rivers
from wold.engine import Engine, Weather, draw
from wold.engine.params import TEXTURES
from wold.engine.site import read
from wold.engine.stream import bankfull_ratio, chalk_floor, lag, reach, under_plain
from wold.grid import YEAR_S
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.sources.ground import BEDROCK, bare_chalk
from wold.store import fetch, load_manifest

HERE = Path(__file__).parent


def streams(store, lines, points, p, fields, rec):
    net = rivers.Network.load(lines)
    rock = fetch(load_manifest(store, "open")["bounds"], "open", store, groups=("static",)).fields
    chalk = rock["bedrock_class"] == BEDROCK.index("chalk")
    bare = bare_chalk(rock)
    r, c = np.divmod(net.cell, net.shape[1])
    per = round(1000 / rivers.RES)
    pixels = np.indices((per, per)).reshape(2, -1).T
    length = reach(p)
    h = p.habitats.index("floodplain")
    through = np.zeros_like(p.area)
    wet = rec.pr.mean(2) / rec.pr.mean((0, 2))
    flows = np.zeros((*wet.shape, 12))
    heads = {k: np.full_like(flows, np.inf) for k in ("old", "bare", "old_weed2", "bare_weed2")}
    near = np.zeros(len(points))
    for j, (name, x, y) in enumerate(points):
        top = int((net.bounds[3] - y) // 1000) * per
        left = int((x - net.bounds[0]) // 1000) * per
        # Nearest mapped channel for each 50 m pixel, including the neighbouring squares.
        local = (r >= top - per) & (r < top + 2*per) & (c >= left - per) & (c < left + 2*per)
        idx = np.flatnonzero(local)
        if not idx.size:
            continue
        tree = cKDTree(np.column_stack((r[idx] - top, c[idx] - left)))
        distance, nearest = tree.query(pixels)
        near[j] = np.exp(-distance * rivers.RES / length[j]).mean()
        here = idx[(r[idx] // per == top // per) & (c[idx] // per == left // per)]
        candidates = here if here.size else idx[np.unique(nearest)]
        at = candidates[net.flow[candidates].mean(1).argmax()]
        q = net.flow[at].astype(float)
        flows[:, j] = wet[:, j, None] * q * (YEAR_S / 12000)
        if not p.area[j, h] or not permeable(fields["rock"][j], fields["cover"][j]):
            continue
        if not here.size:
            raise ValueError(f"No local channel for {name}")
        rr, cc, weights = basin(net, x, y)
        deep = rivers.depth(q.mean(), q.mean(), net.slope[at])
        through[j, h] = TEXTURES[p.texture[j, h]][2]
        ch = float(np.average(chalk[rr, cc], weights=weights))
        bc = float(np.average(bare[rr, cc], weights=weights))
        rough = 1.0 + ch * WEED_SEASON
        for key, ratio, r_scale in (
            ("old", bankfull_ratio(ch, BANKFULL), 1.0),
            ("bare", bankfull_ratio(bc, geometric=True), 1.0),
            ("old_weed2", bankfull_ratio(ch, BANKFULL), rough),
            ("bare_weed2", bankfull_ratio(bc, geometric=True), rough),
        ):
            heads[key][:, j] = under_plain(flows[:, [j]], [deep], lag(500*p.area[j, h]), ratio, roughness=r_scale)[:, 0]
            print(name, key, float(ratio), heads[key][:, j].mean())
    return near, through, flows, heads


def average(a):
    return np.concatenate([a, a.mean(0, keepdims=True)])


def main(store, lines, out, years="300", only=None):
    years = int(years)
    if years <= 0 or years % 10:
        raise ValueError("need whole decades")
    spec = yaml.safe_load((HERE / "switches.yaml").read_text()) | yaml.safe_load((HERE / "bench_wet.yaml").read_text())
    points = [(q["name"], float(q["x"]), float(q["y"])) for q in csv.DictReader((HERE / "places_wet.csv").open())]
    p, fields = read([store]*len(points), points)
    rec = station_record(points)
    near, through, flows, heads = streams(store, lines, points, p, fields, rec)
    from switches import SUPPLY, WoldGround, load, runner
    from weald.core.model import RAW

    lib = load("british15+riparian")
    alpha = 1 - np.asarray(lib.arrays(["kdrtol"])["kdrtol"])
    fields["classes"] = [c | {"flood_days": GAUGED_FLOOD_DAYS} if c["name"] == "floodplain" else c for c in fields["classes"]]
    seeds, patches = 3, spec["patches"]
    sequence = np.repeat(np.arange(seeds), patches)
    picks = np.stack([draw(s+1, len(rec.years), years, spec["block"]) for s in range(seeds)])
    n = len(sequence)
    weather = Weather(fields["tas"], fields["pr"], fields["pet"], rec, picks, sequence, ["simple"]*n)
    columns = sequence*100 + np.tile(np.arange(patches), seeds)
    arms = [
        ("shut", None, False, None),
        ("two_way", "old", False, through),
        ("up_old", "old", True, through),
        ("up_bare", "bare", True, through),
        ("chalk_springs", "old", True, chalk_floor(p)),
        ("chalk_old_weed2", "old_weed2", True, chalk_floor(p)),
        ("chalk_bare_weed2", "bare_weed2", True, chalk_floor(p)),
    ]
    if only:
        wanted = set(only.split(","))
        unknown = wanted - {a[0] for a in arms}
        if unknown:
            raise ValueError(f"unknown arm {sorted(unknown)}")
    else:
        wanted = None
    rows = []
    for arm, key, up, floor in arms:
        if wanted and arm not in wanted:
            continue
        for supply, rain in SUPPLY.items():
            engine = Engine(replace(p, near=near, through=floor), ["simple"]*n, ["limited"]*n, ["grass"]*n,
                            level="mean", upward_floor=up)
            ground = WoldGround(engine, weather, fields, spec["min_area"], list(range(len(points))), columns,
                                alpha, np.zeros(n, bool), only=spec["habitats"] + ["mid_slope", "upper_slope"], flows=average(flows),
                                flood_years=True, head=average(heads[key]) if key else None)
            run = runner("bins", ground, lib=lib, observe="stand", seed_rain=rain, chunk=1, disturbance="reset")
            state, totals, october = None, [], []
            for y in range(0, years, 10):
                state, raw, area = run.run(range(y, y+10), seed=1, state=state)
                october.append(np.mean(ground.depths, axis=0)[..., 9])
                stand = np.take(raw[..., 0, :, :], [RAW.index("stems"), RAW.index("ba")], axis=-1)
                totals.append((stand * 1e4 / area[..., 0, None, None]).mean(0))
            residual = np.max(np.abs(engine.residual()))
            print(arm, supply, ground.shape, residual)
            assert residual < 1e-7
            last = spec["last"] // 10
            end = np.mean(totals[-last:], axis=0)
            depth = np.mean(october[-last:], axis=0)
            assert np.isfinite(end).all() and np.isfinite(depth).all() and engine.seen.any()
            for j, name in enumerate(p.names):
                on = ground.j == j
                if name != "chalk":
                    on &= np.isin(np.array(p.habitats)[ground.h], spec["habitats"])
                if not on.any():
                    raise ValueError(f"no habitat for {name}")
                weights = p.area[j, ground.h[on]]
                value = np.average(end[on], axis=0, weights=weights)
                water = np.average(depth[on], axis=0, weights=weights).reshape(seeds, patches).mean(1)
                for s, v in enumerate(value.reshape(seeds, patches, -1, 2).mean(1)):
                    stems, ba = v.sum(0)
                    rows.append(dict(arm=arm, supply=supply, place=name, seed=s, october=water[s], stems=stems, ba=ba,
                                     **dict(zip(lib.names, v[:, 1]/max(ba, 1e-9), strict=True))))
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
