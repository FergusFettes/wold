"""Thin soil on bare chalk and limestone, option `thin`: years too dry for each kind, and the rivers (thin_chalk.yaml).

uv run python experiments/thin_chalk.py STORE LINES.npz BASINS.npz      WOLD_RAW_PATH set; two minutes. STORE cut with depth_class"""

import csv
import sys

import numpy as np
from daily_flows import places as at_of
from deep_rivers import basins, leaves
from dry_years import AGE, HALF, PLACES, YEARS, ground
from wet_ground import ROOT

from wold.engine.params import DEEP, THIN, THIN_ROCKS
from wold.history.guard import BRITAIN
from wold.sources.ground import BEDROCK, DEPTH_CLASS, SUPERFICIAL
from wold.store import fetch

KINDS = {"alder": 0.08, "elm": 0.16, "beech, oak, ash, birch": 0.25, "hazel, lime": 0.33, "pine": 0.37}
MOST, FULL = 1.5, 1.3  # m of soil on level ground, and what deep_rivers.py gives a basin


def main(store, lines, path):
    f = fetch(BRITAIN, "open", store).fields
    bare = (np.nan_to_num(f["superficial_class"], nan=-1) == SUPERFICIAL.index("none_mapped")) & (np.nan_to_num(f["land_fraction"]) >= 0.5)
    rock = {k: bare & (np.nan_to_num(f["bedrock_class"], nan=-1) == BEDROCK.index(k)) for k in THIN_ROCKS}
    by = np.array([THIN.get(k, MOST) for k in DEPTH_CLASS])[np.nan_to_num(f["depth_class"]).astype(int)] / MOST
    for k, on in rock.items():
        print(f"bare {k}: {on.sum():,} squares, soil's middle {np.median(f['soil_depth'][on]):.2f} m, thin {np.median((f['soil_depth'] * by)[on]):.2f}")
    n = int(2 * HALF // 1000)
    many = rock["limestone"][:1230 // n * n, :660 // n * n].reshape(1230 // n, n, 660 // n, n).sum((1, 3))
    r, c = np.unravel_index(many.argmax(), many.shape)
    places = {"chalk": PLACES["chalk"], "limestone": ((c + 0.5) * n * 1000, 1_230_000 - (r + 0.5) * n * 1000)}
    for k, (x, y) in places.items():
        box = (x - HALF, y - HALF, x + HALF, y + HALF)
        for start, model, name in ((0, "hadcm3", "today"), (AGE, "hadcm3", "9,700 BP"), (AGE, "hadcm3_fine", "9,700 BP, finer air")):
            for thin in (False, True):
                g = ground(store, lines, box, start, model, deep=True, thin=thin)
                v = [g.forcing(range(q, q + 20)) for q in range(0, YEARS, 20)]
                i, w = (np.concatenate([a[m][:, *g.at] for a in v]) for m in ("aet_pet_tm", "wetness"))
                j, h = np.arange(len(g.at[0])), g.share[g.at][:, 1:].argmax(-1) + 1
                on = rock[k][g.squares]
                i, w = i[:, j, h][:, on], w[:, j, h][:, on]
                say = ", ".join(f"{t} {(i < 1 - s).mean():.3f}" for t, s in KINDS.items())
                print(f"{k} at {x:.0f} {y:.0f}, {on.sum()} squares, {name}, {'thin ' if thin else 'usual'}: {say}; wetness {w.mean():.3f}; leaves the ground {g.engine.books[0][on, 3].mean() / YEARS:.0f} mm", flush=True)
    tas, pr, asked, _, _, _, gauged, record = basins(store, path).values()
    d = np.load(path)
    at = at_of(d, f)
    ids = {q["id"] for q in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if q["part"] == "build"}
    km2 = d["km2"][np.array([str(int(i)) in ids for i in d["id"]])].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    pet = next(v for t, v in asked.items() if t != "Hargreaves")
    soil = leaves(tas, pr, pet, record, None)
    for k, on in rock.items():
        of = share @ on.reshape(-1)[at].astype(float)
        thinner = share @ (on * by).reshape(-1)[at] / np.maximum(of, 1e-9)
        flows = {}
        for name, m in (("usual", np.ones(len(of))), ("thin", np.where(of > 0, thinner, 1.0))):
            flows[name] = soil + of * (leaves(tas, pr, pet, record, DEEP.get(k), soil=FULL * m) - soil)
        for t, w in (("half", 0.5), ("a fifth", 0.2)):
            if (g := of >= w).any():
                print(f"rivers on {t} or more bare {k}, {g.sum()} gauges, soil {FULL * thinner[g].mean():.2f} m: " + "; ".join(f"{name} {np.median((q - gauged)[g]):+.0f} mm, size of the miss {np.median(np.abs(q - gauged)[g]):.1f}" for name, q in flows.items()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
