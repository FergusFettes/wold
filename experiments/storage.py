"""Does a place's loss of forest in dry years rest on the soil's storage or on the time step?

uv run --with-editable <weald> python experiments/storage.py upland --stores out/e1
--factors takes multiples of the engine's storage, or measured values by soil structure: poor, moderate, good, and
silt, which is moderate with silt loam where the others put chalk under a chalk topsoil. moderate@1.1 counts no water below 1.1 m.

First the drought index of each habitat against the limits of the main trees, then the trees, as individuals."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from holds import places, sourced
from stream import REACH
from switches import HERE, LIMITS, SUPPLY, grow, setup
from weald.taxa.library import load

from wold.engine.params import VALUE
from wold.engine.site import read

SHOW = ("elm", "ash", "alder", "oak", "birch", "pine")
YEARS, SEEDS, LAST = 800, 5, 200


def scaled(spec, place, stores, alpha, factor):
    ground, _ = setup(spec, [place], stores, SEEDS, YEARS, alpha, True)
    e = ground.e
    if isinstance(factor, str):
        _, fields = read([stores / place], [q for q in places() if q[0] == place])
        kind, _, deepest = factor.partition("@")
        how = {"structure": "moderate", "chalk": False} if kind == "silt" else {"structure": kind}
        if deepest:
            how["deepest"] = float(deepest)
            cm = 100 * np.minimum(e.places.soil_depth, float(deepest))
            e.top_roots = (1 - VALUE["root_beta"] ** np.minimum(cm, 100 * e.top_m)) / (1 - VALUE["root_beta"] ** np.maximum(cm, 1e-4))
        top, sub = (v[None] for v in sourced(e.places, fields, 0, **how))
    else:
        top, sub = e.cap_top * factor, (e.cap - e.cap_top) * factor
    was, was_top = e.cap, e.cap_top
    e.cap, e.cap_top = top + sub, top
    two = e._two[:, None, None]
    full = {"soil": (np.where(two, was_top, was), np.where(two, top, top + sub)), "subsoil": (was - was_top, sub)}
    for k, (old, new) in full.items():
        e.state[k] = np.ascontiguousarray(e.state[k] * np.divide(new, old, out=np.ones(np.broadcast_shapes(np.shape(new), np.shape(old))), where=old > 0))
    e.start = e.stored()
    return ground


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("place")
    ap.add_argument("--stores", type=Path, required=True)
    ap.add_argument("--factors", type=lambda s: [v if v.split("@")[0] in ("poor", "moderate", "good", "silt") else float(v) for v in s.split(",")], default=[1.0, 1.5, 2.0])
    ap.add_argument("--table", choices=("off", "simple", "river", *REACH), default="limited", help="the water table, in every run")
    a = ap.parse_args()
    spec = yaml.load((HERE / "switches.yaml").read_text(), Loader=yaml.BaseLoader)
    spec |= {"block": int(spec["block"]), "min_area": float(spec["min_area"]), "patches": int(spec["patches"]),
             "cases": [[w, soil, a.table, "off"] for soil in spec["factors"]["soil"] for w in ("off", "simple")]}
    lib = load("british15+riparian")
    alpha = 1 - np.asarray(lib.arrays(["kdrtol"])["kdrtol"])
    limit = dict(zip(lib.names, alpha.ravel(), strict=True))
    print("growth stops at an index of", ", ".join(f"{t} {limit[t]:.2f}" for t in SHOW))
    for factor in a.factors:
        label = factor if isinstance(factor, str) else f"x{factor:g}"
        for supply, rain in SUPPLY.items():
            g = scaled(spec, a.place, a.stores, alpha, factor)
            ba, *_ = grow(g, lib, YEARS, rain, "individuals", LAST, **LIMITS["yearly"])
            share = g.e.places.area[0, g.h] / g.e.places.area[0, g.h].sum()
            if supply == "always":
                index = np.stack(g.index).reshape(YEARS, len(g.h), len(spec["cases"]), -1)
                for h, k in enumerate(g.h):
                    print(f"\nstorage {label}, {g.e.places.habitats[k]}, {share[h]:.0%} of the trees' ground, {np.ravel(g.e.cap[0, k])[0]:.0f} mm")
                    for c, (_, soil, *_) in list(enumerate(spec["cases"]))[1::2]:
                        x = index[:, h, c]
                        print(f"  {soil:8s} median {np.median(x):.2f}, 5th percentile {np.quantile(x, 0.05):.2f}; years stopped: "
                              + ", ".join(f"{t} {(x <= limit[t]).mean():.0%}" for t in SHOW))
            v = np.tensordot(share, ba[-LAST // 10:].mean(0), (0, 0)).reshape(len(spec["cases"]), SEEDS, spec["patches"], -1).mean(2)
            for c, (_, soil, *_) in list(enumerate(spec["cases"]))[1::2]:
                d = v[c] - v[c - 1]  # the same store in the average year
                t, top = d.sum(-1), np.argsort(-np.abs(d.mean(0)))[:4]
                print(f"storage {label}, seed {supply}, {soil}: {v[c - 1].sum(-1).mean():.1f} m2/ha in the average year, {t.mean():+.1f} +-{t.std(ddof=1) / SEEDS**0.5 * 2.776:.1f} with yearly weather; "
                      + ", ".join(f"{lib.names[i]} {d.mean(0)[i]:+.1f}" for i in top), flush=True)


if __name__ == "__main__":
    main()
