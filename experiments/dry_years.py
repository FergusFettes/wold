"""The share of years too dry for elm by each climate and by the water held (dry_june.yaml), on ground without trees.

uv run python experiments/dry_years.py STORE LINES.npz MODEL[,MODEL ...]     WOLD_RAW_PATH set; some 10 s a model"""

import sys

import numpy as np

from wold.engine.params import VALUE
from wold.exchange import Dealt, MapGround, aged
from wold.sources import Raw

PLACES, HALF, YEARS, AGE = {"chalk": (410_500, 148_500), "midland": (414_500, 272_500)}, 2_500, 460, 9_700
ELM, LIME = 0.84, 0.67


def ground(store, lines, box, start, model, evaporation="warmth", **how):
    raw, bare = Raw.default(download=False), MapGround(store, box)
    then = aged(store, box, bare.at, start, model=model, evaporation=evaporation)(0)
    g = MapGround(store, box, 20, Dealt(raw, *bare.squares, bare.fields["dtr"], lambda year: then, YEARS, 1), rivers=lines, **how)
    return g


def index(*a, **how):
    g = ground(*a, **how)
    f = np.concatenate([g.forcing(range(y, y + 20))["aet_pet_tm"][:, *g.at] for y in range(0, YEARS, 20)])
    return f[:, np.arange(len(g.at[0])), g.share[g.at][:, 1:].argmax(-1) + 1]


def deep(store, lines, kinds=("alder 0.08", "elm 0.16", "beech, oak, ash, birch 0.25", "hazel, lime 0.33", "pine 0.37")):
    """Today's years too dry for each kind on chalk with the soil's water alone and with the rock's (deep_store.yaml), and what leaves the ground."""
    x, y = PLACES["chalk"]
    box = (x - HALF, y - HALF, x + HALF, y + HALF)
    for start, model, name in ((0, "hadcm3", "today"), (AGE, "hadcm3", "9,700 BP, usual air"), (AGE, "hadcm3_fine", "9,700 BP, finer air")):
        for on in (False, True):
            g = ground(store, lines, box, start, model, deep=on)
            f = np.concatenate([g.forcing(range(q, q + 20))["aet_pet_tm"][:, *g.at] for q in range(0, YEARS, 20)])
            i = f[:, np.arange(len(g.at[0])), g.share[g.at][:, 1:].argmax(-1) + 1]
            chalk = (g.engine._free > 0).any(-1)
            books = g.engine.books[0] / YEARS
            say = ", ".join(f"{k} {(i[:, chalk] < 1 - float(k.split()[-1])).mean():.2f}" for k in kinds)
            print(f"{name:20s} {'rock and soil' if on else 'soil alone   '} on {chalk.sum()} squares of {len(chalk)}: " if on else f"{name:20s} soil alone    : ", say if on else ", ".join(f"{k} {(i < 1 - float(k.split()[-1])).mean():.2f}" for k in kinds), f"; mean index {i.mean():.2f}; rain {books[:, 0].mean():.0f}, leaves the ground {books[:, 3].mean():.0f} mm a year", flush=True)


def main(store, lines, models):
    held = VALUE["awc_mm_m"]
    for name, (x, y) in PLACES.items():
        box = (x - HALF, y - HALF, x + HALF, y + HALF)
        for model in ("today", *models.split(",")):
            say = []
            for more in (1, 1.5, 2):
                VALUE["awc_mm_m"] = held * more
                i = index(store, lines, box, 0 if model == "today" else AGE, "hadcm3" if model == "today" else model)
                say.append(f"held x {more}: nil for elm {(i < ELM).mean():.2f}, lime {(i < LIME).mean():.2f}")
            VALUE["awc_mm_m"] = held
            print(f"{name:8s} {model:18s}", "; ".join(say), flush=True)


if __name__ == "__main__":
    deep(*sys.argv[1:3]) if sys.argv[3] == "deep" else main(*sys.argv[1:])
