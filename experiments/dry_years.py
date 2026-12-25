"""The share of years too dry for elm by each climate and by the water held (dry_june.yaml), on ground without trees.

uv run python experiments/dry_years.py STORE LINES.npz MODEL[,MODEL ...]     WOLD_RAW_PATH set; some 10 s a model"""

import sys

import numpy as np

from wold.engine.params import VALUE
from wold.exchange import Dealt, MapGround, aged
from wold.sources import Raw

PLACES, HALF, YEARS, AGE = {"chalk": (410_500, 148_500), "midland": (414_500, 272_500)}, 2_500, 460, 9_700
ELM, LIME = 0.84, 0.67


def index(store, lines, box, start, model):
    raw, bare = Raw.default(download=False), MapGround(store, box)
    then = aged(store, box, bare.at, start, model=model)(0)
    g = MapGround(store, box, 20, Dealt(raw, *bare.squares, bare.fields["dtr"], lambda year: then, YEARS, 1), rivers=lines)
    f = np.concatenate([g.forcing(range(y, y + 20))["aet_pet_tm"][:, *g.at] for y in range(0, YEARS, 20)])
    return f[:, np.arange(len(g.at[0])), g.share[g.at][:, 1:].argmax(-1) + 1]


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
    main(*sys.argv[1:])
