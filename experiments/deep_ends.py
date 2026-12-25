"""Years too dry for each kind under closed crowns, by what lies under the soil and at both ends of what was measured (deep_store.yaml).

uv run python experiments/deep_ends.py STORE LINES.npz PLACE[,PLACE ...] [WHEN[,WHEN] [warmth | sun [END[,END]]]]     a place is name:easting:northing; WOLD_RAW_PATH set; half a minute a place"""

import sys

import numpy as np
from dry_years import AGE, ground

KINDS = {"alder": 0.08, "elm": 0.16, "beech, oak, ash, birch": 0.25, "hazel, lime": 0.33, "pine": 0.37}
HALF, YEARS, CROWNS = 2_500, 460, 0.8


def main(store, lines, places, whens="0,1,2", by="warmth", ends="alone,low,high"):
    for name, x, y in (p.split(":") for p in places.split(",")):
        x, y = float(x), float(y)
        box = (x - HALF, y - HALF, x + HALF, y + HALF)
        for start, model, when in [((0, "hadcm3", "today"), (AGE, "hadcm3", "9,700 BP usual"), (AGE, "hadcm3_fine", "9,700 BP finer"))[int(w)] for w in whens.split(",")]:
            for deep in (e if e != "alone" else False for e in ends.split(",")):
                g = ground(store, lines, box, start, model, by, deep=deep)
                shade = {"crown_cover": np.full(g.share.shape, CROWNS)}
                g.engine.accept(np.full(g.engine.seen.shape, CROWNS))
                out = []
                for k in range(0, YEARS, 20):
                    out.append(g.forcing(range(k, k + 20))["aet_pet_tm"][:, *g.at])
                    g.accept(k + 19, shade)
                i = np.concatenate(out)[:, np.arange(len(g.at[0])), g.share[g.at][:, 1:].argmax(-1) + 1]
                on = (g.engine._free > 0).any(-1)
                print(f"{name:8s} {when:15s} {str(deep or 'soil alone'):10s} {on.sum():2d} of {len(on)} squares moved;", ", ".join(f"{k} {(i < 1 - v).mean():.2f}" for k, v in KINDS.items()), f"; index {i.mean():.2f}; leaves {g.engine.books[0, :, 3].mean() / YEARS:.0f} mm", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
