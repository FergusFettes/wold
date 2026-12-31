"""What moves when wold has one evaporation, by the sun: counts over the national store (experiments/one_evaporation.yaml).

uv run python experiments/one_evaporation.py moves STORE IN.npz      IN: what `wold peat prepare` and `sea` wrote"""

import sys

import numpy as np

from wold import fetch, habitat
from wold.engine.site import hill_peat
from wold.grid import YEAR_DAYS
from wold.history.guard import BRITAIN
from wold.sources.ground import SUPERFICIAL, transmissivity


def moves(store: str, path: str) -> None:
    z, f = np.load(path), fetch(BRITAIN, "open", store).fields
    r, c = z["at"].T
    pr, by = z["k_pr"].astype(float), {"warmth": z["k_pet"].astype(float), "sun": z["k_sun"].astype(float)}
    year, a, b = pr.sum(1), by["warmth"].sum(1), by["sun"].sum(1)
    print(f"{len(r):,} squares; asked by the sun less by warmth, mm a year: {np.percentile(b - a, [10, 50, 90]).round()}; same to the bit (no grid of sun or wind) {np.mean((by['sun'] == by['warmth']).all(1)):.1%}")
    kinds = {k: np.nan_to_num(f[k][r, c]).astype(int) for k in ("bedrock_class", "superficial_class")}
    peat = kinds["superficial_class"] == SUPERFICIAL.index("peat")
    bog = {k: peat & (year > v.sum(1)) for k, v in by.items()}
    print(f"mapped peat {peat.sum():,}; bog {[int(v.sum()) for v in bog.values()]}; fen turned bog {int((bog['sun'] & ~bog['warmth']).sum())}, bog turned fen {int((bog['warmth'] & ~bog['sun']).sum())}")
    slope = f["slope"][r, c].astype(float)
    print("hill peat by `peat_rule='hill'`, share of all land:", [round(float(np.mean(hill_peat(year - v.sum(1), slope))), 4) for v in by.values()])
    carry = transmissivity(kinds) * z["p_slope"][:, 0] / (2 * z["p_to_channel"])
    tight = {k: carry < (year - v.sum(1)) / YEAR_DAYS / 1000 for k, v in by.items()}
    print(f"tight ground under grown peat: {[round(float(v.mean()), 4) for v in tight.values()]}; the file's own {z['p_tight'].mean():.4f}, the same as by warmth on {np.mean(z['p_tight'][:, 0] == tight['warmth']):.2%} of squares, by the sun on {np.mean(z['p_tight'][:, 0] == tight['sun']):.2%}")
    q = {k: habitat.runoff(pr, v) for k, v in by.items()}
    more = q["sun"] / q["warmth"]
    print(f"yearly runoff in the store's streams, sun over warmth: {np.percentile(more, [5, 25, 50, 75, 95]).round(3)}; width goes as its root {np.percentile(np.sqrt(more), [5, 50, 95]).round(3)}")
    for name, on in (("rain under 700 mm", year < 700), ("700 to 1,500", (year >= 700) & (year < 1500)), ("over 1,500", year >= 1500)):
        print(f"  {name}: {on.sum():,} squares, asked {np.median((b - a)[on]):+.0f} mm, runoff {np.median(more[on]):.3f}")


if __name__ == "__main__":
    {"moves": moves}[sys.argv[1]](*sys.argv[2:])
