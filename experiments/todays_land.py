"""How much water do rivers under wild wood carry, beside the river map's formula, which knows no cover? The 1,000 squares of check 3.17 (experiments/todays_land.yaml). Nothing here is scored.

uv run python experiments/todays_land.py     # WOLD_RAW_PATH and WOLD_GB_STORE set"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
import two_years as ty  # noqa: E402
from engine_rivers import sent  # noqa: E402

ARMS = {  # soil, cover, canopy, crowns told; None: `accept` is never called
    "grass": ("detailed", "grass", "off", None),
    "wood, crowns 0.9": ("detailed", "forest", "on", 0.9),
    "half open, crowns 0.45": ("detailed", "forest", "on", 0.45),
    "THE TRAP: wood, no crowns told": ("detailed", "forest", "on", None),
    "trees' soil, crowns 0.9": ("simple", "forest", "on", 0.9),
    "trees' soil, no crowns": ("simple", "forest", "on", 0.0),
}


def one(name) -> tuple:
    """Rain, the formula's year and the arm's, mm by square; the arm's by month; and the rain its leaves caught."""
    import numba as nb

    from wold import habitat
    from wold.engine import Engine
    from wold.engine.core import FLUXES

    nb.set_num_threads(1)
    soil, cover, canopy, crowns = ARMS[name]
    air, years, p = ty.dealt()
    e = Engine(p, [soil], ["simple"], [canopy], cover=cover)
    if crowns is not None and canopy != "off":
        e.accept(np.full(e.seen.shape, crowns))
    q = sent(e, air, years)
    if crowns is not None and not np.allclose(e.seen, crowns):
        raise ValueError("the crowns were lost on the way")
    caught = e.month(*(v[None, :, 0] for v in air))["interception"][0] if "interception" in FLUXES else None
    return air[1].sum(1), habitat.runoff(*air[1:]), q, float(e.seen.mean()), None if caught is None else float((caught * p.area).sum(1).mean())


def main() -> None:
    with ProcessPoolExecutor(3) as ex:
        got = dict(zip(ARMS, ex.map(one, ARMS), strict=True))
    rain, whole = got["grass"][:2]
    print("crowns the engine held, and rain caught in the last January, mm:", {k: (round(v[3], 2), v[4] and round(v[4], 1)) for k, v in got.items()})
    for b, (lo, hi, _) in ty.MOST.items():
        s = (rain >= lo) & (rain < hi)
        f, g = whole[s].mean(), got["grass"][2].sum(1)[s].mean()
        print(f"{b}, {s.sum()} squares, rain {rain[s].mean():.0f}, the formula {f:.0f}")
        for k, v in got.items():
            y, m = v[2].sum(1)[s], v[2][s].mean(0)
            print(f"  {k:32s}{y.mean():5.0f} mm, {y.mean() / f:.2f} of the formula, {y.mean() / g:.2f} of grass, {y.mean() - g:+5.0f}; the formula so lowered {f + y.mean() - g:5.0f}, or by share {f * y.mean() / g:5.0f}; winter {m[[11, 0, 1]].sum():.0f}, summer {m[5:8].sum():.0f}; squares that send nothing or take {np.mean(y <= 0):.0%}")


if __name__ == "__main__":
    main()
