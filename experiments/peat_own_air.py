"""Water by the sun beside grown peat that keeps warmth (peat_own_air.yaml): how large the seam is where bog and other ground lie side by side.

WOLD_RAW_PATH set; uv run python experiments/peat_own_air.py STORE LINES PEAT_INPUTS PEAT_RUN BOX     # Rannoch or Lakes, 10 km, some twenty seconds"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaporation_again import BOXES, COVER, RUN, SETTLE, both  # noqa: E402

from wold.engine.core import FLUXES  # noqa: E402
from wold.exchange import Dealt, MapGround  # noqa: E402
from wold.history.grown import Grown  # noqa: E402
from wold.sources import Raw  # noqa: E402

ARMS = {"all by warmth": ("warmth", None, None), "sun, peat its own": ("sun", None, "own"), "all by the sun, same peat": ("sun", "sun", None)}


def today(pet, ground, by):
    v = {k: ground.fields[k] for k in ("tas", "pr")} | {"pet": pet[by][ground.squares], "pet_peat": pet["warmth"][ground.squares]}

    def base(year):
        return v

    base.evaporation, base.peat_evaporation = by, "warmth"
    return base


def main(store, lines, inputs, run, title):
    raw, (x, y) = Raw.default(download=False), BOXES[title]
    box = (x, y, x + 10000, y + 10000)
    first = MapGround(store, box, rivers=Path(lines))
    grown, pet = Grown.read(Path(inputs), Path(run), *first.squares, start=0, bare=True), both(store, raw)
    asked = {k: v[first.squares].sum(1) for k, v in pet.items()}
    for name, (by, says, keeps) in ARMS.items():
        weather = Dealt(raw, *first.squares, first.fields["dtr"], today(pet, first, by), SETTLE + RUN)
        g = MapGround(store, box, rivers=Path(lines), weather=weather, grown=replace(grown, evaporation=says), peat_evaporation=keeps, yearly_level=True)
        crowns = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")}
        level, books = 0.0, {}
        for q in range(SETTLE + RUN):
            if q == SETTLE:
                books = {n: e.books[0].copy() for n, e in g._engines()}
            f = g.forcing(range(q, q + 1), slow=False)
            g.accept(q, crowns)
            if q >= SETTLE:
                level = level + f["water_depth"][0][g.at][..., 5:9].mean(-1) / RUN
        flux = {n: (e.books[0] - books[n]) / RUN for n, e in g._engines()}
        lost = {n: v[:, [FLUXES.index("intercepted"), FLUXES.index("evaporated")]].sum(1) for n, v in flux.items()}
        shed = {n: v[:, FLUXES.index("stream")] for n, v in flux.items()}
        off = max(np.abs(e.residual()).max() for _, e in g._engines())
        area, low = g.areas if g.parted else g.engine.places.area, np.array(g.engine.places.habitats) == "floodplain"
        on = g.bogs[g.wet[g.bogs]]
        here = g.wet[g.bogs]
        if name == "all by warmth":
            print(f"{title}: {len(area)} squares, bog on {len(on)}; asked on them {asked['warmth'][on].mean():.0f} mm a year by warmth, {asked['sun'][on].mean():.0f} by the sun; books out by at most {off:.0e} mm")
        mean = lambda v, a: (np.nan_to_num(v) * a).sum() / a.sum() if a.sum() else np.nan  # noqa: E731
        bog = g.under_bog if not g.parted else np.r_[np.zeros(len(g.under_bog), bool), True]
        plain, dry = np.r_[low, False] if g.parted else low, ~g.wet
        slopes = np.r_[g.under_bog, False] if g.parted else g.under_bog
        print(f"  {name}: in bog squares, bog loses {lost['mire'][here].mean():.0f} mm a year to the air and sheds {shed['mire'][here].mean():.0f}; the ground worked under it loses {lost['water'][on].mean():.0f}, and gives the table and the stream {shed['water'][on].mean():.0f}")
        print(f"     summer level, m: bog {mean(level[on], area[on] * bog):.3f}, floodplain beside it {mean(level[on], area[on] * plain):.3f}; slopes of squares without bog {mean(level[dry], area[dry] * slopes):.3f}, their floodplain {mean(level[dry], area[dry] * plain):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
