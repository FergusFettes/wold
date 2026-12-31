"""Can a map run take its water by the sun while its peat keeps warmth, and what do the choices of sun_for_fergus.yaml do to it? Three boxes of 10 km, through the calls a map run makes, but for `aged`, whose old climates are not on every machine: here its average of today is made by hand, and says by what it was worked as `aged` does.

WOLD_RAW_PATH set; uv run python experiments/sun_for_fergus.py STORE LINES PEAT_INPUTS PEAT_RUN BOX     (under a minute a box)"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaporation_again import BOXES, COVER, RUN, SETTLE, both  # noqa: E402

from wold.exchange import Dealt, MapGround  # noqa: E402
from wold.history.grown import Grown  # noqa: E402
from wold.sources import Raw  # noqa: E402

ARMS = {"now": ("warmth", {}), "sun": ("sun", {}), "sun, passes": ("sun", {"passes": 2.0})}


def today(by, pet, ground):
    v = {"tas": ground.fields["tas"], "pr": ground.fields["pr"], "pet": pet[by][ground.squares]}

    def base(year):
        return v

    base.evaporation = by
    return base


def main(store, lines, inputs, run, title):
    raw, (x, y) = Raw.default(download=False), BOXES[title]
    box = (x, y, x + 10000, y + 10000)
    first = MapGround(store, box, rivers=Path(lines))
    grown = Grown.read(Path(inputs), Path(run), *first.squares, start=0, bare=True)
    pet = both(store, raw)
    for name, (by, how) in ARMS.items():
        weather = Dealt(raw, *first.squares, first.fields["dtr"], today(by, pet, first), SETTLE + RUN)
        try:
            MapGround(store, box, rivers=Path(lines), weather=weather, grown=grown, **how)
            peat = "taken"
        except ValueError as no:
            peat = f"refused: {no}"
        g = MapGround(store, box, rivers=Path(lines), shore=True, weather=weather, **how)
        p, names = g.engine.places, np.array(g.engine.places.habitats)
        crowns = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")}
        sums = np.zeros((4, *p.area.shape))
        for q in range(SETTLE + RUN):
            f = g.forcing(range(q, q + 1), slow=False)
            g.accept(q, crowns)
            if q >= SETTLE:
                d = g.levels[-1]
                sums += np.stack([d[..., 5:9].mean(-1), d[..., [11, 0, 1]].mean(-1), f["wetness"][0][g.at], f["aet_pet_tm"][0][g.at]]) / RUN
        bog = np.zeros(p.area.shape, bool) if p.bog is None else np.broadcast_to(np.reshape(p.bog, (len(p.area), -1)), p.area.shape)
        low = names == "floodplain"
        print(f"{title}, {name}: asked {weather.base(0)['pet'].sum(1).mean():.0f} mm a year; pet_form {g.pet_form}; peat grown by warmth {peat}")
        for kind, on in {"mapped bog": bog & ~low, "floodplain": ~bog & low, "slopes and tops": ~bog & ~low & ~np.isin(names, ("riverbank", "water"))}.items():
            a = p.area * on
            if a.sum() >= 1:
                m = (np.nan_to_num(sums) * a).sum((1, 2)) / a.sum()
                print(f"   {kind:16s} {a.sum():5.1f} km2: summer {m[0]:.2f} m, winter {m[1]:.2f}, wet share of the season {m[2]:.3f}, drought index {m[3]:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
