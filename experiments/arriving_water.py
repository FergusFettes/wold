"""How much water could reach a floodplain's soil in summer from floods, from uphill and from the river (arriving_water.yaml).

uv run python experiments/arriving_water.py STORE     about a minute"""

import math
import sys

import numpy as np
from grass_water import PLACES, SEASON

from wold.engine import Engine
from wold.engine.params import TEXTURES
from wold.engine.site import read, read_cells
from wold.engine.water import rise_max
from wold.store import fetch

FLOOD_DAYS, IN_SUMMER = 2.2, 0.11  # floods.yaml, gauges
GRAVEL = 5.0, (50.0, 500.0)  # m thick, as at Oxford (BGS); conductivity, m a day: prior, a wide bracket
DRAWN_M, SUMMER = 1.0, 183


def main(store: str) -> None:
    f = fetch((0, 0, 660_000, 1_230_000), root=store).fields
    names = read([store], [("x", *PLACES["Trent"])])[0].habitats
    j = names.index("floodplain")
    rows, cols = np.nonzero(np.nan_to_num(f["site_fraction[class]"][..., j]) >= 0.1)
    k = np.random.default_rng(190).choice(len(rows), 150, replace=False)
    five = read([store] * len(PLACES), [(n, *v) for n, v in PLACES.items()])
    some = read_cells(store, (0, 0, 660_000, 1_230_000), rows[k], cols[k])
    for title, (p, c) in (("five wide plains", five), ("150 squares", some)):
        e = Engine(p, ["detailed"], ["simple"], ["on"], bog=False)
        e.accept(np.zeros(e.seen.shape))
        year = {q: np.asarray(c[q])[None] for q in ("tas", "pr", "pet")}
        for _ in range(12):
            out = e.year(year, keep=True)
        m = {q: v[0] for q, v in out["months"].items()}  # (places, habitats, 12); stores at the month's end
        on, a = p.area[:, j] > 0, np.maximum(p.area[:, j], 1e-9)
        over = lambda v: v[..., SEASON].sum(-1)  # noqa: E731
        fall = lambda v: v[..., SEASON.start - 1] - v[..., SEASON.stop - 1]  # noqa: E731
        want, rain = over(year["pet"][0]), over(year["pr"][0])
        held = m["held"][:, j]
        drank, soil = over(m["evap"][:, j]), fall(m["soil"][:, j] + m["subsoil"][:, j])
        table = over(np.where(held <= 0, m["risen"][:, j], 0.0))
        full = held.max(-1)[:, None] - held + (m["soil"] + m["subsoil"])[:, j].max(-1)[:, None] - (m["soil"] + m["subsoil"])[:, j]
        flood = FLOOD_DAYS * IN_SUMMER * full[:, SEASON].mean(-1)
        high = np.arange(p.area.shape[1]) != j
        uphill = (over(((m["recharge"] - m["risen"]) * p.area[..., None])[:, high].sum(1)) + fall(m["table"])) / a
        short = np.maximum(want - rain, 1.0)
        half = 1000 * a / 2
        k_silt = np.array([TEXTURES[t[j]][2] for t in p.texture]) / 1000

        def fed(t, short=short, half=half):  # share of the shortfall a river can feed through ground of transmissivity t, m2 a day
            return short * np.minimum(np.sqrt(2 * t * DRAWN_M / (short / 1000 / SUMMER)) / half, 1.0)

        low = np.maximum(p.height[:, j] - p.soil_depth[:, j], 0.0)
        rise = np.array([min(rise_max(d, TEXTURES[t[j]][2], TEXTURES[t[j]][1], TEXTURES[t[j]][0]) if d > 0 else math.inf, 99.0) for d, t in zip(low, p.texture, strict=True)])
        parts = {
            "floodplain share": a, "wanted over rain, mm": want - rain, "drank, mm": drank, "from soil": soil, "from held water": fall(held), "from the table": table,
            "water depth April to September, m": out["water_depth"][0, :, j][:, SEASON].mean(-1), "and October to March": np.delete(out["water_depth"][0, :, j], np.r_[SEASON], -1).mean(-1),
            "FLOODS at most": flood, "UPHILL at most": uphill, "RIVER by silt": fed(k_silt * p.soil_depth[:, j]), "RIVER by poor gravel": fed(GRAVEL[0] * GRAVEL[1][0]),
            "RIVER by good gravel": fed(GRAVEL[0] * GRAVEL[1][1]), "ground over river, m": p.height[:, j], "rise from river level, mm a day": rise,
        }
        print(f"\n{title}" + (f": {' '.join(np.array(p.names)[on])}" if len(a) < 9 else ": tenth, quarter, middle, three quarters, nine tenths"))
        for name, v in parts.items():
            print(f"  {name:38s}", np.round(v[on] if len(a) < 9 else np.nanpercentile(v[on], (10, 25, 50, 75, 90)), 2))


if __name__ == "__main__":
    main(sys.argv[1])
