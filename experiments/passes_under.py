"""Slopes feed the ground below, less what passes under it: how wet England is then, and two floodplains (passes_under.yaml). Needs wold at c9747c8, for `Places.under`.

uv run python experiments/passes_under.py sites
uv run python experiments/passes_under.py nation CELLS.npz OUT.npz      CELLS by downhill_nation.py gather; score OUT by downhill_nation.py score"""

import sys
from dataclasses import replace

import numpy as np
from downhill_nation import LEAK, SUMMER, TILL_M, WAY_M, WINTER, YEARS
from downhill_sites import SITES
from downhill_sites import SUMMER as DRY_MONTHS

from wold import hub
from wold.engine import Engine
from wold.engine.site import _places, read
from wold.history.start import to_channel
from wold.sources.ground import DRIFT_UNITS, flows
from wold.store import load_manifest


def carried(p, g, way, level: str) -> np.ndarray:
    """What the ground under each kind of land carries on, mm a day over the place, (places, habitats): Darcy's law through rock and drift. A hillside is twice `way`
    long, the mean distance to a stream. Under a slope the water's fall is the slope's own; under the floodplain, from the foot of its soil to the river over its width."""
    drift, rock, _ = flows(*(np.nan_to_num(np.asarray(g[k], float)).astype(int) for k in ("rock_unit", "drift_unit")), level)
    t, long = (drift + rock)[:, None], 2 * np.asarray(way, float)[:, None]
    fall = np.broadcast_to(np.tan(np.radians(np.nan_to_num(np.asarray(g["slope"], float))))[:, None] if p.slope is None else p.slope, p.area.shape)
    plain = np.maximum(p.height - p.soil_depth, 0) / np.maximum(p.area * long, 1.0)
    return 1000 * t * np.where(np.array(p.habitats) == "floodplain", plain, fall) / long


def depth(p, g, years, **how) -> np.ndarray:
    e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", **how)
    for _ in range(years):
        y = e.year({k: np.asarray(g[k], float)[None] for k in ("tas", "pr", "pet")})["water_depth"][0]
    assert np.abs(e.residual()).max() < 1e-5
    return y


def tight(p, g):
    till = np.isin(np.nan_to_num(np.asarray(g["drift_unit"], float)).astype(int), [DRIFT_UNITS.index(u) for u in ("till", "clayey_till", "other_diamicton")])
    dry = ~np.isin(p.habitats, ("water", "riverbank", "floodplain")) & till[:, None]
    return replace(p, perch=np.where(dry, TILL_M, 0.0), perch_leak=np.where(dry, LEAK, 0.0))


def arms(p, g, way):
    yield "as it is", p, {}
    yield "all comes up", p, {"downhill": True}
    for level in ("low", "middle"):
        yield f"passes under, {level}", replace(p, under=carried(p, g, way, level)), {"downhill": True}
    yield "passes under, middle, till holds", replace(tight(p, g), under=carried(p, g, way, "middle")), {"downhill": True}


def sites() -> None:
    d = hub.data()
    for name in ("Hunworth", "Boxford"):
        xy, kind, seen = SITES[name]
        p, g = read([d.store], [(name, *xy)])
        way = to_channel(str(d.rivers), np.array([[1230 - 1 - xy[1] // 1000, xy[0] // 1000]]))
        p, h = replace(p, to_channel=way), p.habitats.index(kind)
        print(f"{name}: {g['rock'][0]}, {way[0]:.0f} m to a stream, plain {p.height[0, h]:.2f} m over it with {p.soil_depth[0, h]:.1f} m of soil; seen {seen}")
        for title, q, how in arms(p, g, way):
            y = depth(q, g, YEARS, **how)[0, h]
            can = "" if q.under is None else f"   can carry {q.under[0, h]:.2f} mm a day under the plain, {q.under[0, p.habitats.index('lower_slope')]:.2f} under the lower slope"
            print(f"  {title:34} {y[DRY_MONTHS].mean():.2f} {y[WINTER].mean():.2f}{can}")


def nation(cells: str, to: str) -> None:
    d = hub.data()
    with np.load(cells) as z:
        at, f = z["at"], {k[2:]: z[k] for k in z.files if k != "at"}
    m = load_manifest(d.store, "open")
    p, g = _places((("wold-gb", f"{r}_{c}", m, {k: v[i] for k, v in f.items()}) for i, (r, c) in enumerate(at)), "named", "mapped")
    way = to_channel(str(d.rivers), at)
    way = np.where(np.nan_to_num(way) > 0, way, WAY_M)
    p = replace(p, to_channel=way)
    out = {"at": at, "share": np.where([c["treeless"] for c in g["classes"]], 0, g["site_fraction[class]"]) * 100, "high": p.height, "peat": np.array([c == "peat" for c in g["cover"]]), "habitats": np.array(p.habitats), "rock": np.array(g["rock"])}
    for name, q, how in arms(p, g, way):
        y = depth(q, g, YEARS, **how)
        out[f"summer {name}"], out[f"winter {name}"] = y[..., SUMMER].mean(-1).astype("f4"), y[..., WINTER].mean(-1).astype("f4")
    np.savez_compressed(to, **out)


if __name__ == "__main__":
    {"sites": sites, "nation": nation}[sys.argv[1]](*sys.argv[2:])
