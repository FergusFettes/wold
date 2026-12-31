"""May a plant drink in full from soil its roots hardly reach? (deep_draw.yaml)

uv run python experiments/deep_draw.py often STORE COVER ROOTS    # how often the top is dry and the layer below is not. COVER is grass or forest, ROOTS as Engine's; WOLD_RAW_PATH set
uv run python experiments/deep_draw.py drought STORE    # grass on five floodplains in the driest years, beside German wet meadows in 2018 (grass_water.yaml)
WOLD_ROOTS="forest cover/1" uv run python experiments/grass_roots.py PART ...    # every score of grass_roots.yaml, two arms at a time"""

import sys
from dataclasses import replace

import numpy as np
from grass_roots import BANDS

from wold.engine import Engine
from wold.engine.params import VALUE

EASY = VALUE["easy_share"]


def ground(store: str, each: int = 150):
    """`each` squares a band of rain, their averages, and how each recorded year departs: as grass_roots.py bands."""
    from wold.engine.site import _places
    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.sources.records import haduk_years
    from wold.store import fetch, load_manifest

    about, f = load_manifest(store, "open"), fetch(BRITAIN, "open", store).fields
    rain, land = f["pr"].sum(-1), np.nansum(f["site_fraction[class]"][..., 1:], -1)
    ok, rng = (land > 0.5) & np.isfinite(rain) & np.isfinite(f["dtr"].sum(-1)) & np.isfinite(f["bedrock_class"]), np.random.default_rng(0)
    at = np.concatenate([(k := np.argwhere(ok & (rain >= a) & (rain < b)))[rng.permutation(len(k))[:each]] for a, b in BANDS])
    p, g = _places(((store, str(n), about, {k: v[r, c] for k, v in f.items()}) for n, (r, c) in enumerate(at)), "named", "mapped")
    where, off = haduk_years(Raw.default(download=False), at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0, g["dtr"].astype(float))

    def year(y):
        c = {"tas": g["tas"] + off["tas"][y][where], "pr": g["pr"] * off["pr"][y][where], "pet": g["pet"] * off["pet"][y][where]}
        return {k: v[None].astype(float) for k, v in c.items()}

    return replace(p, to_channel=np.full(len(at), 275.0)), g["pr"].sum(-1), year, len(off["tas"])


def often(store: str, cover: str, roots: str) -> None:
    p, rain, year, n = ground(store)
    e, rows = Engine(p, ["detailed"], ["simple"], ["off"], cover=cover, roots=roots), []
    land, share = p.area / p.area.sum(-1, keepdims=True), e.top_roots[..., None]
    low = (e.cap - e.cap_top)[..., None]
    for y in [0, 1, 2, *range(n)]:
        m = {k: np.nan_to_num(v[0]) for k, v in e.year(year(y), keep=True)["months"].items() if np.ndim(v) == 4}
        dry, wet = m["soil"] < (1 - EASY) * e.cap_top[..., None], (m["subsoil"] > (1 - EASY) * low) & (low > 0)
        below = m["evap"] - m["risen"] - m["drawn_top"]
        over = np.clip(below - m["want"] * (1 - share), 0, None)
        rows.append([(v * land[..., None]).sum(1) for v in ((dry & wet).astype(float), dry.astype(float), over, m["evap"], m["risen"])])
    v = np.array(rows)[3:]  # year, what, place, month
    print(f"{cover}, roots {roots}: share of the draw from the top layer {np.nansum(e.top_roots * land, 1).mean():.2f}")
    print("rain mm | months April to September with the top under half full and the layer below over it, % | the top under half full, % | drawn from below over its share of roots, mm a year; driest year of ten | of evaporation, mm | risen from the table")
    for a, b in BANDS:
        q = (rain >= a) & (rain < b)
        o = v[:, 2][:, q].sum(-1)
        print(f"{a}-{b} | {v[:, 0][:, q][..., 3:9].mean():.0%} | {v[:, 1][:, q][..., 3:9].mean():.0%} | {o.mean():.0f}; {np.quantile(o, 0.9, axis=0).mean():.0f} | {v[:, 3][:, q].sum(-1).mean():.0f} | {v[:, 4][:, q].sum(-1).mean():.0f}")


def drought(store: str) -> None:
    """April to September: drunk over potential, in all recorded years and the driest tenth, as grass_water.py; and mean depth of water in those."""
    from grass_roots import under
    from grass_water import PLACES, SEASON
    from pyproj import Transformer

    from wold.engine import Record, Weather
    from wold.engine.site import read
    from wold.sources import Raw
    from wold.sources.records import terraclimate

    points, to, raw = [(k, *v) for k, v in PLACES.items()], Transformer.from_crs(27700, 4326, always_xy=True), Raw.default(download=False)
    p, f = read([store] * len(points), points)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    n, j = len(record.years), p.habitats.index("floodplain")
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
    print("measured, wet meadows: 1.1 with water enough, 0.85 and 0.81 in dry 2018 with water at 0.8 to 1.3 m.", *p.names)
    for held in (False, True):
        for arm in ("forest", "cover", "forest/0.5", "cover/0.5", "forest/1", "cover/1", "cover/climb"):
            e, got = under(arm)(p, ["detailed"], ["simple"], ["off"], cover="grass", held_floodplain=held), []
            for y in range(-3, n):
                c = w.year(max(y, 0))
                o = e.year(c, keep=True)
                if y >= 0:
                    want = c["pet"][0][:, SEASON].sum(-1)
                    got.append((o["months"]["evap"][0, :, j][..., SEASON].sum(-1) / want, o["water_depth"][0, :, j][..., SEASON].mean(-1), want - c["pr"][0][:, SEASON].sum(-1)))
            v = np.array(got)
            dry = np.argsort(v[:, 2].mean(1))[-n // 10 :]
            print(f"  held {held!s:5s} {arm:10s} mean {v[:, 0].mean(0).round(2)}, driest tenth {v[dry, 0].mean(0).round(2)}, water then {v[dry, 1].mean(0).round(2)} m")


if __name__ == "__main__":
    {f.__name__: f for f in (often, drought)}[sys.argv[1]](*sys.argv[2:])
