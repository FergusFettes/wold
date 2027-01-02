"""Gravel water under river ground beside dip wells in English mineral soil, 1963 to 1973, build half only (plain_days.yaml, issue #4). The ground and the count of days are wet_days.py's.

WOLD_RAW_PATH set to a folder with OS Terrain 50. The wells' file is in copyright: nothing printed here is a single place's value.
uv run python experiments/plain_days.py ground WELLS STORE LINES SUN.npz     the places and each arm's own days; the wells' days are dropped as the file is read
uv run python experiments/plain_days.py score WELLS STORE LINES SUN.npz      beside the wells
uv run python experiments/plain_days.py tubes STORE LINES SUN.npz RIPARIAN_ZIP        plain_river.py's five floodplains, `HUNG`, on open weather
uv run python experiments/plain_days.py hunworth STORE LINES SUN.npz                  its meadow, the same"""

import sys
import warnings
from dataclasses import replace

import numpy as np
import wet_days
from pan_nation_inputs import MIDDLES, region, series
from plain_river import Arm, Rivers, built, forced, heads, opens
from wet_days import FIRST, GROUND_WATER, LAST, count, daily

SILT_M = 2.0  # plain_sourced.py's
SHARE = 0.65  # of plains with gravel, gravel_map.yaml and plain_sourced.yaml
WINTER_DAYS = 121  # December to March. A plain whose winter water is within 0.5 m in the mean, plain_gate.py's `wet`, has water within 0.7 m for about half of it at least, if its depth is not much skewed
ARMS = {"shut, as now": Arm(), "gravel, river's level": Arm(gravel="all", served=True)} | {f"gravel, mound {t}": Arm(gravel="all", mound=float(t), served=True) for t in (60, 300, 1500)} | {f"by {w}, {t}": Arm(gravel="all", mound=float(t), served=True, hung=w) for w in ("bank", "height") for t in (60, 300, 1500)} | {f"map, {w}, {t}": Arm(gravel="map", mound=float(t), served=True, hung=w) for w, t in (*(("bankfull", t) for t in (30, 60, 90, 150, 300)), ("bank", 60))}


def regional(x, y, dtr):
    """`wet_days.years_at` from the Met Office's nine regions, which are open, where its 5 km grid is not on the machine. Damp is the dew at the day's lowest warmth and wind is 4 m/s: only shares of the usual year are used."""
    from pyproj import Transformer

    from wold.sources.climate import DAYS, penman_monteith, steam

    at, names = region(x, y), list(MIDDLES)
    v = {}
    for name in ("Tmean", "Rainfall", "Sunshine"):
        rows = {i: {int(r[0]): r[1:] for r in series(name, names[i])} for i in np.unique(at)}
        v[name] = np.stack([[rows[i][yr] for i in at] for yr in [*range(FIRST, LAST + 1), *range(1981, 2011)]])
    if not all(np.isfinite(a).all() and (a > -50).all() for a in v.values()):
        raise ValueError("a gap in the weather")
    n, lat = LAST - FIRST + 1, Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)[1]
    pet = penman_monteith(v["Tmean"], dtr, v["Sunshine"] / DAYS, steam(v["Tmean"] - dtr / 2), 4.0, lat, np.zeros(len(x)))
    share = lambda a: a[:n] / a[n:].mean(0)  # noqa: E731
    return {"tas": v["Tmean"][:n] - v["Tmean"][n:].mean(0), "pr": share(v["Rainfall"]), "pet": share(pet)}


class Plains(wet_days.Side):
    def __init__(self, rows, store, lines, sun):
        wet_days.years_at = regional
        super().__init__(rows, store, store, lines, evaporation="warmth")
        x, y = np.array(self.at).T
        self.r, self.c = (1229 - y // 1000).astype(int), (x // 1000).astype(int)
        with np.load(sun) as q:  # evaporation by the sun, from open files (pan_nation_inputs.py)
            where = {(int(a), int(b)): i for i, (a, b) in enumerate(q["at"])}
            self.g["pet"] = q["k_sun"][[where[k] for k in zip(self.r.tolist(), self.c.tolist(), strict=True)]].astype(float)
        self.net = Rivers(store, lines)

    def plain(self, arm: Arm):
        """(places, July years from FIRST, lines): days on the floodplain of each place's square, and the winter and summer depth of the gravel's water."""
        p, g, h = self.p, self.g, self.p.habitats.index("floodplain")
        area = p.area.copy()
        area[:, h] = np.maximum(area[:, h], 0.01)
        deep = p.soil_depth.copy()
        if arm.gravel != "none":
            deep[opens(g) | (arm.gravel == "all"), h] = SILT_M
        p = replace(p, area=area, soil_depth=deep)
        mean = {k: np.asarray(g[k], float) for k in ("tas", "pr", "pet")}
        n = LAST - FIRST + 1
        usual = [{k: v[None] for k, v in mean.items()}] * 10
        own = [{"tas": (mean["tas"] + self.weather["tas"][y])[None]} | {k: (mean[k] * self.weather[k][y])[None] for k in ("pr", "pet")} for y in range(n)]
        years = usual + own
        scale = np.stack([c["pr"][0].sum(-1) for c in years]) / mean["pr"].sum(-1)
        d, river = heads(arm, self.net, self.r, self.c, p, g, years, "detailed", scale)
        e = built(arm, p, opens(g), river, "detailed")
        ends = {k: [] for k in ("held", "table")}
        for y, c in enumerate(years):
            if y == len(usual):
                ends = {k: [e.state[k].copy()] for k in ends}
            out = e.year(forced(arm, c, d[y]), keep=True)["months"]
            if y >= len(usual):
                for k in ends:
                    ends[k] += list(np.moveaxis(out[k], -1, 0))
        if np.abs(e.residual()).max() > 1e-7:
            raise ValueError("the books do not balance")
        held = daily(np.moveaxis(np.stack(ends["held"]), 0, -1)[0][:, h])
        if (e._base[:, h] <= 0).any():
            raise ValueError("a plain with no floor")
        z = e._base[:, h][:, None] - held / (1000 * e._held_yield[:, h][:, None])
        return count(z[:, 180:-180].reshape(len(z), n - 1, -1)), d[len(usual) :] if arm.gravel != "none" else None


def tell(v):
    return " ".join(f"{a:4.0f}" for a in v)


def main(what, wells, *paths):
    rows = [r for r in wet_days.wells(wells, what == "score") if r["land_use"] != "wood" and r["kind"] != "wood" and r["remark"] != "Drained?"]
    s = Plains(rows, *paths)
    on = s.land == "floodplain"
    at = np.array([s.at.index(r["place"]) for r in rows])
    drained, kind = np.array([r["remark"] != "" for r in rows]), np.array([r["kind"] for r in rows])
    below = kind == GROUND_WATER
    sets = {"river ground, no drain seen": on[at] & ~drained, "of these, soils fed from below": on[at] & ~drained & below, "river ground, drained": on[at] & drained, "of those, soils fed from below": on[at] & drained & below,
            "all river ground": on[at]}
    open_ = opens(s.g)
    for name, q in (("no drain seen", on[at] & ~drained), ("drained", on[at] & drained)):
        here = np.unique(at[q])
        print(f"river ground, {name}: open rock or cover mapped at {open_[here].sum()} of {len(here)} places")
    got = {k: s.plain(a) for k, a in ARMS.items()}
    told = {k: s.of(rows, v[0]) for k, v in got.items()}
    for name, arm in (("mix", "gravel, mound 300"), ("mix by bank", "by bank, 300"), ("mix by height", "by height, 300")):
        told[f"{name}, {SHARE} at 300"] = SHARE * told[arm] + (1 - SHARE) * told["shut, as now"]
    for k, (_, d) in got.items():
        if d is not None:
            print(f"{k}: gravel's water under the plain, middle place, December to March {np.median(d[:, on][..., [11, 0, 1, 2]]):.2f} m, June to September {np.median(d[:, on][..., [5, 6, 7, 8]]):.2f}")
    seen = np.array([[float(r["days_within_40cm"]), float(r["days_within_70cm"])] for r in rows]) if what == "score" else None
    for name, q in sets.items():
        here = np.unique(at[q])
        print(f"\n{name}: {q.sum()} site-years, {len(here)} places, {len(np.unique(s.square[here]))} squares of 20 km")
        if len(here) < 5:
            print("  too few to tell")
            continue
        mean = lambda v, q=q, here=here: np.stack([v[q & (at == i)].mean(0) for i in here])  # noqa: E731
        say = {k: mean(v) for k, v in told.items()}
        if seen is None:
            for k, v in say.items():
                print(f"  {k:24s} middle days within 40 | 70 cm {tell(np.median(v, 0))}   never wet within 70: {np.mean(v[:, 1] < 1):.0%}")
            continue
        real, square = mean(seen), s.square[here]
        say = {"one number, other squares": wet_days.guess(real, square)} | say
        blocks = [np.flatnonzero(square == b) for b in np.unique(square)]
        rng = np.random.default_rng(0)
        again = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]) for _ in range(1000)]
        base = np.abs(say["shut, as now"] - real)
        print(f"  measured, middle {tell(np.median(real, 0))}, mean {tell(real.mean(0))}; {np.sum(real[:, 1] >= WINTER_DAYS / 2)} places with water within 70 cm for {WINTER_DAYS / 2:.0f} days a year or more")
        for k, v in say.items():
            miss = np.abs(v - real)
            less = miss - base
            span = [np.quantile([less[a, j].mean() for a in again], [0.05, 0.95]) for j in (0, 1)]
            print(f"  {k:26s} middle {tell(np.median(v, 0))}  mean miss {tell(miss.mean(0))}  lean {tell((v - real).mean(0))}  less shut's {less[:, 0].mean():+.0f} ({span[0][0]:+.0f} to {span[0][1]:+.0f}) | {less[:, 1].mean():+.0f} ({span[1][0]:+.0f} to {span[1][1]:+.0f})  right {np.mean(miss[:, 0] <= 45):.0%} {np.mean(miss[:, 1] <= 45):.0%}")


def spent(what, store, lines, sun, *more):
    """plain_river.py's tubes and meadow where the Met Office's grids are not on the machine: evaporation by the sun from SUN.npz, and Hunworth's rain by year and month from the region's series."""
    import plain_river

    from wold.engine import site
    from wold.sources import climate, records

    with np.load(sun) as q:
        pet = {(int(a), int(b)): v.astype(float) for (a, b), v in zip(q["at"], q["k_sun"], strict=True)}
    square = lambda x, y: pet[int((1_230_000 - y) // 1000), int(x // 1000)]  # noqa: E731
    read = site.read

    def by_sun(stores, points, **options):
        p, g = read(stores, points, evaporation="warmth", **options)
        return p, g | {"pet": np.stack([square(x, y) for _, x, y in points])}

    def rain(raw, x, y):
        rows = series("Rainfall", list(MIDDLES)[int(region(x, y)[0])])
        rows = rows[(rows[:, 1:] >= 0).all(1)]
        return {"years": rows[:, 0].astype(int), "pr": rows[:, 1:]}

    site.read, records.haduk_rain = by_sun, rain
    climate.sunny = lambda raw, grid, elevation: square(grid.xmin + 1, grid.ymin + 1)[None, None]
    getattr(plain_river, what)(store, lines, *more, "HUNG")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"ground": main, "score": main, "tubes": spent, "hunworth": spent}[sys.argv[1]](*sys.argv[1:])
