"""Which water could keep a floodplain from living on its own rain: river stage through silt, through gravel, or floods (plain_river.yaml, issue #4).

uv run python experiments/plain_river.py paper STORE KINDS.npy LANDIS_FOLDER RIVERS.npz     # sums only: where the river stands, and what each way could carry
uv run python experiments/plain_river.py gate STORE KINDS.npy LANDIS_FOLDER RIVERS.npz      # every arm through plain_gate
uv run python experiments/plain_river.py tubes STORE RIVERS.npz RIPARIAN_ZIP                # five floodplains, dry tubes one-sided (WOLD_RAW_PATH set)
uv run python experiments/plain_river.py hunworth STORE RIVERS.npz                          # the meadow, month by month (WOLD_RAW_PATH set)"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numba as nb
import numpy as np
import plain_gate
from open_floor import permeable

from wold import rivers
from wold.engine import Engine, Record, Weather
from wold.engine.core import STEPS
from wold.engine.params import TEXTURES, VALUE
from wold.engine.stream import BARE_CHALK_BANKFULL, bankfull_ratio, lag, under_plain
from wold.sources.ground import bare_chalk
from wold.store import fetch

WINTER, SUMMER = plain_gate.WINTER, [4, 5, 6, 7, 8]


@nb.njit
def _summed(order, down, x):
    for c in order:
        if down[c] >= 0:
            x[down[c]] += x[c]
    return x


class Rivers:
    """The largest river in each square kilometre: its flow by month over its mean, its depth at mean flow, and how far its own water stands under its plain."""

    def __init__(self, store: str, lines: str):
        self.net = n = rivers.Network.load(lines)
        f = fetch(plain_gate.BRITAIN, "open", store).fields
        side = round(1000 / rivers.RES)
        row, col = np.divmod(n.cell, n.shape[1])
        self.row, self.col = row // side, col // side
        own = n.area_km2.astype(float)
        np.subtract.at(own, n.down[n.down >= 0], n.area_km2[n.down >= 0].astype(float))
        order = np.argsort(n.area_km2, kind="stable")
        self.chalk = _summed(order, n.down.astype(np.int64), own * np.nan_to_num(bare_chalk(f)[self.row, self.col].astype(float))) / np.maximum(n.area_km2, 1e-9)
        by = np.lexsort((-n.mean, self.col, self.row))
        first = np.r_[True, (np.diff(self.row[by]) != 0) | (np.diff(self.col[by]) != 0)]
        self.best = np.full(f["pr"].shape[:2], -1)
        self.best[self.row[by][first], self.col[by][first]] = by[first]

    def under(self, rows, cols, width_m, scale=None) -> tuple[np.ndarray, np.ndarray]:
        """Metres from the plain down to the ground water in gravel that follows the river, (years, places, 12), infinite where no river is mapped; and which places have one.
        `scale` (years, places): each year's flow over the mean year's."""
        k = self.best[rows, cols]
        on = k >= 0
        n, k = self.net, np.where(on, k, 0)
        flow = n.flow[k] / np.maximum(n.flow[k].mean(-1, keepdims=True), 1e-9)
        flow = flow[None] if scale is None else flow[None] * np.asarray(scale)[..., None]
        deep = rivers.depth(n.mean[k], n.mean[k], n.slope[k])
        out = under_plain(flow, deep, lag(np.asarray(width_m) / 2), bankfull_ratio(np.clip(self.chalk[k], 0, 1), BARE_CHALK_BANKFULL))
        return np.where(on[None, :, None], out, np.inf), on


@dataclass
class Arm:
    silt: bool = False  # trades water with the river sideways, through the silt's own conductivity
    gravel: str = "none"  # open floor to gravel that follows the river: "map", where rock or cover on the map is open; "all", under every plain
    up: bool = False  # that floor gives water and takes none
    floods: bool = False  # the gauged days of flood fill the soil


ARMS = {
    "as now": Arm(),
    "a. silt": Arm(silt=True),
    "b. gravel by the map": Arm(silt=True, gravel="map"),
    "b. gravel by the map, up only": Arm(gravel="map", up=True),
    "b. gravel everywhere": Arm(gravel="all"),
    "c. floods, out by silt": Arm(silt=True, floods=True),
    "c. floods, gravel by the map": Arm(silt=True, gravel="map", floods=True),
    "c. floods, gravel everywhere": Arm(gravel="all", floods=True),
}
FLOOD_DAYS = 2.2 * np.array([(0.89 if m in (9, 10, 11, 0, 1, 2) else 0.11) / 6 for m in range(12)])  # floods.yaml: the middle English gauge, and its share from October to March


def built(arm: Arm, p, open_, river, soil: str) -> Engine:
    """The engine with an arm's floor. `river`: places with a mapped river; the rest stay as now."""
    h, through = p.habitats.index("floodplain"), np.zeros(p.area.shape)
    on = river & {"none": np.zeros(len(river), bool), "map": open_, "all": np.ones(len(river), bool)}[arm.gravel]
    through[on, h] = [TEXTURES[str(t)][2] for t in p.texture[on, h]]
    q = replace(p, through=through) if on.any() else p
    if arm.silt:
        q = replace(q, both_ways=river & ~on)
    return Engine(q, [soil], ["simple"], ["off"], cover="grass", bog=False, held_floodplain=True, upward_floor=arm.up, steps=STEPS | {soil: 20})


def forced(arm: Arm, climate: dict, head) -> dict:
    """A year's climate with the river's level, (places, 12), and the days of flood that the arm asks for."""
    more = {"head": np.asarray(head)[None]} if arm.silt or arm.gravel != "none" else {}
    return climate | more | ({"flooded": np.broadcast_to(FLOOD_DAYS, (1, *np.shape(head)))} if arm.floods else {})


def opens(g) -> np.ndarray:
    return np.array([permeable(str(r), str(c)) for r, c in zip(g["rock"], g["cover"], strict=True)])


def gate(store, kinds, landis, lines):
    on = plain_gate.ground(store, kinds, landis)
    p, h = on.places, on.places.habitats.index("floodplain")
    d, river = Rivers(store, lines).under(*on.at.T, 1000 * p.area[:, h])
    for name, arm in ARMS.items():
        e = built(arm, p, opens(on.fields), river, "simple")
        year = forced(arm, {k: np.asarray(on.fields[k], float)[None] for k in ("tas", "pr", "pet")}, d[0])
        for _ in range(plain_gate.YEARS):
            out = e.year(year)["water_depth"][0, :, h]
        if np.abs(e.residual()).max() > 1e-6:
            raise ValueError("the books do not balance")
        plain_gate.show(on, name, out)


def tubes(store, lines, riparian):
    from dry_tubes import BOXFORD, SUMMER, WINTER, miss, season, tell, together
    from dry_tubes import tubes as read_tubes
    from silt_water import SITES

    from wold.engine.site import read
    from wold.sources import Raw
    from wold.sources.records import terraclimate

    sets, net, said, months = read_tubes(riparian), Rivers(store, lines), {}, {}
    for site, ((x0, y0, x1, y1), high, at, (first, last), _) in SITES.items():
        f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", store).fields
        r, c = np.nonzero((high is None) | ((np.abs(f["elevation"] - (high or 0)) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05)))
        p, g = read([store] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
        w = terraclimate(Raw.default(download=False), *at)
        on = (w["years"] >= first) & (w["years"] <= last)
        rec = Record.of([{k: v[on] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == len(on)}])
        n, h = len(rec.years), p.habitats.index("floodplain")
        weather = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
        climate = [weather.year(y) for y in range(n)]
        d, river = net.under(1230 - y1 + r, x0 + c, 1000 * p.area[:, h], np.stack([v["pr"][0].sum(-1) for v in climate]) / g["pr"].sum(-1))
        print(f"{site}: {len(r)} squares, river mapped {river.mean():.0%}, gravel or open rock mapped {opens(g).mean():.0%}, river under the plain, middle, summer {np.median(d[..., SUMMER_AT]):.2f}, winter {np.median(d[..., WINTER_AT]):.2f}")
        for name, arm in ARMS.items():
            e = built(arm, p, opens(g), river, "detailed")
            out = [e.year(forced(arm, climate[y], d[y]), keep=True) for y in range(n)][-3 if site == "Boxford" else -2 :]
            if np.abs(e.residual()).max() > 1e-6:
                raise ValueError("the books do not balance")
            deep = np.stack([y["months"]["deep"][0, :, h] for y in out])
            said[name, site] = tuple(np.median(np.median(np.moveaxis(deep[..., q], 1, 0).reshape(deep.shape[1], -1), 1)) for q in (SUMMER_AT, WINTER_AT))
            months[name, site] = {(int(rec.years[n - len(deep) + y]), m): float(np.median(deep[y, :, m])) for y in range(len(deep)) for m in range(12)}
    said |= {("0.5 m, all year", s): (0.5, 0.5) for s in SITES}
    for q, what in enumerate(("summer", "winter")):
        seen = {s: BOXFORD[q] if s == "Boxford" else together([season(t, (SUMMER, WINTER)[q]) for t in sets[s]]) for s in SITES}
        print(f"\n{what}. measured", {s: tell(v) for s, v in seen.items()})
        for name in [*ARMS, "0.5 m, all year"]:
            v = np.array([miss(said[name, s][q], seen[s]) for s in SITES])
            print(f"  {name:31s} says", " ".join(f"{said[name, s][q]:.2f}" for s in SITES), " misses", " ".join(f"{x:.2f}" for x in v), f" mean {v.mean():.2f}", " each left out", " ".join(f"{(v.sum() - x) / 4:.2f}" for x in v))


SUMMER_AT, WINTER_AT = [4, 5, 6, 7, 8], [11, 0, 1]
MEADOW = {"summer": (0.10, 0.33, 0.57), "winter": (0.04, 0.04, 0.10)}  # hunworth.yaml: June to September 2007 to 2009; December to February 2007/8 to 2009/10


def hunworth(store, lines):
    from hunworth import LAT, LON, OPEN
    from pyproj import Transformer

    from wold.engine.site import read
    from wold.grid import Grid
    from wold.sources import Raw
    from wold.sources.climate import sunny
    from wold.sources.records import haduk_rain, terraclimate

    raw = Raw.default(download=False)
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(LON, LAT)
    p, g = read([store], [("hunworth", x, y)])
    s, rain = terraclimate(raw, LON, LAT), haduk_rain(raw, x, y)
    both = np.intersect1d(s["years"], rain["years"])
    rec = Record.of([{k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}])
    e0, n0 = x // 1000 * 1000, y // 1000 * 1000
    pet = sunny(raw, Grid("EPSG:27700", 1000.0, e0, n0, e0 + 1000, n0 + 1000), np.array([[float(g["elevation"][0])]]))[0]
    years, h = np.asarray(rec.years), p.habitats.index("floodplain")
    weather = Weather(g["tas"], g["pr"], pet, rec, np.arange(len(years))[None], np.zeros(1, int), ["simple"])
    climate = [weather.year(k) for k in range(len(years))]
    d, river = Rivers(store, lines).under(np.array([int((1_230_000 - y) // 1000)]), np.array([int(x // 1000)]), 1000 * p.area[:, h], np.stack([v["pr"][0].sum(-1) for v in climate]) / g["pr"].sum(-1))
    print(f"river under the plain, summer {np.median(d[..., SUMMER_AT]):.2f}, winter {np.median(d[..., WINTER_AT]):.2f}; gravel or open rock mapped: {opens(g)[0]}")
    for name, arm in ARMS.items():
        e, out = built(arm, p, opens(g), river, "detailed"), []
        for k in [*range(5), *range(len(years))]:
            c = forced(arm, climate[k], d[k])
            if arm.floods:  # banks kept the river out until the spring of 2009
                c["flooded"] = c["flooded"] * np.array([(years[k], m) >= OPEN for m in range(12)])
            out.append(e.year(c)["water_depth"][0, 0, h])
        if np.abs(e.residual()).max() > 1e-6:
            raise ValueError("the books do not balance")
        out = np.array(out[5:]).ravel()
        from_ = lambda y0, m0, n: out[(np.flatnonzero(years == y0)[0] * 12 + m0) + np.arange(n)].mean()  # noqa: E731, B023
        said = {"summer": [from_(v, 5, 4) for v in (2007, 2008, 2009)], "winter": [from_(v, 11, 3) for v in (2007, 2008, 2009)]}
        print(f"  {name:31s}", "  ".join(f"{k} {' '.join(f'{v:.2f}' for v in said[k])}, miss {np.mean(np.abs(np.array(said[k]) - MEADOW[k])):.2f}" for k in said))
    print("  0.5 m, all year                ", "  ".join(f"{k} miss {np.mean(np.abs(0.5 - np.array(v))):.2f}" for k, v in MEADOW.items()))


def paper(store, kinds, landis, lines):
    on_ = plain_gate.ground(store, kinds, landis)
    p, g, h = on_.places, on_.fields, on_.places.habitats.index("floodplain")
    wide = 1000 * p.area[:, h]
    d, on = Rivers(store, lines).under(*on_.at.T, wide)
    d = d[0]
    open_ = opens(g)
    k, sy = np.array([TEXTURES[str(t)][2:] for t in p.texture[:, h]], float).T
    soil, half = p.soil_depth[:, h], wide / 2
    side = 1000 * 3 * k / 1000 * soil / half**2  # mm a day for a metre of head
    gravel = 1000 * 3 * VALUE["gravel_transmits"] / half**2
    up = k / soil
    real = on_.km2 > 0

    def mid(x, q):
        x, w = x[q], on_.km2[q]
        o = np.argsort(x)
        c = np.cumsum(w[o]) / w.sum()
        return " ".join(f"{x[o][np.searchsorted(c, s)]:6.2f}" for s in (0.25, 0.5, 0.75))

    print("rain band | river mapped, gravel or open rock mapped | river under the plain, winter, quarters | summer | plain over river by the height map | rain less evaporation, year, Oct-Mar | mm a day for a metre: sideways in silt, up through silt, along gravel | under 0.5 m, winter")
    for a, b in plain_gate.BANDS:
        q = real & (on_.rain >= a) & (on_.rain < b)
        r, w = q & on, on_.km2
        net = (g["pr"] - g["pet"]).astype(float)
        print(f"{a:5d}-{b:4d} {np.average(on[q], weights=w[q]):4.0%} {np.average(open_[q], weights=w[q]):4.0%} | {mid(d[:, WINTER].mean(1), r)} | {mid(d[:, SUMMER].mean(1), r)} | {mid(p.height[:, h], q)} | {np.average(net[q].sum(1), weights=w[q]):5.0f} {np.average(net[q][:, [9, 10, 11, 0, 1, 2]].sum(1), weights=w[q]):4.0f} |"
              f" {mid(side, q)}; {mid(up, q)}; {mid(gravel, q)} | {np.average(d[:, WINTER].mean(1)[r] < 0.5, weights=w[r]):4.0%}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    {"paper": paper, "gate": gate, "tubes": tubes, "hunworth": hunworth}[sys.argv[1]](*sys.argv[2:])
