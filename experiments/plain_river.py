"""Which water could keep a floodplain from living on its own rain: river stage through silt, through gravel, or floods (plain_river.yaml, issue #4).

uv run python experiments/plain_river.py paper STORE KINDS.npy LANDIS_FOLDER RIVERS.npz     # sums only: where the river stands, and what each way could carry
uv run python experiments/plain_river.py heights STORE KINDS.npy LANDIS_FOLDER RIVERS.npz   # sums only: the mound of water in the gravel
uv run python experiments/plain_river.py gate STORE KINDS.npy LANDIS_FOLDER RIVERS.npz      # every arm through plain_gate
uv run python experiments/plain_river.py tubes STORE RIVERS.npz RIPARIAN_ZIP [MOUNDS]                # five floodplains, dry tubes one-sided (WOLD_RAW_PATH set)
uv run python experiments/plain_river.py hunworth STORE RIVERS.npz                          # the meadow, month by month (WOLD_RAW_PATH set)"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numba as nb
import numpy as np
import plain_gate
from open_floor import permeable
from scipy.spatial import cKDTree

from wold import rivers
from wold.engine import Engine, Record, Weather
from wold.engine.core import FLUXES, STEPS
from wold.engine.params import DAYS, TEXTURES, VALUE
from wold.engine.stream import BARE_CHALK_BANKFULL, bankfull_ratio, lag, mound, mounded, under_plain
from wold.habitat import bank_top
from wold.sources.ground import bare_chalk
from wold.store import fetch

WINTER, SUMMER = plain_gate.WINTER, [4, 5, 6, 7, 8]


@nb.njit
def _summed(order, down, x):
    for c in order:
        if down[c] >= 0:
            x[down[c]] += x[c]
    return x


def waters(p, g, d, river, years, soil: str = "simple", keep: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """What the open plain passes to its gravel, rain less what its grass takes, mm a day, under zero in a dry summer; and what the square's other ground sends the stream, mm a day over that ground. The last
    `keep` of `years`, (years, places, 12)."""
    h = p.habitats.index("floodplain")
    off = np.isin(p.habitats, ["water", "riverbank", "floodplain"])
    slopes = replace(p, area=np.where(off, 0.0, p.area))
    e, u = built(ARMS["b. gravel everywhere"], p, opens(g), river, soil), Engine(slopes, [soil], ["off"], ["off"], cover="grass", bog=False, fen=False, held_floodplain=False)
    own, sent = [], []
    for y, c in enumerate(years):
        out = e.year(forced(ARMS["b. gravel everywhere"], c, d[y]), keep=True)["months"]
        own.append((c["pr"][0] - out["evap"][0, :, h]) / DAYS)
        flow = []
        for m in range(12):
            was = u.books[0, :, FLUXES.index("stream")].copy()
            u.month(*(c[k][..., m] for k in ("tas", "pr", "pet")))
            flow.append(u.books[0, :, FLUXES.index("stream")] - was)
        sent.append(np.stack(flow, -1) / np.maximum(slopes.area.sum(-1), 1e-6)[:, None] / DAYS)
    return np.stack(own[-keep:]), np.stack(sent[-keep:])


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

    def nearest(self, rows, cols) -> np.ndarray:
        """The river line nearest the middle of each square, for plains whose own square has none (plain_unserved.py)."""
        side, (row, col) = round(1000 / rivers.RES), np.divmod(self.net.cell, self.net.shape[1])
        # Pixel centres have integer indices, so a 20-pixel square centres on 9.5.
        centres = np.stack([rows, cols], 1) * side + (side - 1) / 2
        return cKDTree(np.stack([row, col], 1)).query(centres)[1]

    def under(self, rows, cols, width_m, scale, transmits: float = VALUE["gravel_transmits"], served: bool = False, stands=None) -> tuple[np.ndarray, np.ndarray]:
        """Metres from the plain down to the ground water in gravel that follows the river, (years, places, 12), infinite where no river is mapped; and which places have one.
        `scale` (years, places): each year's flow over the mean year's. `stands`, (places,), m: how far the plain lies over the river at mean flow, or "bank" for the measured bank, in place of where its bankfull flow puts it."""
        k = self.best[rows, cols]
        if served and (k < 0).any():
            k = np.where(k < 0, self.nearest(rows, cols), k)
        on = k >= 0
        n, k = self.net, np.where(on, k, 0)
        flow = n.flow[k] / np.maximum(n.flow[k].mean(-1, keepdims=True), 1e-9)
        flow = flow[None] * np.asarray(scale)[..., None]
        deep = rivers.depth(n.mean[k], n.mean[k], n.slope[k])
        if isinstance(stands, str):
            stands = bank_top(rivers.bankfull_width(n.mean[k]))
        full = bankfull_ratio(np.clip(self.chalk[k], 0, 1), BARE_CHALK_BANKFULL)
        out = under_plain(flow, deep, lag(np.asarray(width_m) / 2, transmits=transmits), full)
        if stands is not None:
            out = np.maximum(out + (stands - deep * (full ** rivers.P["station_depth_exp"] - 1))[None, :, None], 0)
        return np.where(on[None, :, None], out, np.inf), on


@dataclass
class Arm:
    silt: bool = False  # trades water with the river sideways, through the silt's own conductivity
    gravel: str = "none"  # open floor to gravel that follows the river: "map", where rock or cover on the map is open; "all", under every plain
    up: bool = False  # that floor gives water and takes none
    floods: bool = False  # the gauged days of flood fill the soil
    mound: float = 0.0  # m2 a day of a gravel whose own rain and hill water stand over the river; 0: it lies at the river's level
    served: bool = False  # a plain with no river in its square has the nearest line's
    hung: str = "bankfull"  # the river under the plain at mean flow: "bankfull", by its depth; "bank", the River Habitat Survey's bank for its width; "height", the store's own height of the floodplain over its stream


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
MOUNDS = {
    "b. gravel everywhere": Arm(gravel="all"),
    "the same, every plain served": Arm(gravel="all", served=True),
    "mound 300, everywhere": Arm(gravel="all", mound=300.0, served=True),
    "mound 300, by the map": Arm(gravel="map", mound=300.0, served=True),
    "mound 90, everywhere": Arm(gravel="all", mound=90.0, served=True),
    "mound 90, by the map": Arm(gravel="map", mound=90.0, served=True),
}
HUNG = {"as now": Arm()} | {f"mound {t}, river by {w}": Arm(gravel="all", mound=float(t), served=True, hung=w) for t in (300, 60, 1500) for w in ("bankfull", "bank", "height")} | {f"by the map, mound {t}, river by {w}": Arm(gravel="map", mound=float(t), served=True, hung=w) for t in (30, 60, 90, 150, 300) for w in ("bankfull",)} | {"by the map, mound 60, river by bank": Arm(gravel="map", mound=60.0, served=True, hung="bank")}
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


def heads(arm: Arm, net: Rivers, rows, cols, p, g, years, soil: str, scale=None) -> tuple[np.ndarray, np.ndarray]:
    """How far under the plain the gravel's water stands, (years, places, 12), no higher than the ground, as what is over seeps out; and which plains have a river.
    The mound is reckoned once, from an open plain at the river's own level."""
    h = p.habitats.index("floodplain")
    half = 500 * p.area[:, h]
    # Repeat the forcing before filtering so January inherits December’s level.
    if scale is None:
        scale = np.ones((len(years), len(half)))
    d, river = net.under(rows, cols, 2 * half, scale, arm.mound or VALUE["gravel_transmits"], arm.served, p.height[:, h] if arm.hung == "height" else "bank" if arm.hung == "bank" else None)
    if not arm.mound:
        return d, river
    own, sent = waters(p, g, d, river, years, soil, len(years))
    off = np.isin(p.habitats, ["water", "riverbank", "floodplain"])
    return mounded(d, own, sent / 1000 * 500 * p.area[:, ~off].sum(1)[:, None], half, arm.mound), river


def gate(store, kinds, landis, lines, arms="ARMS", most=None):
    plain_gate.MOST = int(most or plain_gate.MOST)
    on, net = plain_gate.ground(store, kinds, landis), Rivers(store, lines)
    p, h = on.places, on.places.habitats.index("floodplain")
    mean_year = {k: np.asarray(on.fields[k], float)[None] for k in ("tas", "pr", "pet")}
    for name, arm in globals()[arms].items():
        d, river = heads(arm, net, *on.at.T, p, on.fields, [mean_year] * plain_gate.YEARS, "simple")
        d = d[-1:]
        e = built(arm, p, opens(on.fields), river, "simple")
        year = forced(arm, mean_year, d[0])
        for _ in range(plain_gate.YEARS):
            out = e.year(year)["water_depth"][0, :, h]
        if np.abs(e.residual()).max() > 1e-6:
            raise ValueError("the books do not balance")
        plain_gate.show(on, name, out)


def tubes(store, lines, riparian, arms="ARMS"):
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
        rows, cols, scale = 1230 - y1 + r, x0 + c, np.stack([v["pr"][0].sum(-1) for v in climate]) / g["pr"].sum(-1)
        d, river = net.under(rows, cols, 1000 * p.area[:, h], scale)
        print(f"{site}: {len(r)} squares, river mapped {river.mean():.0%}, gravel or open rock mapped {opens(g).mean():.0%}, river under the plain, middle, summer {np.median(d[..., SUMMER_AT]):.2f}, winter {np.median(d[..., WINTER_AT]):.2f}")
        for name, arm in globals()[arms].items():
            d, river = heads(arm, net, rows, cols, p, g, climate, "detailed", scale)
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
        for name in [*globals()[arms], "0.5 m, all year"]:
            v = np.array([miss(said[name, s][q], seen[s]) for s in SITES])
            print(f"  {name:31s} says", " ".join(f"{said[name, s][q]:.2f}" for s in SITES), " misses", " ".join(f"{x:.2f}" for x in v), f" mean {v.mean():.2f}", " each left out", " ".join(f"{(v.sum() - x) / 4:.2f}" for x in v))


SUMMER_AT, WINTER_AT = [4, 5, 6, 7, 8], [11, 0, 1]
MEADOW = {"summer": (0.10, 0.33, 0.57), "winter": (0.04, 0.04, 0.10)}  # hunworth.yaml: June to September 2007 to 2009; December to February 2007/8 to 2009/10


def hunworth(store, lines, arms="ARMS"):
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
    net, rows, cols, scale = Rivers(store, lines), np.array([int((1_230_000 - y) // 1000)]), np.array([int(x // 1000)]), np.stack([v["pr"][0].sum(-1) for v in climate]) / g["pr"].sum(-1)
    d, river = net.under(rows, cols, 1000 * p.area[:, h], scale)
    print(f"river under the plain, summer {np.median(d[..., SUMMER_AT]):.2f}, winter {np.median(d[..., WINTER_AT]):.2f}; gravel or open rock mapped: {opens(g)[0]}")
    for name, arm in globals()[arms].items():
        d, river = heads(arm, net, rows, cols, p, g, climate, "detailed", scale)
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
        print(f"  {name:31s}", "  ".join(f"{k} {' '.join(f'{v:.2f}' for v in said[k])}, miss {np.mean(np.abs(np.array(said[k]) - MEADOW[k])):.2f}" for k in said), f"  October 2009 {from_(2009, 9, 1):.2f}")
    print("  0.5 m, all year                ", "  ".join(f"{k} miss {np.mean(np.abs(0.5 - np.array(v))):.2f}" for k, v in MEADOW.items()))


# half the plain's width, m; metres from the river of the tubes, near and far row; water over the river, winter, middle and highest tube (bare_chalk_floor.yaml). Widths: Robberby as printed,
# Carlisle half its 5 km valley, the other two by the map (None). Distances by the librarian off a figure, give or take 3 m (floodplain-water-1.md)
STRIPS = {"Tarland": (None, (15, 25), (0.42, 0.86)), "Robberby": (15, (4, 13), (0.77, 0.88)), "Invercauld": (None, (17, 27), (0.09, 0.26)), "Carlisle": (2500, (1, 26), (1.93, 2.67))}
GRAVELS = (10, 30, 100, 300, 3000)  # m2 a day


def heights(store, kinds, landis, lines):
    """The mound on paper: by rain band, then at the four sites with tubes."""
    from silt_water import SITES

    from wold.engine.site import read

    on = plain_gate.ground(store, kinds, landis)
    p, g, h = on.places, on.fields, on.places.habitats.index("floodplain")
    net = Rivers(store, lines)
    off = np.isin(p.habitats, ["water", "riverbank", "floodplain"])

    def sums(p, g, rows, cols):
        half = 500 * p.area[:, h]
        years = [{k: np.asarray(g[k], float)[None] for k in ("tas", "pr", "pet")}] * plain_gate.YEARS
        d, river = net.under(rows, cols, 2 * half, np.ones((len(years), len(rows))))
        own, sent = waters(p, g, d, river, years)
        return half, d[-1], river, own[0], sent[0], sent[0] / 1000 * 500 * p.area[:, ~off].sum(1)[:, None]  # the hill's water, m2 a day a metre of river, one side

    half, d, river, own, sent, back = sums(p, g, *on.at.T)
    print("December to March, middle square by floodplain area. half width m | plain gives, hill gives, mm a day | hill's ground over plain's | mound of rain, then with the hill, m, by gravel of", GRAVELS, "m2 a day | plains wet with it")
    w_ = lambda x: x[:, WINTER].mean(1)  # noqa: E731
    for a, b in plain_gate.BANDS:
        q = (on.km2 > 0) & (on.rain >= a) & (on.rain < b) & river
        o = np.argsort

        def mid(x, q=q, o=o):
            x, w = x[q], on.km2[q]
            k = o(x)
            return x[k][np.searchsorted(np.cumsum(w[k]) / w.sum(), 0.5)]

        rain = [mid(mound(w_(own), 0, half, t)) for t in GRAVELS]
        both = [mound(w_(own), w_(back), half, t) for t in GRAVELS]
        print(f"{a:5d}-{b:4d} {mid(half):4.0f} | {mid(w_(own)):5.2f} {mid(w_(sent)):5.2f} | {mid(p.area[:, ~off].sum(1) / p.area[:, h]):4.1f} |", " ".join(f"{v:5.2f}" for v in rain), "|", " ".join(f"{mid(v):5.2f}" for v in both), "|",
              " ".join(f"{np.average((w_(d) - v < 0.5)[q], weights=on.km2[q]):4.0%}" for v in both))
    print("\nthe four sites, December to March. water over the river, near and far row of tubes, m, by gravel of", GRAVELS)
    for site, (wide, (near, far), seen) in STRIPS.items():
        (x0, y0, x1, y1), high = SITES[site][:2]
        f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", store).fields
        r, c = np.nonzero((np.abs(f["elevation"] - high) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05))
        ps, gs = read([store] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
        half, _, _, own, sent, back = sums(ps, gs, 1230 - y1 + r, x0 + c)
        b = wide or float(np.median(half))
        rain, hill = float(np.median(w_(own))), 0.0 if site == "Carlisle" else float(np.median(w_(back)))
        shape = [b * x - x**2 / 2 for x in (near, far)]
        tell = lambda q: "  ".join(f"{t}: {mound(rain, q, b, t, near):.2f} {mound(rain, q, b, t, far):.2f}" for t in GRAVELS)  # noqa: B023, E731
        print(f"  {site:11s} half width {b:.0f} m, rain {rain:.2f} mm a day, hill {hill:.2f} m2 a day; measured middle {seen[0]}, highest {seen[1]}\n     rain alone  {tell(0)}\n     with hill   {tell(hill)}"
              f"\n     gravel that would give the measured middle at the far row: rain alone {rain / 1000 * shape[1] / seen[0]:.1f}, with the hill {(rain / 1000 * shape[1] + hill * far) / seen[0]:.1f} m2 a day")


def paper(store, kinds, landis, lines):
    on_ = plain_gate.ground(store, kinds, landis)
    p, g, h = on_.places, on_.fields, on_.places.habitats.index("floodplain")
    wide = 1000 * p.area[:, h]
    d, on = Rivers(store, lines).under(*on_.at.T, wide, np.ones((plain_gate.YEARS, len(wide))))
    d = d[-1]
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
    {"paper": paper, "heights": heights, "gate": gate, "tubes": tubes, "hunworth": hunworth}[sys.argv[1]](*sys.argv[2:])
