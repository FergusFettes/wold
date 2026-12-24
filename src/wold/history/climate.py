"""Each month's climate at points through the last 12,000 years (experiments/bog_history.yaml). Heights and rivers are not in it.

HadCM3 snapshots every thousand years (Beyer et al. 2020) as changes from the model's own year 0, on wold's averages, by way of the step from
1901-1930 to 1981-2010 in HadUK-Grid. The licence of the snapshots is unverified: nothing built on them may be passed on until it is."""

from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..sources import Raw
from ..store import fetch

KYR = np.arange(13)
SMOOTH_M, REACH_M, COARSE_M = 60_000, 200_000, 20_000  # prior: a little over one cell of the model; the changes are smooth enough to be worked out this far apart
STEP = Path("out/modern-step.npz")  # under the folder the run starts in
DATA = "beyer2020/LateQuaternary_Environment.nc"
SNAPSHOTS = Path("out/snapshots-britain.npz")  # as above
MODEL = ("temperature", "precipitation", "relative_humidity", "cloudiness", "wind_speed")
MONTH_DAY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


def grass_evaporation(tas, damp, cloud, wind, lat):
    """FAO-56 reference evaporation, mm a day, at sea level with today's sun; months first. Read as a ratio of two climates only."""
    a = 2 * np.pi * MONTH_DAY / 365
    dec, near, phi = 0.409 * np.sin(a - 1.39), 1 + 0.033 * np.cos(a), np.radians(lat)
    dec, near = (v.reshape(-1, *[1] * (tas.ndim - 1)) for v in (dec, near))
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    top = 24 * 60 / np.pi * 0.082 * near * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    sun = np.clip(1 - cloud / 100, 0, 1)
    full = 0.6108 * np.exp(17.27 * tas / (tas + 237.3))
    vap = full * damp / 100
    net = 0.77 * (0.25 + 0.5 * sun) * top - 4.903e-9 * (tas + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(vap)) * (0.9 * sun + 0.1)
    steep, g = 4098 * full / (tas + 237.3) ** 2, 0.0673
    return np.maximum((0.408 * steep * net + g * 900 / (tas + 273) * wind * (full - vap)) / (steep + g * (1 + 0.34 * wind)), 0.05)


def modern_step(raw: Raw, x, y):
    """1901-1930 against 1981-2010, by month and point, smoothed as the model is, for few gauges stood in the hills in 1901: degrees to add,
    and what to multiply rain by. The grid's means are kept in out/."""
    if not STEP.exists():
        got = {}
        for name in ("tas", "rainfall"):
            for first in (1901, 1981):
                total = 0
                for year in range(first, first + 30):
                    with h5py.File(raw.find(f"ceda/haduk-5km/{name}/{name}_hadukgrid_uk_5km_mon_{year}01-{year}12.nc")) as f:
                        v = f[name][:].astype(float)
                        if not got:
                            got["e"], got["n"] = np.meshgrid(f["projection_x_coordinate"][:], f["projection_y_coordinate"][:])
                    total = total + np.where(np.abs(np.nan_to_num(v, nan=1e20)) < 1e10, v, np.nan)
                got[f"{name}_{first}"] = total / 30
        STEP.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(STEP, **got)
    g = np.load(STEP)
    land = np.isfinite(g["tas_1901"]).all(0) & np.isfinite(g["rainfall_1901"]).all(0)
    w = _weights(g["e"][land], g["n"][land], x, y)
    a = {k: g[k][:, land] @ w for k in g.files if k not in "en"}
    return a["tas_1901"] - a["tas_1981"], a["rainfall_1901"] / a["rainfall_1981"]


def _weights(cx, cy, x, y):
    far = np.hypot(cx[:, None] - x, cy[:, None] - y)
    w = np.exp(-(far**2) / (2 * SMOOTH_M**2)) * (far < REACH_M)
    return w / w.sum(0)


def _snapshots(raw: Raw):
    """Latitudes, longitudes and the model's variables around Britain, (13, 12, latitudes, longitudes). Kept in out/, as the world's file takes half a minute to read."""
    if not SNAPSHOTS.exists():
        with h5py.File(raw.find(DATA)) as f:
            la, lo, t = f["latitude"][:], f["longitude"][:], f["time"][:]
            i, j = np.flatnonzero((la > 48) & (la < 62)), np.flatnonzero((lo > -10) & (lo < 4))
            k = [int(np.flatnonzero(t == -1000 * v)[0]) for v in KYR]
            v = {n: np.stack([f[n][m][:, i[0]:i[-1] + 1, j[0]:j[-1] + 1] for m in k]).astype(float) for n in MODEL}
        SNAPSHOTS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SNAPSHOTS, latitude=la[i], longitude=lo[j], **v)
    with np.load(SNAPSHOTS) as g:
        return g["latitude"], g["longitude"], {n: g[n] for n in MODEL}


def changes(x, y, raw: Raw | None = None):
    """Warmth to add, and what to multiply rain and evaporation by, to turn wold's averages into those of each thousand years: (13, 12, points)."""
    raw = raw or Raw.default()
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    la, lo, v = _snapshots(raw)
    ok = np.all([np.isfinite(a).all((0, 1)) & (np.abs(a) < 1e10).all((0, 1)) for a in v.values()], 0)
    ga, go = np.meshgrid(la, lo, indexing="ij")
    cx, cy = Transformer.from_crs(4326, 27700, always_xy=True).transform(go[ok], ga[ok])
    w = _weights(cx, cy, x, y)
    at = {n: a[:, :, ok] @ w for n, a in v.items()}
    dt, wet = modern_step(raw, x, y)
    warm = at["temperature"] - at["temperature"][0] + dt
    rain = at["precipitation"] / at["precipitation"][0] * wet
    now = at["temperature"][0] - dt
    pet = np.stack([grass_evaporation(at["temperature"][m], at["relative_humidity"][m], at["cloudiness"][m], at["wind_speed"][m], lat) for m in range(len(KYR))])
    return warm, rain, pet / grass_evaporation(now, at["relative_humidity"][0], at["cloudiness"][0], at["wind_speed"][0], lat)


def lattice(bounds, raw: Raw | None = None):
    """`changes` on points COARSE_M apart over `bounds`, (3, 13, 12, points north, points east), from the south-west corner. Points at sea beyond the model's
    land take the nearest that has any."""
    gx, gy = (np.arange(a, b + COARSE_M, COARSE_M, float) for a, b in ((bounds[0], bounds[2]), (bounds[1], bounds[3])))
    x, y = (v.ravel() for v in np.meshgrid(gx, gy))
    with np.errstate(invalid="ignore"):
        v = np.stack([a.reshape(*a.shape[:2], len(gy), len(gx)) for a in changes(x, y, raw)])
    near = distance_transform_edt(~np.isfinite(v).all((0, 1, 2)), return_distances=False, return_indices=True)
    return v[..., near[0], near[1]]


def _between(v, age: float):
    """What lies between the thousand years on either side of `age`, in a straight line."""
    j = min(int(age // 1000), len(KYR) - 2)
    a = age / 1000 - j
    return v[j] * (1 - a) + v[j + 1] * a


def _spread(months, x, y, corner):
    """Twelve months on a `lattice`, read at points."""
    at = [(np.asarray(y) - corner[1]) / COARSE_M, (np.asarray(x) - corner[0]) / COARSE_M]
    return np.array([map_coordinates(m, at, order=1, mode="nearest") for m in months])


class Past:
    """wold's averages, (..., places, 12) by name, moved to any age in years before 1950. The changes are worked out at each point, or read off
    a `lattice` whose south-west corner is `corner`."""

    def __init__(self, now: dict, x, y, coarse=None, corner=(0.0, 0.0)):
        self.now = now
        if coarse is None:
            self.warm, self.rain, self.pet = changes(x, y)
        else:
            self.warm, self.rain, self.pet = (np.array([_spread(a, x, y, corner) for a in v]) for v in coarse)

    def at(self, age: float) -> dict:
        warm, rain, pet = (_between(v, age).T for v in (self.warm, self.rain, self.pet))
        return {"tas": self.now["tas"] + warm, "pr": self.now["pr"] * rain, "pet": self.now["pet"] * pet}



def box(store, bounds, raw: Raw | None = None):
    """`at(age)` for every cell of a box of a store, (rows, columns, 12) by name from the north-west corner: the store's own averages moved by the changes of
    that age. The changes are read off points on whole multiples of COARSE_M, so that a box at any cell size has those of the country around it."""
    tile = fetch(bounds, "open", store)
    rows, columns = tile.grid.shape
    x, y = np.meshgrid(tile.grid.xmin + (np.arange(columns) + 0.5) * tile.grid.res, tile.grid.ymax - (np.arange(rows) + 0.5) * tile.grid.res)
    low, high = (np.floor(np.array(bounds[:2]) / COARSE_M) * COARSE_M, np.ceil(np.array(bounds[2:]) / COARSE_M) * COARSE_M)
    coarse = lattice((*low, *high), raw)

    def at(age: float) -> dict:
        warm, rain, pet = (_spread(_between(v, age), x.ravel(), y.ravel(), low).T.reshape(rows, columns, 12) for v in coarse)
        return {"tas": tile.fields["tas"] + warm, "pr": tile.fields["pr"] * rain, "pet": tile.fields["pet"] * pet}

    return at
