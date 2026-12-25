"""Each month's climate at points through the last 12,000 years (experiments/bog_history.yaml). Heights and rivers are not in it.

HadCM3 snapshots every thousand years (Beyer et al. 2020) as changes from the model's own year 0, on wold's averages, by way of the step from
1901-1930 to 1981-2010 in HadUK-Grid. The snapshots are read from their author's release for pastclim, doi 10.5281/zenodo.7062281, CC BY 4.0.

By name, `trace`: CHELSA-TraCE21k (Karger et al. 2023, doi 10.16904/envidat.211), CC BY-SA 4.0, every century. What is made from it carries that licence and credit.
Its winters before 6,000 BP are far too cold, by fresh water the run put in the sea (He & Clark 2022; experiments/trace_climate.yaml).

By name, `trace_ii`: the same model run again without that water (He & Clark 2022, doi 10.1038/s41558-022-01328-2), every century. No licence is stated: it and
what is made from it stay on the machine that read it.

By name, `hadcm3_raw`, `hadcm3_raw_fixed` and `hadcm3_raw_plants`: HadCM3's own mean months every thousand years, with no correction but the one step above
(Singarayer & Valdes 2010, doi 10.1016/j.quascirev.2009.10.011, and two sets of Davies-Barnard et al. 2017, with fixed and with changing plants). No licence is
stated: as `trace_ii`."""

from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from ..sources import Raw
from ..sources.climate import extraterrestrial, sunny
from ..store import fetch
from .guard import BRITAIN

KYR = np.arange(13)
FINE_KYR = np.array([0, 3, 6, 8, 10, 12])  # the dates whose values are HadAM3H's; between them the release has HadCM3 with a correction borrowed from other dates
BRIDGE_SETS = ("hadcm3_raw", "hadcm3_raw_fixed", "hadcm3_raw_plants")
MODELS = ("hadcm3", "hadcm3_fine", "trace", "trace_ii", *BRIDGE_SETS)  # fine: only FINE_KYR, straight lines between
LAST_BP = 12_000
TRACE = "chelsa_trace21k"  # a folder of one file a century (experiments/trace_fetch.py)
TRACE_II = "trace21k_ii"  # a folder of one file a cell and variable (experiments/trace2_fetch.py)
BRIDGE = "bridge_hadcm3/britain.npz"  # one small file (experiments/bridge_gather.py)
CELL_M = 200_000  # prior: how far a cell 3.75 degrees wide is spread, of TraCE's second run or of HadCM3's own months
LEVEL_M = 62.0  # height of its lowest level, 992.6 hPa where the ground has 1,000
SHORE_M = 10_000  # prior: how far from a square of today's land a pixel of TraCE may lie and still count as land
SMOOTH_M, REACH_M, COARSE_M = 60_000, 200_000, 20_000  # prior: a little over one cell of the model; the changes are smooth enough to be worked out this far apart
STEP = Path("out/modern-step.npz")  # under the folder the run starts in
DATA = "beyer2020/Beyer2020_monthly_vars_v1.1.0.nc"
SNAPSHOTS = Path("out/snapshots-britain-zenodo-7062281.npz")  # as above
MODEL = ("temperature", "precipitation", "relative_humidity", "cloudiness", "wind_speed")
MONTH_DAY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


def grass_evaporation(tas, damp, cloud, wind, lat):
    """FAO-56 reference evaporation, mm a day, at sea level with today's sun; months first. Read as a ratio of two climates only."""
    lat = np.asarray(lat, float)
    top = np.moveaxis(extraterrestrial(lat.reshape((1,) * (tas.ndim - 1 - lat.ndim) + lat.shape), MONTH_DAY), -1, 0)
    sun = np.clip(1 - cloud / 100, 0, 1)
    full = 0.6108 * np.exp(17.27 * tas / (tas + 237.3))  # kPa, vapour the air can hold
    vapour = full * damp / 100
    in_light = 0.77 * (0.25 + 0.5 * sun) * top
    out_heat = 4.903e-9 * (tas + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(vapour)) * (0.9 * sun + 0.1)
    steep, gamma = 4098 * full / (tas + 237.3) ** 2, 0.0673  # kPa/K: the slope of `full`, and the psychrometric constant
    by_heat, by_wind = 0.408 * steep * (in_light - out_heat), gamma * 900 / (tas + 273) * wind * (full - vapour)
    return np.maximum((by_heat + by_wind) / (steep + gamma * (1 + 0.34 * wind)), 0.05)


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


def _weights(cx, cy, x, y, smooth=SMOOTH_M, reach=REACH_M, share=1.0):
    far = np.hypot(cx[:, None] - x, cy[:, None] - y)
    w = np.exp(-(far**2) / (2 * smooth**2)) * (far < reach) * np.reshape(share, (-1, 1))
    return w / w.sum(0)


def _snapshots(raw: Raw):
    """Latitudes, longitudes and the model's variables around Britain, (13, 12, latitudes, longitudes). Kept in out/, as the world's file takes half a minute to read."""
    if not SNAPSHOTS.exists():
        with h5py.File(raw.find(DATA)) as f:
            la, lo, t = f["latitude"][:], f["longitude"][:], f["time"][:]
            i, j = np.flatnonzero((la > 48) & (la < 62)), np.flatnonzero((lo > -10) & (lo < 4))
            k = [int(np.flatnonzero(t == -1000 * v)[0]) for v in KYR]
            v = {n: np.stack([np.stack([f[f"{n}_{m:02d}"][a, i[0]:i[-1] + 1, j[0]:j[-1] + 1] for a in k]) for m in range(1, 13)], 1).astype(float) for n in MODEL}
        SNAPSHOTS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SNAPSHOTS, latitude=la[i], longitude=lo[j], **v)
    with np.load(SNAPSHOTS) as g:
        return g["latitude"], g["longitude"], {n: g[n] for n in MODEL}


def fine_dates(v):
    """The changes of each thousand years with those that are not at FINE_KYR put on the straight line between the two that are."""
    j = np.clip(np.searchsorted(FINE_KYR, KYR, side="right") - 1, 0, len(FINE_KYR) - 2)
    low, high = FINE_KYR[j], FINE_KYR[j + 1]
    a = ((KYR - low) / (high - low)).reshape(-1, *[1] * (v.ndim - 1))
    return v[low] * (1 - a) + v[high] * a


def _trace(raw: Raw):
    """Latitudes, longitudes, warmth (degC) and rain (mm a month) of TraCE, (121, 12, latitudes, longitudes). A month the server lacks is the mean of
    that month in the centuries on either side."""
    names = [raw.find(f"{TRACE}/{age:05d}.npz") for age in range(0, LAST_BP + 1, 100)]
    if None in names:
        raise FileNotFoundError(f"{names.count(None)} of {len(names)} centuries of {TRACE} are missing: experiments/trace_fetch.py reads them")
    got = {n: [] for n in ("tasmin", "tasmax", "pr")}
    for name in names:
        with np.load(name) as f:
            la, lo = f["latitude"], f["longitude"]
            for n, v in got.items():
                v.append([np.where(np.isin(a, (0, 65535)) & (n != "pr"), np.nan, a) if (a := f.get(f"{n}_{m:02d}")) is not None else np.full((len(la), len(lo)), np.nan) for m in range(1, 13)])
    v = {n: np.array(a, float) for n, a in got.items()}
    for a in v.values():
        gone = np.isnan(a).all((2, 3))
        for k, m in np.argwhere(gone):
            near = [j for j in (k - 1, k + 1) if 0 <= j < len(a) and not gone[j, m]]
            if not near:
                raise ValueError(f"month {m + 1} is missing about {100 * k} years ago in three centuries running")
            a[k, m] = a[near, m].mean(0)
    return la, lo, (v["tasmin"] + v["tasmax"]) / 20 - 273.15, v["pr"]


def _trace_changes(x, y, raw: Raw):
    """`changes` by TraCE, (121, 12, points). It gives no damp, cloud or wind: those of HadCM3's year 0 are held, so evaporation moves with warmth alone."""
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    dt, wet = modern_step(raw, x, y)
    la, lo, tas, pr = _trace(raw)
    e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(*(v.ravel() for v in np.meshgrid(lo, la)))
    with np.load(STEP) as g:
        today = np.isfinite(g["tas_1901"]).all(0)
        near = cKDTree(np.c_[g["e"][today], g["n"][today]]).query(np.c_[e, n], distance_upper_bound=SHORE_M)[0] < SHORE_M
    land = near & np.isfinite(tas).all((0, 1)).ravel()
    w = _weights(e[land], n[land], x, y)
    tas, pr = (v.reshape(*v.shape[:2], -1)[:, :, land] @ w for v in (tas, pr))
    ma, mo, v = _snapshots(raw)
    ga, go = np.meshgrid(ma, mo, indexing="ij")
    has = np.all([(np.abs(np.nan_to_num(v[k][0], nan=1e20)) < 1e10).all(0) for k in MODEL], 0)
    held = _weights(*Transformer.from_crs(4326, 27700, always_xy=True).transform(go[has], ga[has]), x, y)
    air = [(v[k][0][:, has] @ held)[:, None] for k in ("relative_humidity", "cloudiness", "wind_speed")]
    pet = grass_evaporation(np.moveaxis(tas, 0, 1), *air, lat) / grass_evaporation((tas[0] - dt)[:, None], *air, lat)
    return tas - tas[0] + dt, pr / pr[0] * wet, np.moveaxis(pet, 1, 0)


def _trace_ii(raw: Raw):
    """Latitude, longitude and share of land of each cell of TraCE's second run that has all of MODEL, and those by century and month, (121, 12, cells).
    Each century is the mean of the hundred years about it; last comes the mean of 1901 to 1930, (122, 12, cells) in all."""
    at, land, got = [], [], {n: [] for n in MODEL}
    folder = raw.find(TRACE_II)
    if folder is None:
        raise FileNotFoundError(f"no {TRACE_II}: experiments/trace2_fetch.py reads it")
    for path in sorted(Path(folder).glob("TREFHT_*.npz")):
        cell, v = path.stem.removeprefix("TREFHT"), {}
        for n, name in zip(MODEL, ("TREFHT", "PRECT", "RELHUM.sfc", "CLDTOT", "WIND"), strict=True):
            with np.load(path.with_name(f"{name}{cell}.npz")) as f:
                rows, here = f["rows"], (float(f["latitude"]), float(f["longitude"]))
            if n == MODEL[0]:
                first = here
            if here != first:  # the makers' page gives the nearest cell that has data
                break
            k = np.rint(-rows[:, 0] * 10).astype(int) * 12 + rows[:, 1].astype(int) - 1
            ok = (k >= 0) & (k < 12 * (LAST_BP // 100 + 1))
            old = (rows[:, 0] > -0.049) & (rows[:, 0] < -0.019)
            v[n] = np.concatenate([(np.bincount(a, b) / np.bincount(a)).reshape(-1, 12) for a, b in ((k[ok], rows[ok, 2]), (rows[old, 1].astype(int) - 1, rows[old, 2]))])
        else:
            with np.load(path.with_name(f"LANDFRAC{cell}.npz")) as f:
                land.append(f["rows"][-1, -1])
            at.append(first)
            for n in MODEL:
                got[n].append(v[n])
    v = {n: np.stack(a, -1) for n, a in got.items()}
    v["temperature"] = v["temperature"] - 273.15
    v["precipitation"] = v["precipitation"] * 1000 * 86400 * 365 / 12
    v["cloudiness"] = v["cloudiness"] * 100
    v["wind_speed"] = v["wind_speed"] * 4.87 / np.log(67.8 * LEVEL_M - 5.42)
    return *np.array(at).T, np.array(land), v


def _trace_ii_changes(x, y, raw: Raw):
    """`changes` by TraCE's second run, (121, 12, points), from its own 1901 to 1930."""
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    dt, wet = modern_step(raw, x, y)
    la, lo, land, v = _trace_ii(raw)
    w = _weights(*Transformer.from_crs(4326, 27700, always_xy=True).transform(lo, la), x, y, CELL_M, np.inf, land)
    tas, pr, *air = (v[n] @ w for n in MODEL)
    now = [a[-1][:, None] for a in air]
    pet = grass_evaporation(np.moveaxis(tas[:-1], 0, 1), *(np.moveaxis(a[:-1], 0, 1) for a in air), lat) / grass_evaporation((tas[-1] - dt)[:, None], *now, lat)
    return tas[:-1] - tas[-1] + dt, pr[:-1] / pr[-1] * wet, np.moveaxis(pet, 1, 0)


def _raw_changes(x, y, raw: Raw, model: str):
    """`changes` by HadCM3's own months, (13, 12, points): each date less the model's year 0, laid on the year 0 of the release. Wind is held."""
    path = raw.find(BRIDGE)
    if path is None:
        raise FileNotFoundError(f"no {BRIDGE}: experiments/bridge_gather.py makes it")
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    dt, wet = modern_step(raw, x, y)
    project = Transformer.from_crs(4326, 27700, always_xy=True).transform
    with np.load(path) as f:
        w = _weights(*project(f["longitude"], f["latitude"]), x, y, CELL_M, np.inf)
        tas, pr, damp, cloud = (f[f"{model}/{n}"] @ w for n in MODEL[:4])
    la, lo, v = _snapshots(raw)
    ga, go = np.meshgrid(la, lo, indexing="ij")
    has = np.all([(np.abs(np.nan_to_num(v[k][0], nan=1e20)) < 1e10).all(0) for k in MODEL], 0)
    near = _weights(*project(go[has], ga[has]), x, y)
    tas0, _, damp0, cloud0, wind = ((v[k][0][:, has] @ near)[:, None] for k in MODEL)
    warm, damp, cloud = (np.moveaxis(a - a[0], 0, 1) for a in (tas, damp, cloud))
    pet = grass_evaporation(tas0 + warm, np.clip(damp0 + damp, 0, 100), np.clip(cloud0 + cloud, 0, 100), wind, lat) / grass_evaporation(tas0 - dt[:, None], damp0, cloud0, wind, lat)
    return tas - tas[0] + dt, pr / pr[0] * wet, np.moveaxis(pet, 1, 0)


def changes(x, y, raw: Raw | None = None, model: str = "hadcm3"):
    """Warmth to add, and what to multiply rain and evaporation by, to turn wold's averages into those of each thousand years: (13, 12, points),
    or of each century by `trace` and `trace_ii`, (121, 12, points). `model` is one of MODELS.
    Land that lay under ice is blank in the model; there and then the change is that of the land around it."""
    if model not in MODELS:
        raise ValueError(f"no climate named {model}: {', '.join(MODELS)}")
    raw = raw or Raw.default()
    if model == "trace":
        return _trace_changes(x, y, raw)
    if model == "trace_ii":
        return _trace_ii_changes(x, y, raw)
    if model in BRIDGE_SETS:
        return _raw_changes(x, y, raw, model)
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    la, lo, v = _snapshots(raw)
    has = np.all([(np.abs(np.nan_to_num(a, nan=1e20)) < 1e10).all(1) for a in v.values()], 0)  # (13, latitudes, longitudes)
    ga, go = np.meshgrid(la, lo, indexing="ij")
    dt, wet = modern_step(raw, x, y)
    out, land, w = [], None, None
    for m in range(len(KYR)):
        if land is None or not np.array_equal(has[0] & has[m], land):
            land = has[0] & has[m]
            w = _weights(*Transformer.from_crs(4326, 27700, always_xy=True).transform(go[land], ga[land]), x, y)
        now, then = ({n: a[k][:, land] @ w for n, a in v.items()} for k in (0, m))
        warm = then["temperature"] - now["temperature"] + dt
        rain = then["precipitation"] / now["precipitation"] * wet
        a, b = (grass_evaporation(t, c["relative_humidity"], c["cloudiness"], c["wind_speed"], lat) for t, c in ((then["temperature"], then), (now["temperature"] - dt, now)))
        out.append((warm, rain, a / b))
    got = (np.stack(k) for k in zip(*out, strict=True))
    return tuple(fine_dates(v) if model == "hadcm3_fine" else v for v in got)


def lattice(bounds, raw: Raw | None = None, model: str = "hadcm3"):
    """`changes` on points COARSE_M apart over `bounds`, (3, dates, 12, points north, points east), from the south-west corner. Points at sea beyond the model's
    land take the nearest that has any."""
    gx, gy = (np.arange(a, b + COARSE_M, COARSE_M, float) for a, b in ((bounds[0], bounds[2]), (bounds[1], bounds[3])))
    x, y = (v.ravel() for v in np.meshgrid(gx, gy))
    with np.errstate(invalid="ignore"):
        v = np.stack([a.reshape(*a.shape[:2], len(gy), len(gx)) for a in changes(x, y, raw, model)])
    near = distance_transform_edt(~np.isfinite(v).all((0, 1, 2)), return_distances=False, return_indices=True)
    return v[..., near[0], near[1]]


def _between(v, age: float):
    """What lies between the two dates on either side of `age`, in a straight line. `v` runs from now to LAST_BP in even steps."""
    step = LAST_BP / (len(v) - 1)
    j = min(int(age // step), len(v) - 2)
    a = age / step - j
    return v[j] * (1 - a) + v[j + 1] * a


def _spread(months, x, y, corner):
    """Twelve months on a `lattice`, read at points."""
    at = [(np.asarray(y) - corner[1]) / COARSE_M, (np.asarray(x) - corner[0]) / COARSE_M]
    return np.array([map_coordinates(m, at, order=1, mode="nearest") for m in months])


class Past:
    """wold's averages, (..., places, 12) by name, moved to any age in years before 1950. The changes are worked out at each point, or read off
    a `lattice` whose south-west corner is `corner`."""

    def __init__(self, now: dict, x, y, coarse=None, corner=(0.0, 0.0), model: str = "hadcm3"):
        self.now = now
        if coarse is None:
            self.warm, self.rain, self.pet = changes(x, y, model=model)
        else:
            self.warm, self.rain, self.pet = (np.array([_spread(a, x, y, corner) for a in v]) for v in coarse)

    def at(self, age: float) -> dict:
        warm, rain, pet = (_between(v, age).T for v in (self.warm, self.rain, self.pet))
        return {"tas": self.now["tas"] + warm, "pr": self.now["pr"] * rain, "pet": self.now["pet"] * pet}



EVAPORATION = ("warmth", "sun")


def box(store, bounds, raw: Raw | None = None, model: str = "hadcm3", evaporation: str = "warmth"):
    """`at(age)` for every cell of a box of a store, (rows, columns, 12) by name from the north-west corner: the store's own averages moved by the changes of
    that age. The changes are read off points on whole multiples of COARSE_M, so that a box at any cell size has those of the country around it.
    `evaporation`: today's, which the changes multiply: "warmth", the store's, or "sun", from sun, damp, wind and warmth. Those are carried
    to land the Met Office's grids do not reach, coast and drowned ground, by the heights of a national `store`; `at.carried` says how many cells had to be. Today's sun stands for every age's."""
    if evaporation not in EVAPORATION:
        raise ValueError(f"evaporation is one of {', '.join(EVAPORATION)}, not {evaporation!r}")
    tile = fetch(bounds, "open", store)
    rows, columns = tile.grid.shape
    x, y = np.meshgrid(tile.grid.xmin + (np.arange(columns) + 0.5) * tile.grid.res, tile.grid.ymax - (np.arange(rows) + 0.5) * tile.grid.res)
    low, high = (np.floor(np.array(bounds[:2]) / COARSE_M) * COARSE_M, np.ceil(np.array(bounds[2:]) / COARSE_M) * COARSE_M)
    coarse = lattice((*low, *high), raw, model)
    today, carried = tile.fields["pet"], 0
    if evaporation == "sun":
        raw, land, high = raw or Raw.default(), np.isfinite(today).all(-1), np.nan_to_num(tile.fields["elevation"].astype(float))
        by_sun = sunny(raw, tile.grid, high)
        off = land & ~np.isfinite(by_sun).all(-1)
        if carried := int(off.sum()):
            by_sun[off] = sunny(raw, tile.grid, high, carry=fetch(BRITAIN, "open", store).fields["elevation"])[off]
        if lost := int((land & ~np.isfinite(by_sun).all(-1)).sum()):
            raise ValueError(f"no evaporation by the sun on {lost} of {land.sum()} land cells")
        today = by_sun

    def at(age: float) -> dict:
        warm, rain, pet = (_spread(_between(v, age), x.ravel(), y.ravel(), low).T.reshape(rows, columns, 12) for v in coarse)
        return {"tas": tile.fields["tas"] + warm, "pr": tile.fields["pr"] * rain, "pet": today * pet}

    at.carried = carried
    return at
