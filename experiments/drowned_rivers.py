"""The great rivers of the land the sea drowned, from the heights of today's sea floor (drowned_rivers.yaml).

uv run --with matplotlib python experiments/drowned_rivers.py OUT_DIR DROWNED_STORE USUAL_STORE [AGE=11700]     a minute; WOLD_RAW_PATH set. Writes rivers.npz and rivers.png"""

import sys
from pathlib import Path

import numpy as np
import pyflwdir
import rasterio
from pyflwdir import dem
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from wold.history.coast import FLOOR
from wold.history.sea import levels
from wold.sources import Raw
from wold.store import fetch, load_manifest

WEST, SOUTH, EAST, NORTH, RES = -100_000, -160_000, 1_010_000, 1_230_000, 1000  # beyond the grid on every side, to hold the Channel and the Rhine's mouth
START = {"Thames": (560, 178), "Rhine": (860, 238), "Meuse": (850, 188), "Humber": (500, 425), "Wash": (565, 350), "Seine": (580, -48)}  # km, where each is followed from
DOVER = ((600, 690), 145)
BANK_KM, LEAST_KM2, NEAR_KM = 5, 1000, 5
IN = {"Rhine": (6.15, 51.85, 160_000), "Meuse": (6.0, 51.4, 30_000), "Seine": (2.35, 48.85, 60_000)}  # where each comes in, and km2 above


def heights(raw: Raw, age: float, tilt: bool = True) -> np.ndarray:
    """Ground over the sea of the time, m, on squares of 1 km."""
    z = np.full(((NORTH - SOUTH) // RES, (EAST - WEST) // RES), np.nan, "f4")
    with rasterio.open(raw.find(FLOOR)) as f:
        reproject(rasterio.band(f, 1), z, dst_crs="EPSG:27700", dst_transform=rasterio.transform.from_origin(WEST, NORTH, RES, RES), resampling=Resampling.average, dst_nodata=np.nan)
    y, x = np.mgrid[NORTH - RES / 2 : SOUTH : -RES, WEST + RES / 2 : EAST : RES]
    lv = levels(raw, x.ravel(), y.ravel())
    k = int(age // 1000)
    sea = (lv[k] * (1 - age / 1000 + k) + lv[k + 1] * (age / 1000 - k)).reshape(z.shape)
    return z - (sea if tilt else np.nanmedian(sea[(z > -80) & (z < 0)]))


def rivers(z: np.ndarray, bank_km: float = BANK_KM) -> tuple[np.ndarray, np.ndarray, pyflwdir.FlwdirRaster]:
    """km2 above each square and which squares are land, with banks off and trenches filled."""
    n = int(bank_km) | 1
    bare = ndimage.grey_opening(np.nan_to_num(z, nan=-9999), size=(n, n)) if n > 1 else np.nan_to_num(z, nan=-9999)
    under = bare < 0
    lab, _ = ndimage.label(under, np.ones((3, 3)))
    sea = lab == np.bincount(lab[under]).argmax()
    ground = np.where(sea, -9999, bare).astype("f4")
    d8 = dem.fill_depressions(ground, nodata=-9999.0, outlets="edge")[1]
    flw = pyflwdir.from_array(d8, ftype="d8", check_ftype=False)
    area = np.ones(z.shape)
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    for lon, lat, km2 in IN.values():
        x, y = to.transform(lon, lat)
        area[int((NORTH - y) // RES), int((x - WEST) // RES)] += km2
    return np.where(sea, 0, flw.accuflux(np.where(sea, 0, area))), ~sea, flw


def near(of: np.ndarray, to: np.ndarray, km: float = NEAR_KM) -> np.ndarray:
    return of & (ndimage.distance_transform_edt(~to) <= km)


def course(at: tuple[float, float], area, land, flw) -> np.ndarray:
    """Easting and northing in km down from the largest river within 8 km of `at`, to the sea."""
    r, c = int(NORTH / 1e3 - at[1]), int(at[0] - WEST / 1e3)
    near_by = area[r - 8 : r + 9, c - 8 : c + 9]
    i, j = np.unravel_index(near_by.argmax(), near_by.shape)
    k, way = (r - 8 + i) * area.shape[1] + c - 8 + j, []
    while land.flat[k] and (not way or way[-1] != k):
        way.append(k)
        k = flw.idxs_ds[k]
    way = np.array(way)
    return np.stack([WEST / 1e3 + way % area.shape[1] + 0.5, NORTH / 1e3 - way // area.shape[1] - 0.5], 1)


def draws(z: np.ndarray, flat: np.ndarray, n: int = 20):
    """The same rivers with each choice taken otherwise."""
    for bank in (3, 8):
        yield f"banks {bank} km", *rivers(z, bank)
    yield "no tilt", *rivers(flat)
    rng = np.random.default_rng(1170)
    for i in range(n):
        noise = ndimage.gaussian_filter(rng.normal(size=z.shape), 20 / 2.355)
        yield f"heights {i}", *rivers(z + 3 * noise / noise.std())


def main(out: str, store: str, today_store: str, age: str = "11700") -> None:
    raw, out = Raw.default(download=False), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z, flat = heights(raw, float(age)), heights(raw, float(age), tilt=False)
    area, land, flw = rivers(z)
    today = np.nan_to_num(heights(raw, 0.0), nan=-1) > 0
    river = area >= LEAST_KM2
    bounds = load_manifest(store, "open")["bounds"]
    was, now = (np.nan_to_num(fetch(bounds, "open", s).fields["site_fraction[class]"])[..., 1:].sum(-1) > 0 for s in (store, today_store))
    top, left = int((NORTH - bounds[3]) // RES), int((bounds[0] - WEST) // RES)
    ours = np.zeros(z.shape, bool)  # squares wold's store holds as drowned
    ours[top : top + was.shape[0], left : left + was.shape[1]] = was & ~now
    drowned = river & ~today
    count = np.zeros(z.shape)
    got = list(draws(z, flat))
    for name, a, _, _ in got:
        hit = near(drowned, a >= LEAST_KM2)
        count += hit
        if not name.startswith("heights"):
            print(f"{name:14} {hit.sum() / drowned.sum():.0%} of drowned river km within {NEAR_KM} km")
    known = count / len(got)
    for name, what in (("whole map", drowned), ("wold's store", drowned & ours)):
        for least in (LEAST_KM2, 10_000):
            q = what & (area >= least)
            print(f"{name}: {q.sum()} km of river of {least} km2 or more, known in 8 draws of 10: {(known[q] >= 0.8).mean():.0%}")
    for name, at in START.items():
        base = course(at, area, land, flw)
        ways = [course(at, *g[1:]) for g in got]
        ends = np.array([w[-1] for w in ways])
        dover = [bool(((np.abs(w[:, 1] - DOVER[1]) < 1) & (w[:, 0] > DOVER[0][0]) & (w[:, 0] < DOVER[0][1])).any()) for w in (base, *ways)]
        apart = np.hypot(*(ends - base[-1]).T)
        print(f"{name:7} {len(base)} squares, mouth at {base[-1].round()}; past Dover {'yes' if dover[0] else 'no'}, and in {sum(dover[1:])} of {len(ways)} draws; mouth within 20 km in {(apart <= 20).sum()}, middle draw {np.median(apart):.0f} km off, furthest {apart.max():.0f}")
    np.savez_compressed(out / "rivers.npz", area=area.astype("f4"), known=np.where(drowned, known, np.nan).astype("f4"), land=land, today=today, z=z.astype("f4"), bounds=np.array([WEST, SOUTH, EAST, NORTH]))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 13), dpi=110)
    back = np.where(today, 2, np.where(land, 1, 0))
    ax.imshow(back, extent=(WEST / 1e3, EAST / 1e3, SOUTH / 1e3, NORTH / 1e3), cmap=matplotlib.colors.ListedColormap(["#dfe9f2", "#efe9d8", "#d3d0c8"]), interpolation="nearest")
    r, c = np.nonzero(drowned)
    ax.scatter(WEST / 1e3 + c + 0.5, NORTH / 1e3 - r - 0.5, s=1 + 1.6 * np.log10(area[drowned] / LEAST_KM2) ** 2, c=np.where(known[drowned] >= 0.8, "#14508f", "#e08a3c"), linewidths=0)
    r, c = np.nonzero(river & today)
    ax.scatter(WEST / 1e3 + c + 0.5, NORTH / 1e3 - r - 0.5, s=0.6, c="#8a8a8a", linewidths=0)
    ax.set_title(f"Rivers of 1,000 km² and more, {int(float(age)):,} years ago: blue where 8 draws in 10 agree, orange where not", fontsize=11)
    fig.savefig(out / "rivers.png", bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:])
