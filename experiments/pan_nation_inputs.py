"""What a run of bogs reads, made from open files alone, where the Met Office's grids are not on the machine (pan_nation.yaml).

uv run python experiments/pan_nation_inputs.py air FOLDER AIR.npz          wind of CHELSA v2.1; damp, wind and evaporation asked at the stations of COSMOS-UK; sunshine of nine regions; a minute
uv run python experiments/pan_nation_inputs.py step                        out/modern-step.npz from the Met Office's monthly series of nine regions
uv run python experiments/pan_nation_inputs.py inputs STORE LINES AIR.npz IN.npz     needs Beyer's snapshots, as history.climate names them"""

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from wold.grid import Grid
from wold.history.climate import STEP, lattice
from wold.history.guard import BRITAIN
from wold.history.nation import FLOODPLAIN, KEYS
from wold.history.start import places
from wold.sources import Raw, rasters
from wold.sources.climate import CHELSA, DAYS, day_length, extraterrestrial, penman_monteith, steam
from wold.store import fetch

SERIES = "https://www.metoffice.gov.uk/pub/data/weather/uk/climate/datasets/{}/date/{}.txt"
MIDDLES = {  # assumed: the middle of each of the Met Office's regions, km east and north. A square takes the nearest
    "Scotland_N": (240, 880), "Scotland_E": (330, 760), "Scotland_W": (240, 640), "England_E_and_NE": (450, 480), "England_NW_and_N_Wales": (330, 420),
    "Midlands": (420, 290), "East_Anglia": (590, 280), "England_SW_and_S_Wales": (290, 160), "England_SE_and_Central_S": (500, 150),
}


STATION = ("ta", "rh", "ws", "pe", "precip")
LEFT = ("PLYNL", "MOORH")  # beside places whose water is kept shut: not asked for
TO_2M = 0.748  # wind at 2 m over that at 10 (FAO-56, eq. 47)


def series(name: str, region: str) -> np.ndarray:
    """Year, then twelve months, of one of the Met Office's regions."""
    text = urllib.request.urlopen(urllib.request.Request(SERIES.format(name, region), headers={"User-Agent": "wold"}), timeout=60).read().decode()
    return np.array([[float(v) for v in line.split()[:13]] for line in text.splitlines() if line[:4].isdigit() and len(line.split()) > 13])


def thirty(rows, first: int) -> np.ndarray:
    on = (rows[:, 0] >= first) & (rows[:, 0] < first + 30)
    assert on.sum() == 30
    return rows[on, 1:].mean(0)


def region(e, n) -> np.ndarray:
    return cKDTree(np.array(list(MIDDLES.values())) * 1000.0).query(np.stack([np.ravel(e), np.ravel(n)], 1))[1]


def step() -> None:
    e, n = np.meshgrid(np.arange(2500, 660_000, 5000.0), np.arange(2500, 1_230_000, 5000.0))
    which, out = region(e, n), {"e": e, "n": n}
    for name, called in (("tas", "Tmean"), ("rainfall", "Rainfall")):
        rows = [series(called, r) for r in MIDDLES]
        for first in (1901, 1981):
            table = np.array([thirty(q, first) for q in rows])
            print(name, first, dict(zip(MIDDLES, table.mean(1).round(2).tolist(), strict=True)))
            out[f"{name}_{first}"] = table[which].T.reshape(12, *e.shape)
    STEP.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STEP, **out)


def air(folder: str, out: str) -> None:
    import height_evaporation

    folder, grid = Path(folder), Grid("EPSG:27700", 1000.0, *BRITAIN)
    folder.mkdir(parents=True, exist_ok=True)

    def wind(m):
        to = folder / f"wind-{m:02d}.tif"
        if not to.exists():
            rasters.crop_remote(f"{CHELSA}/sfcWind/CHELSA_sfcWind_{m:02d}_1981-2010_V.2.1.tif", grid, to)
        return rasters.read(to, grid, "average", nodata=(65535,), scale=0.001)

    with ThreadPoolExecutor(6) as pool:
        blows = np.stack(list(pool.map(wind, range(1, 13))), -1)
    sites = [q["id"] for q in json.loads(height_evaporation.ask(height_evaporation.BASE))["features"] if q["id"] not in LEFT]

    def one(name):
        got = height_evaporation.monthly(name, folder, STATION)
        if got is None:
            return None
        where = json.loads((folder / f"{name}.json").read_text())["coverages"][0]["domain"]["axes"]
        return [where[k]["values"][0] for k in "xyz"], np.array([np.nanmean(got[k], 0) if np.isfinite(got[k]).any() else np.full(12, np.nan) for k in STATION])

    with ThreadPoolExecutor(4) as pool:
        got = [v for v in pool.map(one, sites) if v is not None and np.isfinite(v[1]).all()]
    np.savez_compressed(out, wind=blows.astype("f4"), lonlat_high=np.array([v[0] for v in got]), station=np.array([v[1] for v in got]), hours=np.array([thirty(series("Sunshine", r), 1981) for r in MIDDLES]))
    print(f"{len(got)} stations with every month")


def by_sun(f, more, r, c) -> np.ndarray:
    """`penman_monteith` on the store's warmth and daily range. Sunshine: the store's, set to the Met Office's hours by region and month. Wind: CHELSA's, times one number a month
    from the stations. Damp: the mean of two, dew at the day's lowest warmth, and the stations' damp by height and rain, neither carried past the highest and wettest station."""
    e, n = c * 1000.0 + 500, (1229 - r) * 1000.0 + 500
    lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(e, n)[1]
    tas, dtr, light = (f[k][r, c].astype(float) for k in ("tas", "dtr", "rsds"))
    high, rain = f["elevation"][r, c].astype(float), np.log(f["pr"][r, c].sum(1))
    hours, where = np.clip((light / extraterrestrial(lat) - 0.25) / 0.5, 0, 1) * day_length(lat) * DAYS, region(e, n)
    hours *= (more["hours"] / np.array([hours[where == i].mean(0) for i in range(len(MIDDLES))]))[where] / DAYS
    has = np.argwhere(np.isfinite(more["wind"]).all(-1))
    wind = more["wind"][tuple(has[cKDTree(has).query(np.c_[r, c])[1]].T)]
    x, y, z = more["lonlat_high"].T
    s = {k: more["station"][:, i] for i, k in enumerate(STATION)}
    at = cKDTree(np.c_[e, n]).query(np.array(Transformer.from_crs(4326, 27700, always_xy=True).transform(x, y)).T)[1]
    fit = np.linalg.lstsq(np.c_[np.ones(len(z)), z, rain[at]], s["rh"], rcond=None)[0]
    damp = np.clip(np.c_[np.ones(len(r)), np.minimum(high, z.max()), np.minimum(rain, rain[at].max())] @ fit, 50, 97) / 100 * steam(tas)
    wind = wind * (s["ws"] / TO_2M).mean(0) / wind[at].mean(0)
    out = {k: penman_monteith(tas, dtr, hours, v, wind, lat, high) for k, v in (("dew", steam(tas - dtr / 2)), ("stations", damp), ("both", (steam(tas - dtr / 2) + damp) / 2))}
    year, own = f["pr"][r, c].sum(1), f["pet"][r, c].sum(1)
    asked = (s["pe"] * DAYS).sum(1)
    for k, v in out.items():
        a = v.sum(1)
        bands = [a[at][(z >= lo) & (z < hi)].sum() / asked[(z >= lo) & (z < hi)].sum() for lo, hi in ((-99, 100), (100, 200), (200, 999))]
        print(f"damp by {k}: mm a year (by warmth) under 800 mm of rain, to 1500, over", [f"{a[q].mean():.0f} ({own[q].mean():.0f})" for lo, hi in ((0, 800), (800, 1500), (1500, 9999)) for q in [(year >= lo) & (year < hi)]], "| over the stations' own year, by height", np.round(bands, 2).tolist(), f"spread {(a[at] / asked).std():.3f}")
        # Same summary as height_evaporation.py, though these stations also set wind and damp.
        ratio = a[at] / asked
        groups = (z < 100, (z >= 100) & (z < 200), (z >= 200) & (z < 300), z >= 300)
        medians = [round(float(np.median(ratio[g])), 2) if g.any() else None for g in groups]
        print(f"damp by {k}: median ratios below 100, 200, 300 m and above {medians}, log spread {np.std(np.log(ratio)):.3f}")
    return out["both"]


def inputs(store: str, lines: str, path: str, out: str) -> None:
    f, more = fetch(BRITAIN, "open", store).fields, np.load(path)
    share = f["site_fraction[class]"]
    at = np.argwhere(np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (share[..., 1:].sum(-1) > 0))
    p, k = places(store, at[:, 0], at[:, 1], lines)
    sun = by_sun(f, {n: more[n] for n in more.files}, *at.T)
    assert np.isfinite(sun).all()
    with np.load(Path(__file__).with_name("peat_sample.npz")) as q:
        assert (at[q["square"]] == q["at"]).all()
    np.savez_compressed(out, at=at, **{f"p_{n}": getattr(p, n) for n in KEYS}, **{f"k_{n}": v.astype("f4") for n, v in k.items()}, k_sun=sun.astype("f4"),
                        change=lattice(BRITAIN, Raw.default(download=False)), floodplain=np.nan_to_num(share[at[:, 0], at[:, 1], FLOODPLAIN]))
    print(f"{len(at):,} squares")


if __name__ == "__main__":
    {"air": air, "step": step, "inputs": inputs}[sys.argv[1]](*sys.argv[2:])
