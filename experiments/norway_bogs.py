"""Bogs of southern Norway by the rule tried on Britain, grown before any map of Norway's mires is opened (norway_bogs.yaml).

uv run python experiments/norway_bogs.py ground COUNTRIES.zip GROUND.npz [BLOCKS]     squares, heights and slopes: Kartverket's terrain by its open coverage service. Natural Earth's countries at 1:10m
uv run python experiments/norway_bogs.py air GROUND.npz FOLDER BEYER.nc IN.npz        CHELSA v2.1 climate, and its change since the ice
uv run python experiments/norway_bogs.py check BRITAIN_IN.npz STORE FOLDER            the same sum for evaporation on Britain, against the one its bogs were grown with
uv run python experiments/norway_bogs.py grow IN.npz OUT.npz PROCESSES SEEDS ARM ...  ARM as in thin_floor.py
uv run python experiments/norway_bogs.py told IN.npz OUT.npz FORECAST.npz             the share of each square that is bog, and the two rivals
uv run python experiments/norway_bogs.py score FORECAST.npz MIRES.npz                 once, when the map may be opened

No mire, soil or vegetation map of Norway is read here. The score is a later step, by a map that is asked for first."""

import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import peat_sample
import pit_layer
import thin_floor
from bog_set import CLOGS, SIDE
from finer_peat import right
from peat_early import Sloping
from pyproj import Transformer

from wold import habitat
from wold.engine import Places
from wold.engine.core import _look
from wold.engine.held import PERCH_DEPTH_M
from wold.grid import YEAR_DAYS, Grid
from wold.history import climate, nation, peat
from wold.sources import rasters
from wold.sources.climate import CHELSA, day_length, extraterrestrial, penman_monteith, steam, thornthwaite
from wold.sources.ground import ROCK_UNITS, flows

CRS, SOUTH_OF, RES, BLOCK, MARGIN = "EPSG:25833", 66.56, 50, 10_000, 5000  # up to the Arctic Circle; the margin is `habitat`'s farthest way to a channel
EACH, SEED = 8, 0  # squares a block
OCEANIC_MM = 1000  # mm of rain a year, over which blanket bog could lie
TERRAIN = "https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833?service=WCS&version=1.0.0&request=GetCoverage&coverage=nhm_dtm_topo_25833&crs=" + CRS + "&bbox={},{},{},{}&width={}&height={}&format=GeoTIFF"
ROCK, TEXTURE = "gneiss_migmatite", "sandy_loam"  # one rock and its soil for the whole country, without drift: Norway's own maps are not read
OVER = np.array([1.4, 1.15, 1.12, 1.08, 1.08, 1.07, 1.07, 1.08, 1.14, 1.24, 1.34, 1.41])  # by month, how far `by_sun` lies over the evaporation Britain's bogs were grown with, on their squares (`check`)
CHANGE_BOX = (56, 70, 2, 18)  # degrees south, north, west and east, of the snapshots


def land(countries):
    import geopandas as gpd

    g = gpd.read_file(f"zip://{countries}")
    return g[g["ADMIN"] == "Norway"].to_crs(CRS).geometry.union_all()


def heights(x, y):
    """Terrain of a block with its margin, north row first; nan at sea and beyond the survey."""
    import rasterio

    box, n = (x - MARGIN, y - MARGIN, x + BLOCK + MARGIN, y + BLOCK + MARGIN), (BLOCK + 2 * MARGIN) // RES
    for left in reversed(range(4)):
        try:
            with urllib.request.urlopen(TERRAIN.format(*box, n, n), timeout=120) as got, rasterio.MemoryFile(got.read()) as kept, kept.open() as f:
                z = f.read(1).astype(float)
                return np.where((z == f.nodata) | (z < -50) | (z > 3000), np.nan, z) if f.nodata is not None else np.where((z < -50) | (z > 3000), np.nan, z)
        except (rasterio.errors.RasterioIOError, OSError):
            if not left:
                raise
            time.sleep(3)


def cut(z):
    """Five parts of each square of the block, as steep_hollows.py cuts them, and its height and share of land. Water is what lies level."""
    from scipy.ndimage import maximum_filter, minimum_filter

    level = maximum_filter(maximum_filter(np.nan_to_num(z), 3) - minimum_filter(np.nan_to_num(z), 3) < 0.1, 3)  # lakes lie within some cm in the survey; the outer filter gives back their shores
    water = level | (np.nan_to_num(z) <= 0)
    z = np.where(np.nan_to_num(z) <= 0, np.nan, z)
    channel = habitat.hollows(z, water, np.zeros_like(water), habitat.drained_km2(z, RES), RES)
    free, f, m = np.where(water, 0.0, 1.0), 1000 // RES, MARGIN // 1000
    got = habitat.fifths(z, free, channel, RES, f)
    inner = slice(m, m + BLOCK // 1000)
    mean = lambda v: v.reshape(v.shape[0] // f, f, -1, f).mean((1, 3))[inner, inner]  # noqa: E731
    tan = np.hypot(*np.gradient(np.where(np.isfinite(z), z, 0.0), RES))
    return [got[k][inner, inner] for k in ("part_to_hollow", "part_drain", "part_slope")], mean(np.nan_to_num(z)), mean(free * np.isfinite(z)), mean(tan)


def ground(countries, out, blocks="240"):
    from shapely import contains_xy, prepare

    shape = land(countries)
    prepare(shape)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(-100_000, 1_120_000, BLOCK), np.arange(6_440_000, 7_500_000, BLOCK)))
    north = Transformer.from_crs(CRS, 4326, always_xy=True).transform(x + BLOCK / 2, y + BLOCK / 2)[1]
    on = np.flatnonzero(contains_xy(shape, x + BLOCK / 2, y + BLOCK / 2) & (north < SOUTH_OF))
    rng = np.random.default_rng(SEED)
    on = rng.permutation(on)[: int(blocks)]
    with ThreadPoolExecutor(6) as pool:
        z = list(pool.map(lambda i: heights(x[i], y[i]), on))
    rows = {k: [] for k in ("x", "y", "block", "way", "drain", "slope", "high", "free", "tan")}
    for i, v in zip(on, z, strict=True):
        parts, high, free, tan = cut(v)
        c, r = (a.ravel() for a in np.meshgrid(np.arange(10), np.arange(10)))
        mx, my = x[i] + c * 1000 + 500, y[i] + BLOCK - r * 1000 - 500
        has = np.flatnonzero(contains_xy(shape, mx, my) & (free[r, c] > 0.2))
        for k in np.sort(rng.permutation(has)[:EACH]):
            for name, a in zip(rows, (mx[k], my[k], i, *(p[r[k], c[k]] for p in parts), high[r[k], c[k]], free[r[k], c[k]], tan[r[k], c[k]]), strict=True):
                rows[name].append(a)
    np.savez_compressed(out, **{k: np.array(v) for k, v in rows.items()})
    print(f"{len(on)} blocks, {len(rows['x']):,} squares; height, m, {np.percentile(rows['high'], [5, 50, 95]).round().tolist()}; mean slope {np.percentile(rows['tan'], [5, 50, 95]).round(3).tolist()}; middle way to a hollow {np.nanmedian(rows['way']):.0f} m; land {np.mean(rows['free']):.2f}")


def chelsa(folder, grid, x, y, name, scale, offset=0.0):
    """Twelve months of CHELSA at points, (points, 12)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def month(m):
        to = folder / f"{name}-{m:02d}.tif"
        if not to.exists():
            part = to.with_suffix(".part.tif")
            rasters.crop_remote(f"{CHELSA}/{name}/CHELSA_{name}_" + ("1981-2010_{:02d}" if name == "rsds" else "{:02d}_1981-2010").format(m) + "_V.2.1.tif", grid, part)
            part.rename(to)
        v = rasters.read(to, grid, "average", nodata=(65535,), scale=scale, offset=offset)
        return v[((grid.ymax - y) // grid.res).astype(int), ((x - grid.xmin) // grid.res).astype(int)]

    with ThreadPoolExecutor(6) as pool:
        return np.stack(list(pool.map(month, range(1, 13))), -1).astype(float)


def by_sun(tas, dtr, light, wind, lat, high):
    """FAO-56 with damp from the day's lowest warmth."""
    hours = np.clip((light / extraterrestrial(lat) - 0.25) / 0.5, 0, 1) * day_length(lat)
    return penman_monteith(tas, dtr, hours, steam(tas - dtr / 2), wind, lat, high)


def check(path, store, folder):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    q = np.load(peat_sample.PICKED)
    f, (r, c), s = fetch(BRITAIN, "open", store).fields, q["at"].T, q["square"]
    x, y = c * 1000.0 + 500, (1229 - r) * 1000.0 + 500
    wind = chelsa(folder, Grid("EPSG:27700", 1000.0, *BRITAIN), x, y, "sfcWind", 0.001)
    lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)[1]
    mine = by_sun(*(f[k][r, c].astype(float) for k in ("tas", "dtr", "rsds")), wind, lat, f["elevation"][r, c].astype(float))
    with np.load(path) as z:
        was, rain = z["k_sun"][s], z["k_pr"][s].sum(1)
    ok = np.isfinite(mine).all(1)
    for lo, hi in ((0, 800), (800, 1500), (1500, 9999)):
        on = ok & (rain >= lo) & (rain < hi)
        print(f"rain {lo} to {hi}: {on.sum()} squares, {mine[on].sum(1).mean():.0f} mm a year here, {was[on].sum(1).mean():.0f} in Britain's run; summer {mine[on][:, 5:8].sum(1).mean():.0f} and {was[on][:, 5:8].sum(1).mean():.0f}")
    print("by month, here over Britain's", np.round(np.median(mine[ok].sum(0) / was[ok].sum(0)), 3), (mine[ok].sum(0) / was[ok].sum(0)).round(2).tolist())


def snapshots(beyer, out):
    """`climate._snapshots` for another box, in its own form."""
    if not Path(out).exists():
        with h5py.File(beyer) as f:
            la, lo, t = f["latitude"][:], f["longitude"][:], f["time"][:]
            i, j = np.flatnonzero((la > CHANGE_BOX[0]) & (la < CHANGE_BOX[1])), np.flatnonzero((lo > CHANGE_BOX[2]) & (lo < CHANGE_BOX[3]))
            k = [int(np.flatnonzero(t == -1000 * v)[0]) for v in climate.KYR]
            v = {n: np.stack([np.stack([f[f"{n}_{m:02d}"][a, i[0] : i[-1] + 1, j[0] : j[-1] + 1] for a in k]) for m in range(1, 13)], 1).astype(float) for n in climate.MODEL}
        np.savez_compressed(out, latitude=la[i], longitude=lo[j], **v)


def air(path, folder, beyer, out):
    g = np.load(path)
    x, y = g["x"].astype(float), g["y"].astype(float)
    lon, lat = Transformer.from_crs(CRS, 4326, always_xy=True).transform(x, y)
    grid = Grid(CRS, 1000.0, *(float(v) for v in (x.min() // 1000 * 1000 - 5000, y.min() // 1000 * 1000 - 5000, x.max() // 1000 * 1000 + 6000, y.max() // 1000 * 1000 + 6000)))
    kelvin = dict(scale=0.1, offset=-273.15)
    tas, low, top = (chelsa(folder, grid, x, y, n, **kelvin) for n in ("tas", "tasmin", "tasmax"))
    pr, light, wind = (chelsa(folder, grid, x, y, n, scale) for n, scale in (("pr", 0.1), ("rsds", 0.001), ("sfcWind", 0.001)))
    ok = np.isfinite(tas + pr + light + wind + low + top).all(1)
    sun, pet = by_sun(tas, top - low, light, wind, lat, g["high"]) / OVER, thornthwaite(tas, lat)
    box = Path(out).with_name("snapshots-norway.npz")
    snapshots(beyer, box)
    e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat)  # the module works on Britain's grid, which only has to be near true to distance
    still = lambda raw, a, b: (np.zeros((12, len(a))), np.ones((12, len(a))))  # noqa: E731  no step from 1901-1930 to today: Britain's comes from the Met Office
    with patch.object(climate, "SNAPSHOTS", box), patch.object(climate, "modern_step", still), np.errstate(invalid="ignore", divide="ignore"):
        change = np.stack(climate.changes(e, n))
    for v in change:  # land with no ice-free land within reach takes the next date that has it
        for k in range(1, len(v)):
            v[k] = np.where(np.isfinite(v[k]), v[k], v[k - 1])
    ok &= np.isfinite(change).all((0, 1, 2))
    np.savez_compressed(out, **{k: g[k][ok] for k in g.files}, lon=lon[ok], lat=lat[ok], tas=tas[ok], pr=pr[ok], pet=pet[ok], sun=sun[ok], change=change[..., ok].astype("f4"))
    say = lambda v: np.percentile(v[ok], [5, 25, 50, 75, 95]).round(1).tolist()  # noqa: E731
    print(f"{ok.sum():,} of {len(ok):,} squares; rain {say(pr.sum(1))}, evaporation by sun {say(sun.sum(1))}, by warmth {say(pet.sum(1))}, year's warmth {say(tas.mean(1))}, warmest month {say(tas.max(1))}")
    print("warmest month against today, 9,000, 6,000 and 3,000 years ago", [round(float(change[0][k, 6][ok].mean()), 2) for k in (9, 6, 3)])


def one(args):
    path, s, fifth, arm, seed = args
    double, soil, closes, *warm = arm.split(":")
    with np.load(path) as z:
        n, one = len(s), np.ones((len(s), 1))
        way = z["way"][s, fifth]
        tan, high = z["drain"][s, fifth] * way, z["high"][s] >= peat_sample.HILL_M
        now = {"tas": z["tas"][s], "pr": z["pr"][s], "pet": z["sun"][s][None]}
        change = z["change"][..., s].astype(float)
    p = Places([str(i) for i in range(n)], ["lower_slope"], one, one * peat.SOIL_M, one * 5.0, one * 0, np.full((n, 1), TEXTURE), bog=np.zeros(n, bool), to_channel=way, slope=tan[:, None], tight=np.full((n, 1), soil == "shut"))
    if soil != "shut":
        p = replace(p, perch=one * PERCH_DEPTH_M, perch_leak=one * float(soil))
    side = np.where(high, thin_floor.HILL_SIDE, float(SIDE))[:, None] * 1000 / _look(p.texture, (2,))[..., 0]
    Working = type("Working", (Sloping,), {"clayey": np.zeros((n, 1), bool), "clogs": CLOGS, "side": side})
    past = climate.Past.__new__(climate.Past)
    past.now, (past.warm, past.rain, past.pet) = now, change
    with patch.object(peat, "Engine", Working):
        bog, lost = peat.bogs(p, past.at, 1, seed=seed, washes=peat.WASHED, closes=float(closes), double_slope=double == "1", warmest=float((warm or ["inf"])[0]), **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def grow(path, out, processes, seeds, *arms):
    with np.load(path) as z:
        there, seeds = np.isfinite(z["way"]) & np.isfinite(z["drain"]), [int(v) for v in seeds.split(",")]
    i, k = np.nonzero(there)
    bits = np.array_split(np.random.default_rng(0).permutation(len(i)), max(1, len(i) // 250))
    bog, t = np.full((len(seeds), len(arms), *there.shape), np.nan, "f4"), time.time()
    jobs = [(a, n, b) for a in range(len(seeds)) for n in range(len(arms)) for b in bits]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (a, n, b), got in zip(jobs, pool.map(one, [(path, i[b], k[b], arms[n], seeds[a]) for a, n, b in jobs]), strict=True):
            bog[a, n][i[b], k[b]] = got
    np.savez_compressed(out, arms=np.array(arms), seeds=np.array(seeds), bog=bog)
    print(f"{len(there):,} squares, {len(i):,} fifths, {time.time() - t:.0f} s; % of fifths with bog, by seed:", {v: [round(100 * float((bog[a, n][i, k] >= peat.BOG_M).mean()), 1) for a in range(len(seeds))] for n, v in enumerate(arms)}, flush=True)


def told(path, out, to):
    z, g = np.load(path), np.load(out)
    spare = z["pr"].sum(1) - z["sun"].sum(1)
    own, below, down = (float(v[0]) for v in flows(np.array([ROCK_UNITS.index(ROCK)]), np.array([0])))
    fall = z["slope"] / (2 * np.nanmean(z["way"], 1)[:, None])
    tight = 1000 * (own * fall + np.minimum(below * fall, down)) < spare[:, None] / YEAR_DAYS
    held = np.where((z["high"] >= peat_sample.HILL_M)[:, None], 1 / (1 + np.exp(-(pit_layer.HELD[0] + pit_layer.HELD[1] * z["slope"]))), 0.0)
    there = np.isfinite(z["way"]) & np.isfinite(z["drain"])
    lies = np.where(tight, 1.0, held) * (np.nan_to_num(g["bog"]) >= peat.BOG_M) * there  # seeds, arms, squares, fifths
    bog, rain = lies.sum(-1) / there.sum(1) * z["free"], z["pr"].sum(1)
    drained = spare - 365_250 * 2.1 * z["tan"] / (2 * 140)
    np.savez_compressed(to, x=z["x"].astype("i4"), y=z["y"].astype("i4"), rain=rain.astype("f4"), warmest=z["tas"].max(1).astype("f4"), wet=(rain - z["pet"].sum(1)).astype("f4"), drained=drained.astype("f4"), bog=bog.astype("f4"), arms=g["arms"])
    on = rain >= OCEANIC_MM
    print(f"tight {100 * tight[there].mean():.0f} % of fifths; {on.sum():,} of {len(on):,} squares have {OCEANIC_MM} mm of rain")
    for n, arm in enumerate(g["arms"]):
        print(f"{arm}: bog, % of ground by seed, all {(100 * bog[:, n].mean(1)).round(1).tolist()}, the wet squares {(100 * bog[:, n, on].mean(1)).round(1).tolist()}; of these by warmest month, seed 0", {f"{a} to {b}": (int(i.sum()), round(100 * float(bog[0, n, i].mean()), 1)) for a, b in ((0, 12), (12, 13.5), (13.5, 14.5), (14.5, 99)) for i in [on & (z["tas"].max(1) >= a) & (z["tas"].max(1) < b)]})


def score(forecast, mires):
    """MIRES holds `share`, 0 to 1, the mapped mire of each square of FORECAST, in its order."""
    z, mire = np.load(forecast), np.load(mires)["share"].astype(float)
    assert mire.shape == z["x"].shape and np.isfinite(mire).all()
    cool = z["warmest"] <= peat.BLANKET_WARMEST
    rivals = {"wettest": z["wet"], "drained by slope": z["drained"], "wettest, cool": np.where(cool, z["wet"], z["wet"] - 1e5), "drained, cool": np.where(cool, z["drained"], z["drained"] - 1e5)}
    block, rng = (z["x"] // 50_000) * 1000 + z["y"] // 50_000, np.random.default_rng(1)
    of = [np.flatnonzero(block == b) for b in np.unique(block)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(1000)]
    wet = z["rain"] >= OCEANIC_MM
    lead = lambda b, i, by: float(np.subtract(*right(b[i], mire[i], by[i]))) if b[i].sum() > 1 else np.nan  # noqa: E731
    for where, on in {f"rain of {OCEANIC_MM} mm or more": wet, "less rain": ~wet}.items():
        i = np.flatnonzero(on)
        print(f"{where}: {len(i):,} squares, {100 * mire[i].mean():.1f} % mire")
        for n, arm in enumerate(z["arms"]):
            for seed, b in enumerate(z["bog"][:, n].astype(float)):
                if b[i].sum() > 1:
                    said = [f"{k} {lead(b, i, v):+.1f} {np.nanpercentile([lead(b, d[on[d]], v) for d in draws], [5, 95]).round(1).tolist()}" for k, v in rivals.items()]
                    print(f"  {arm}, seed {seed}: {100 * b[i].mean():.1f} % bog, {right(b[i], mire[i], z['wet'][i])[0]:.1f} % of it mire, over " + ", ".join(said))
                else:
                    print(f"  {arm}, seed {seed}: no bog")


if __name__ == "__main__":
    {"ground": ground, "air": air, "check": check, "grow": grow, "told": told, "score": score}[sys.argv[1]](*sys.argv[2:])
