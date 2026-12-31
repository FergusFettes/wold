"""wold's fields as xarray datasets, with places, months and kinds of ground named, and as GeoTIFF for a map program."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from affine import Affine

from .contract import LivingGround
from .engine import Engine
from .engine.params import SQUARE_M
from .engine.site import read_cells
from .engine.squares import squares
from .sources.climate import USUAL
from .store import Tile, fetch, load_manifest

NATIONAL = "EPSG:27700"
SETTLED = 10  # years of the average climate, until the water no longer remembers how it began


def _edges(west: float, north: float, res: float, shape: tuple[int, int]) -> dict:
    """The middles of the cells."""
    return {"y": north - (np.arange(shape[0]) + 0.5) * res, "x": west + (np.arange(shape[1]) + 0.5) * res}


def _dataset(fields: dict[str, np.ndarray], kinds: list[str], first: tuple[str, ...], where: dict, said: dict, about: dict | None = None) -> xr.Dataset:
    """`first`: the names of the leading axes. After them may come one for the kinds of ground, one for months, or both in that order."""
    if len(kinds) == 12:
        raise ValueError("twelve kinds of ground cannot be told from twelve months")
    out, more = {}, {(): (), (len(kinds),): ("class",), (12,): ("month",), (len(kinds), 12): ("class", "month")}
    for name, v in fields.items():
        v = np.asarray(v)
        rest = v.shape[len(first) :]
        axes = more.get(rest, tuple(f"{name}_{i}" for i in range(len(rest))))
        info = (about or {}).get(name, {})
        out[name] = (first + axes, v, {k: info[k] for k in ("units", "status", "confidence") if info.get(k) is not None})
    used = {d for dims, *_ in out.values() for d in dims}
    names = {"class": list(kinds), "month": np.arange(1, 13)}
    return xr.Dataset(out, {k: v for k, v in (names | where).items() if k in used}, said)


def tiles(store: str | Path, bounds: Sequence[float] | None = None, profile: str = "open", groups: tuple[str, ...] | None = None) -> xr.Dataset:
    """A box of a store, on disk or on the web, as a dataset over (y, x), `class` and `month`; the whole store without `bounds`. Only the blocks it touches are read. The licence and the
    credits it asks for are in `attrs`."""
    bounds = load_manifest(store, profile)["bounds"] if bounds is None else bounds
    return of_tile(fetch(bounds, profile, store, groups))


def of_tile(tile: Tile) -> xr.Dataset:
    """What `fetch` gave, as a dataset."""
    m, g = tile.manifest, tile.grid
    fields = {k.removesuffix("[class]") + "_by_class" * k.endswith("[class]"): v for k, v in tile.fields.items()}
    about = {k.removesuffix("[class]") + "_by_class" * k.endswith("[class]"): v for k, v in m["fields"].items()}
    said = {"crs": g.crs, "res_m": g.res, "licence": str(m.get("licence", {}))}
    return _dataset(fields, [c["name"] for c in tile.classes], ("y", "x"), _edges(g.xmin, g.ymax, g.res, g.shape), said, about)


def average_water(store: str | Path, bounds: Sequence[float] | None = None, profile: str = "open", evaporation: str = USUAL) -> xr.Dataset:
    """From a store to its water in one call: `water_depth`, m under the surface, by kind of ground and month, `wetness` and `index` (water drawn over water wanted) by kind of ground, in
    the store's average year under closed crowns. Cells under 1 km are worked as the squares they lie in. No river net and no trees: for those use `MapGround`.
    `evaporation`: "warmth" or "sun" (sources.climate.EVAPORATION)."""
    m = load_manifest(store, profile)
    bounds = m["bounds"] if bounds is None else bounds
    tile = fetch(bounds, profile, store)
    f, g, dry = tile.fields, tile.grid, [not c["treeless"] for c in tile.classes]
    share = np.nan_to_num(f["site_fraction[class]"])[..., dry].sum(-1)
    at = np.nonzero((share > 0) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["elevation"]))
    if not len(at[0]):
        raise ValueError("no land with a climate in this box")
    places, fields = read_cells(store, bounds, *at, profile, evaporation=evaporation)
    climate, lay = {k: np.asarray(fields[k], float) for k in ("tas", "pr", "pet")}, lambda v: v
    if g.res < SQUARE_M:
        whole = squares(places, share[at], bounds, g.res, *at)
        places, lay, climate = whole.places, whole.lay, {k: whole.climate(v) for k, v in climate.items()}
    engine = Engine(places, ["simple"], ["simple"], ["on"])
    for _ in range(SETTLED):
        year = engine.year({k: v[None] for k, v in climate.items()})
    out, ground = {}, np.nan_to_num(f["site_fraction[class]"][at]) > 0
    for k, v in year.items():
        v = lay(v)[0]
        out[k] = np.full((*g.shape, *v.shape[1:]), np.nan, "f4")
        out[k][at] = np.where(ground.reshape(ground.shape + (1,) * (v.ndim - 2)), v, np.nan)
    said = {"crs": g.crs, "res_m": g.res, "licence": str(m.get("licence", {}))}
    about = {"water_depth": {"units": "m"}, "wetness": {"units": "1"}, "index": {"units": "1"}}
    return _dataset(out, [c["name"] for c in tile.classes], ("y", "x"), _edges(g.xmin, g.ymax, g.res, g.shape), said, about)


def of_run(ground: LivingGround, fields: dict[str, np.ndarray], years: range | None = None) -> xr.Dataset:
    """What a ground's `forcing` gave for `years`, or its `static` or `ground` without years, as a dataset. With places on the National Grid if the ground says where it lies (`corner`)."""
    corner = getattr(ground, "corner", None)
    where = {} if corner is None else _edges(*corner, ground.grid.shape)
    said = {} if corner is None else {"crs": NATIONAL, "res_m": corner[2]}
    first = ("y", "x") if years is None else ("year", "y", "x")
    return _dataset(fields, [c.name for c in ground.classes], first, where | ({} if years is None else {"year": np.asarray(years)}), said)


def to_geotiff(field: xr.DataArray, path: str | Path, crs: str | None = None) -> None:
    """One field for a map program: a band for each step of its other axes, each named by what it holds. `crs` if the field comes from a dataset whose `attrs` have it: `to_geotiff(ds.water_depth, "a.tif", ds.crs)`."""
    crs = crs or field.attrs.get("crs")
    if crs is None or not {"x", "y"} <= set(field.coords):
        raise ValueError("a map needs `crs`, and a field that says where it lies: x and y")
    x, y = (field[k].to_numpy() for k in ("x", "y"))
    if len(x) < 2 and len(y) < 2:
        raise ValueError("one cell does not say how wide it is")
    res = float(x[1] - x[0] if len(x) > 1 else y[0] - y[1])
    if not all(np.allclose(np.diff(v), step) for v, step in ((x, res), (y, -res))):
        raise ValueError("the cells must be square and evenly spaced, north up")
    more = [str(d) for d in field.dims if d not in ("y", "x")]
    flat = field.transpose(*more, "y", "x")
    a = flat.to_numpy().astype("float32").reshape(-1, len(y), len(x))
    with rasterio.open(path, "w", driver="COG", dtype="float32", count=len(a), width=len(x), height=len(y), crs=crs, transform=Affine(res, 0, x[0] - res / 2, 0, -res, y[0] + res / 2), nodata=np.nan, compress="DEFLATE") as dst:
        for i, at in enumerate(np.ndindex(flat.shape[:-2])):
            dst.write(a[i], i + 1)
            dst.set_band_description(i + 1, ", ".join([str(field.name or "field"), *(f"{d} {flat[d].to_numpy()[k] if d in flat.coords else k}" for d, k in zip(more, at, strict=True))]))
