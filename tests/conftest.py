"""A small made-up country: raw files in every adapter's real format, over a 20 x 20 km box at
BNG (400000, 400000), plus one Copernicus tile for a box near Davos."""

import io
import json
import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import xarray as xr
from affine import Affine
from pyproj import Transformer
from shapely.geometry import LineString, box

from wold.grid import Grid
from wold.sources import Raw, load_registry

X0, Y0, N = 400_000, 400_000, 20_000
BOX = Grid("EPSG:27700", 1000, X0 + 4000, Y0 + 4000, X0 + 16_000, Y0 + 16_000)


# What each made-up water body is, and so what natural water keeps.
WATERS = {
    "mere": box(X0 + 5200, Y0 + 12_100, X0 + 6100, Y0 + 12_900),
    "reservoir": box(X0 + 8100, Y0 + 14_100, X0 + 8400, Y0 + 14_400),
    "pit": box(X0 + 11_100, Y0 + 7100, X0 + 11_300, Y0 + 7300),
    "canal": box(X0 + 12_010, Y0 + 9000, X0 + 12_030, Y0 + 11_000),
    "river": box(X0 + 9900, Y0 + 9000, X0 + 10_100, Y0 + 10_000),
}


def height(x, y):
    """A valley running south, with a gentle fall, side ridges and a cliff in the east."""
    u = (x - X0 - 10_000) / 1000
    return (5 + (y - Y0) / 1000 * 2 + 6 * u**2 + 3 * np.abs(np.sin((y - Y0) / 1500)) * np.abs(u)
            + 150 * (x > X0 + 14_000))


def tif(path, a, transform, crs, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", dtype=a.dtype, count=1, height=a.shape[0], width=a.shape[1],
                       crs=crs, transform=transform, **kw) as dst:
        dst.write(a, 1)


def shapes(path, layers):
    """{layer path without .shp: GeoDataFrame} -> a zip of shapefiles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / "tmp"
    with zipfile.ZipFile(path, "w") as z:
        for name, g in layers.items():
            f = tmp / f"{name}.shp"
            f.parent.mkdir(parents=True, exist_ok=True)
            g.to_file(f)
            for p in f.parent.glob(f"{f.stem}.*"):
                z.write(p, f"{name}{p.suffix}")


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    # OS Terrain 50
    (d / "os_terrain50").mkdir()
    with zipfile.ZipFile(d / "os_terrain50/terr50_gagg_gb.zip", "w") as outer:
        for i in range(2):
            for j in range(2):
                e, n = X0 + i * 10_000, Y0 + j * 10_000
                x = e + 25 + 50 * np.arange(200)
                y = n + 10_000 - 25 - 50 * np.arange(200)
                z = height(*np.meshgrid(x, y))
                text = f"ncols 200\nnrows 200\nxllcorner {e}\nyllcorner {n}\ncellsize 50\n"
                text += "\n".join(" ".join(f"{v:.2f}" for v in row) for row in z)
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as inner:
                    inner.writestr("t.asc", text)
                outer.writestr(f"data/se/se{i}{j}_x.zip", buf.getvalue())
    # Water: a lake, and a tidal strip on the southern edge
    bng = "EPSG:27700"
    shapes(d / "os_vmd/vmdvec_gb_esri_shape.zip", {
        "data/SE/SE_SurfaceWater_Area": gpd.GeoDataFrame({"a": range(5)}, geometry=list(WATERS.values()), crs=bng),
        "data/SE/SE_SurfaceWater_Line": gpd.GeoDataFrame({"a": [1]}, geometry=[LineString([(X0 + 7000, Y0 + 7000), (X0 + 7000, Y0 + 7900)])], crs=bng),
        "data/SE/SE_TidalWater": gpd.GeoDataFrame({"a": [1]}, geometry=[box(X0, Y0, X0 + N, Y0 + 5500)], crs=bng)})
    links = gpd.GeoDataFrame(
        {"form": ["inlandRiver", "canal"], "watercourse_name": ["River Made", None], "start_node": ["source", "c"], "end_node": ["sea", "d"],
         "flow_direction": "in direction", "length": [13_900.0, 2000.0]}, crs=bng,
        geometry=[LineString([(X0 + 10_000 + 60 * np.sin(k), Y0 + 19_900 - 200 * k) for k in range(70)]),
                  LineString([(X0 + 12_020, Y0 + 9000), (X0 + 12_020, Y0 + 11_000)])])
    (d / "os_open_rivers").mkdir()
    links.to_file(d / "oprvrs_gb.gpkg", layer="watercourse_link", driver="GPKG")
    with zipfile.ZipFile(d / "os_open_rivers/oprvrs_gpkg_gb.zip", "w") as z:
        z.write(d / "oprvrs_gb.gpkg", "Data/oprvrs_gb.gpkg")
    (d / "os_open_names").mkdir()
    rows = [("Lower Mere", X0 + 5600, Y0 + 12_500), ("High Reservoir", X0 + 8250, Y0 + 14_250)]
    with zipfile.ZipFile(d / "os_open_names/opname_csv_gb.zip", "w") as z:
        z.writestr("Data/SE00.csv", "".join(f"id,uri,{n},,,,hydrography,Inland Water,{x},{y}\n" for n, x, y in rows))
    # Geology
    (d / "bgs").mkdir()
    west, east = box(X0, Y0, X0 + 10_000, Y0 + N), box(X0 + 10_000, Y0, X0 + N, Y0 + N)
    gpd.GeoDataFrame({"rcs_d": ["CHALK", "SANDSTONE"], "lex_d": ["", ""]}, geometry=[west, east], crs=bng).to_crs(
        "EPSG:4326").to_file(d / "bgs/bedrock625k.geojson", driver="GeoJSON")
    gpd.GeoDataFrame({"lex_d": ["ALLUVIUM"], "rock_d": ["CLAY"]}, geometry=[box(X0 + 9000, Y0, X0 + 11_000, Y0 + N)],
                     crs=bng).to_crs("EPSG:4326").to_file(d / "bgs/superficial625k.geojson", driver="GeoJSON")
    shapes(d / "bgs_sdtm/BGS_SDTM_GB_Open_V2_colour_lookup.zip", {"BGS_SDTM_GB_Open_V2_4326": gpd.GeoDataFrame(
        {"ODM_MEAN": [0.4, 12.0]}, geometry=[west, east], crs=bng).to_crs("EPSG:4326")})
    soils = gpd.GeoDataFrame({"SOIL_TEX": ["CLAYEY LOAM TO SANDY LOAM", "PEAT"]}, geometry=[west, east], crs=bng)
    shapes(d / "bgs_spmm/spmm_1km.zip", {"SoilParentMateriall_V1_portal1km": soils})
    gley = {f"{k}{i}": [0.0] if k == "PCENT" else [""] for i in range(1, 9) for k in ("PCENT", "MSG13_")} | {"PCENT1": [30.0], "MSG13_1": ["Gleys"], "PCENT2": [70.0], "MSG13_2": ["Podzols"]}
    shapes(d / "hutton/soils250k_v1_4.zip", {"Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3": gpd.GeoDataFrame(gley, geometry=[west], crs=bng)})
    # Climate. HadUK-Grid stops at x = +14 km, so CHELSA fills the rest.
    x = X0 + 500 + 1000 * np.arange(20.0)
    y = Y0 + 500 + 1000 * np.arange(20.0)
    season = -np.cos(2 * np.pi * (np.arange(12) + 0.5) / 12)[:, None, None]
    for name, a in (("tas", 9 + 6 * season + 0 * x), ("tasmin", 5 + 6 * season + 0 * x), ("tasmax", 13 + 6 * season + 0 * x), ("rainfall", 80 + 0 * season + y[:, None] / 1e5 + 0 * x),
                    ("sun", 120 + 60 * season + 0 * x), ("pv", 9 + 3 * season + 0 * x), ("sfcWind", 4 + 0 * season + 0 * x)):
        a = np.broadcast_to(a, (12, 20, 20)).copy()
        a[:, :, 14:] = np.nan
        (d / "hadukgrid").mkdir(exist_ok=True)
        xr.Dataset({name: (("time", "projection_y_coordinate", "projection_x_coordinate"), a)},
                   coords={"projection_y_coordinate": y, "projection_x_coordinate": x}).to_netcdf(
            d / f"hadukgrid/{name}_hadukgrid_uk_1km_mon-30y_198101-201012.nc", engine="h5netcdf")
    t = Affine(1 / 120, 0, -4, 0, -1 / 120, 56)
    for m in range(12):
        s = float(season[m, 0, 0])
        k = np.full((1200, 1800), round((8 + 6 * s + 273.15) * 10), "uint16")
        p = np.full(k.shape, 900, "uint16")
        tif(d / f"chelsa_v21/tas_{m + 1:02d}.tif", k, t, "EPSG:4326")
        tif(d / f"chelsa_v21/pr_{m + 1:02d}.tif", p, t, "EPSG:4326")
        tif(d / f"chelsa_v21/tasmin_{m + 1:02d}.tif", k - 40, t, "EPSG:4326")
        tif(d / f"chelsa_v21/tasmax_{m + 1:02d}.tif", k + 40, t, "EPSG:4326")
        tif(d / f"chelsa_v21/rsds_{m + 1:02d}.tif", np.full(k.shape, round((10 + 8 * s) * 1000), "uint16"), t, "EPSG:4326")
        for v in ("tasmin", "tasmax"):
            tif(d / f"chelsa_trace21k/t-117/{v}_{m + 1:02d}.tif", k - 80, t, "EPSG:4326")
        tif(d / f"chelsa_trace21k/t-117/pr_{m + 1:02d}.tif", p // 10, t, "EPSG:4326")
    tif(d / "soilgrids/bdticm.tif", np.full((600, 900), 90, "int32"), Affine(1 / 60, 0, -4, 0, -1 / 60, 56), "EPSG:4326")
    # Copernicus: 0.1 degrees of terrain inside an otherwise empty 1 degree tile, sea in its west
    a = np.zeros((360, 360), "float32")
    a[:, 60:] = 500 + 3 * np.arange(300)
    tif(d / "copernicus_glo30/Copernicus_DSM_COG_10_N46_00_E009_00_DEM.tif", a, Affine(1 / 3600, 0, 9.8, 0, -1 / 3600, 46.9), "EPSG:4326")
    shapes(d / "hydrolakes/HydroLAKES_polys_v10_shp.zip", {"HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10": gpd.GeoDataFrame(
        {"Lake_type": [1]}, geometry=[box(9.85, 46.85, 9.86, 46.86)], crs="EPSG:4326")})
    return d


@pytest.fixture
def raw(raw_dir, tmp_path):
    """The made-up files with no recorded checksums, over an empty writable directory."""
    reg = load_registry()
    for v in reg.values():
        v["files"] = []
    return Raw([tmp_path / "data/raw", raw_dir], reg, download=False)


@pytest.fixture(scope="session")
def davos_box():
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True).transform(9.85, 46.85)
    x, y = round(x / 500) * 500, round(y / 500) * 500
    return Grid("EPSG:32632", 500, x - 1500, y - 1500, x + 1500, y + 1500)


@pytest.fixture(scope="session")
def store(raw_dir, tmp_path_factory):
    """One full cut of the British box with a mosaic, in small blocks."""
    from wold.cut import cut

    reg = load_registry()
    for v in reg.values():
        v["files"] = []
    root = tmp_path_factory.mktemp("store")
    raw = Raw([root / "data/raw", raw_dir], reg, download=False)
    m = cut(BOX, "open", root / "out", raw, habitat_preset="mosaic", block=5)
    return root / "out", json.loads(json.dumps(m)), raw


@pytest.fixture(scope="session")
def old_store(store, tmp_path_factory):
    """The same as a cut was before evaporation by the sun was laid in it."""
    from wold.cut import cut

    root = tmp_path_factory.mktemp("old")
    cut(BOX, "open", root, store[2], habitat_preset="mosaic", block=5, sun=False)
    return root
