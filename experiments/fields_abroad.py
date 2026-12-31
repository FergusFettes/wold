"""Were the rivers abroad short of fields? The basins of rivers_abroad.py with their own crops, towns and wood, and with rain that passes a soil not yet full (experiments/fields_abroad.yaml).
Build basins only, all opened before. The rule after the soil is as frozen in a6b8dbb.

uv run --with pandas --with geopandas python experiments/fields_abroad.py cover SPLIT.csv    # shares of crops, grass, wood and towns by basin, from ESA WorldCover 2021. No flow
uv run --with pandas python experiments/fields_abroad.py soil SPLIT.csv     # what leaves the soil under each arm. No flow
uv run --with pandas python experiments/fields_abroad.py score SPLIT.csv    # THE MARKS
uv run --with pandas python experiments/fields_abroad.py after SPLIT.csv    # which months miss. Looks taken after the marks
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rivers_abroad_score as sc
from rain_passes import CROP, TOWN

COVER = sc.RAW / "cover_build.csv"
TILE = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{:02d}E{:03d}_Map.tif"  # Zanaga and others 2022, CC BY 4.0
KIND = {"wood": (10, 20), "grass": (30,), "crops": (40,), "towns": (50,), "rest": (60, 70, 80, 90, 95, 100)}
COARSE = 32  # every 32nd pixel of 10 m
# Thirst over grass's by month, after FAO-56, and what share of the ploughed land each crop has. All from memory, none fitted
GROWN = {
    "winter grain and rape": CROP,
    "maize": np.array([0.6, 0.6, 0.6, 0.5, 0.4, 0.75, 1.15, 1.15, 0.8, 0.5, 0.55, 0.6]),
    "beet and potatoes": np.array([0.6, 0.6, 0.6, 0.5, 0.45, 0.8, 1.1, 1.15, 0.9, 0.5, 0.5, 0.6]),
    "spring grain": np.array([0.6, 0.6, 0.5, 0.5, 0.95, 1.15, 1.0, 0.5, 0.35, 0.4, 0.5, 0.6]),
    "leys": np.ones(12),
}
SOWN = {"CAMELS-DE": (0.65, 0.22, 0.06, 0.05, 0.02), "CAMELS-DK": (0.49, 0.07, 0.04, 0.28, 0.12)}
ARMS = {"grass": ("grass", 0.0), "fields": ("fields", 0.0), "grass, passes": ("grass", 2.0), "fields, passes": ("fields", 2.0), "as grown, passes": ("as grown", 2.0), "as grown and wood, passes": ("wood", 2.0)}
JUDGED = "fields, passes"
MARK = dict(summer=0.10, year=(0.85, 1.18))


def outlines(split: str):
    """The build basins' outlines, by name, in degrees."""
    import geopandas as gpd

    want = set(sc.basins(split).index)
    out = []
    for path, key in ((sc.RAW / "de/CAMELS_DE_catchments.gpkg", "gauge_id"), (sc.RAW / "dk/basins.shp", None)):
        g = gpd.read_file(path)
        key = key or next(c for c in g.columns if g[c].astype(str).str.split(".").str[0].isin(want).any())
        g = g.assign(id=g[key].astype(str).str.split(".").str[0])
        out.append(g[g.id.isin(want)][["id", "geometry"]].to_crs(4326))
    return pd.concat(out).set_index("id").geometry


def tile(at):
    import rasterio

    lat, lon = at
    with rasterio.open(TILE.format(lat, lon)) as f:
        n = f.width // COARSE
        return at, f.read(1, out_shape=(n, n))


def cover(split: str) -> None:
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    shape = outlines(split)
    west, south, east, north = np.floor(np.array(shape.total_bounds) / 3).astype(int) * 3
    with ProcessPoolExecutor(4) as ex:
        got = dict(ex.map(tile, [(a, o) for a in range(south, north + 1, 3) for o in range(west, east + 1, 3)]))
    n = next(iter(got.values())).shape[0]
    land = np.block([[got[(a, o)] for o in range(west, east + 1, 3)] for a in range(north, south - 1, -3)])
    size, rows = 3 / n, []
    for i, g in shape.items():
        x0, y0, x1, y1 = g.bounds
        c, r = int((x0 - west) / size), int((north + 3 - y1) / size)
        part = land[r : int((north + 3 - y0) / size) + 2, c : int((x1 - west) / size) + 2]
        inside = part[geometry_mask([g], part.shape, from_origin(west + c * size, north + 3 - r * size, size, size), invert=True)]
        rows.append({"gauge_id": i, "pixels": inside.size, **{k: np.isin(inside, v).mean() for k, v in KIND.items()}})
    pd.DataFrame(rows).round(4).to_csv(COVER, index=False)
    c = pd.read_csv(COVER, dtype={"gauge_id": str}).set_index("gauge_id")
    b = sc.basins(split).join(c)
    for s in sc.SETS:
        print(s, f"{(b.set == s).sum()} basins, fewest pixels {b.pixels[b.set == s].min():.0f}; share at 10, 50, 90 %:", {k: np.percentile(b[k][b.set == s], [10, 50, 90]).round(2).tolist() for k in KIND})
    de = pd.read_csv(sc.RAW / "de/CAMELS_DE_landcover_attributes.csv", index_col="gauge_id")
    de = de.join(c, how="inner")
    for a, v in (("agricultural_areas_perc", de.crops + de.grass), ("forests_and_seminatural_areas_perc", de.wood), ("artificial_surfaces_perc", de.towns)):
        print(f"  Germany's own {a}: middle {de[a].median() / 100:.2f}, here {v.median():.2f}, alike {np.corrcoef(de[a], v)[0, 1]:.2f}")


def thirst(land: str, name: str, c: pd.DataFrame) -> np.ndarray:
    """Demand over grass's, (basins, 1, 12)."""
    if land == "grass":
        return np.ones((len(c), 1, 1))
    crop = CROP if land == "fields" else np.array(SOWN[name]) @ np.array(list(GROWN.values()))
    crops, towns = (c[k].to_numpy()[:, None] for k in ("crops", "towns"))
    if land == "wood":  # shares of the open ground, as wood has its own run
        open_ = np.maximum(1 - c.wood.to_numpy()[:, None], 1e-9)
        crops, towns = crops / open_, towns / open_
    return (1 + crops * (crop - 1) + towns * (TOWN - 1))[:, None]


def leaves(tas, pr, pet, cover="grass", passes=0.0, settle=3) -> np.ndarray:
    """`rivers_abroad_score.leaves` with a cover and rain that passes the soil."""
    from wold.engine import Engine, Places

    n = len(tas)
    one = np.ones((n, 1))
    e = Engine(Places(["cell"] * n, ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam")), ["fine"], ["off"], ["off"], cover=cover, passes=passes)
    out = np.empty(tas.shape)
    for y in range(-settle, tas.shape[1]):
        for m in range(12):
            before = e.books[0, :, 3].copy()
            e.month(*(v[:, max(y, 0), m][None] for v in (tas, pr, pet)))
            if y >= 0:
                out[:, y, m] = e.books[0, :, 3] - before
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    return out


def one(job) -> str:
    from wold.sources.climate import DAYS

    name, arm, split = job
    (first, last), (land, passes) = sc.SETS[name], ARMS[arm]
    b = sc.basins(split)
    b = b[b.set == name]
    v = sc.cube(sc.RAW / f"{name.lower()}_weather_build.csv", list(b.index), first, last)
    if name == "CAMELS-DE":
        tas, pr, pet = v["temperature_mean"], v["precipitation_mean"] * DAYS, sc.evaporation(v, b.lat.to_numpy(), b.high.to_numpy())
    else:
        tas, pr, pet = v["temperature"], v["precipitation"] * DAYS, v["pet"] * DAYS
    c = pd.read_csv(COVER, dtype={"gauge_id": str}).set_index("gauge_id").loc[b.index]
    off = leaves(tas, pr, pet * thirst(land, name, c), "grass", passes)
    if land == "wood":
        w = c.wood.to_numpy()[:, None, None]
        off = (1 - w) * off + w * leaves(tas, pr, pet, "forest", passes)
    np.save(out_file(name, arm), off)
    return f"{name} {arm:26s} leaves the soil {np.median(off.sum(2).mean(1)):.0f} mm a year; July and August {np.median(off[..., 6:8].mean((1, 2)) / off.mean((1, 2))):.2f} of a mean month"


def out_file(name, arm) -> Path:
    return sc.OUT.parent / "fields" / f"{name}_{arm.replace(', ', '_').replace(' ', '-')}.npy"


def soil(split: str) -> None:
    (sc.OUT.parent / "fields").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        print(*ex.map(one, [(n, a, split) for a in ARMS for n in sc.SETS]), sep="\n")


def measures(off, on, flow, real) -> dict[str, np.ndarray]:
    """By river: each month's miss, winter over summer times out, July and August over the mean month, and measured flow over wold's in the year."""
    v = sc.shape((1 - sc.SHARE) * off + sc.SHARE * sc.waited(off, sc.SLOW), on)
    far, swing = sc.miss(v, real)
    year = lambda x: np.where(on, x.sum(2), 0).sum(1)  # noqa: E731
    return {"month": far, "swing": swing, "summer": v[:, 6:8].mean(1), "year": year(flow) / np.maximum(year(off), 1e-9)}


def scored(split: str):
    """The rivers of rivers_abroad that are scored, their years, flow and mean year, and what leaves the soil under each arm."""
    b, _, off, flow = sc.read(split, sc.RAW)
    k, on = sc.balance(split, tell=lambda *a: None) & (b.snow.to_numpy() < sc.SNOW), sc.whole_years(flow)
    row, soils = {i: n for n, i in enumerate(b.index)}, {}
    for arm in ARMS:
        v = np.zeros_like(off)
        for name, (a, z) in sc.SETS.items():
            v[[row[i] for i in np.load(sc.OUT / f"{name}.npz")["id"]], a - 1951 : z - 1950] = np.load(out_file(name, arm))
        if arm == "grass" and not np.allclose(v, off, atol=1e-6):
            raise ValueError("grass is not what rivers_abroad had")
        soils[arm] = v[k]
    flow = np.nan_to_num(flow)
    return b[k], on[k], flow[k], sc.shape(flow, on)[k], soils


def score(split: str) -> dict[str, bool]:
    b, on, flow, real, soils = scored(split)
    got = {a: measures(v, on, flow, real) for a, v in soils.items()}
    block, danish = b.block.to_numpy(), (b.set == "CAMELS-DK").to_numpy()
    same, s = sc.miss(sc.same_year(real, block), real)
    got["same year"] = {"month": same, "swing": s, "summer": sc.same_year(real, block)[:, 6:8].mean(1)}
    for title, at in {"ALL": danish | True, "Germany": ~danish, "Denmark": danish}.items():
        print(f"{title}, {at.sum()} rivers; measured July and August {np.median(real[at][:, 6:8].mean(1)):.2f} | each month's miss, middle (mean); winter over summer, times out; within 1.5; July and August; measured year over wold's")
        for a, v in got.items():
            print(f"  {a:26s} {np.median(v['month'][at]):.3f} ({v['month'][at].mean():.3f})  {np.exp(np.median(v['swing'][at])):.2f}  {np.mean(v['swing'][at] <= np.log(1.5)):.0%}  {np.median(v['summer'][at]):.2f}" + (f"  {np.median(v['year'][at]):.2f}" if "year" in v else ""))
    for a in list(ARMS)[1:]:
        print(f"  {a} less grass, each month's miss: " + "{:+.4f} ({:+.4f} to {:+.4f})".format(*sc.drawn(got[a]["month"] - got["grass"]["month"], block)), "| less same year: " + "{:+.4f} ({:+.4f} to {:+.4f})".format(*sc.drawn(got[a]["month"] - same, block)))
    j, lands = got[JUDGED], (~danish, danish)
    met = {"month": bool(np.median(j["month"]) <= np.median(same)), "summer": all(abs(np.median(j["summer"][x]) - np.median(real[x][:, 6:8].mean(1))) <= MARK["summer"] for x in lands),
           "year": all(MARK["year"][0] <= np.median(j["year"][x]) <= MARK["year"][1] for x in lands)}
    print(f"MARKS, {JUDGED}: {met}. {'PASS' if all(met.values()) else 'NO PASS'}")
    return met


def after(split: str) -> None:
    """Looks taken after the marks were read: which months miss, and by how much land is ploughed. No mark rests on them."""
    b, on, flow, real, soils = scored(split)
    crops = pd.read_csv(COVER, dtype={"gauge_id": str}).set_index("gauge_id").crops.loc[b.index].to_numpy()
    made = {a: sc.shape((1 - sc.SHARE) * v + sc.SHARE * sc.waited(v, sc.SLOW), on) for a, v in soils.items()}
    danish = (b.set == "CAMELS-DK").to_numpy()
    for title, at in {"Germany": ~danish, "Denmark": danish}.items():
        print(title, "January to December, middle river")
        for a, v in {"measured": real, **made}.items():
            print(f"  {a:26s}", " ".join(f"{x:.2f}" for x in np.median(v[at], 0)), "| September to November", f"{np.median(v[at][:, 8:11].mean(1)):.2f}")
    print("each month's miss, middle river, by share of crops")
    for low, high in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.01)):
        at = (crops >= low) & (crops < high)
        print(f"  {low:.1f} to {min(high, 1):.1f}, {at.sum()} rivers:", {a: round(float(np.median(sc.miss(v[at], real[at])[0])), 3) for a, v in made.items()})


if __name__ == "__main__":
    {"cover": cover, "soil": soil, "score": score, "after": after}[sys.argv[1]](sys.argv[2])
