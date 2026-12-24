"""How far Britain's shore was from the land beyond, by side and age (frontier.yaml).

uv run --with matplotlib python experiments/frontier.py OUT_DIR     half a minute; WOLD_RAW_PATH set. Writes frontier.csv, partings.csv and frontier.png"""

import csv
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, box

from wold.history.coast import FLOOR
from wold.history.sea import DATA, KYR, SPRING
from wold.sources import Raw

WEST, SOUTH, EAST, NORTH, RES = -250, -200, 1100, 1230, 1  # km
LANDS = "naturalearth/ne_10m_admin_0_map_units.zip"
SEAT = {"britain": (-1.9, 52.5), "ireland": (-7.9, 53.4), "continent": (4.5, 50.6)}  # a place on each mainland
SIDES = {  # today's shore, km east and north
    "south": [(134, 25), (170, 11), (283, 37), (368, 68), (450, 75), (559, 95), (609, 117)],
    "south-east": [(609, 117), (632, 141), (640, 170), (620, 215), (645, 245), (655, 293)],
    "east": [(655, 293), (622, 342), (560, 345), (540, 411), (525, 470), (430, 565), (400, 653), (364, 710), (410, 857), (265, 850), (340, 973)],
    "west": [(340, 973), (225, 975), (110, 900), (130, 700), (165, 607), (215, 530), (300, 550), (310, 500), (320, 395), (220, 382), (172, 225), (290, 165), (330, 180), (222, 127), (180, 60), (134, 25)],
}
OPEN = "south, west of Beachy Head"  # the south again, without its narrow end
BEACHY_KM = 559
CHOICES = {"best": (0.0, False), "driest": (-3.0, False), "wettest": (3.0, True)}  # m on the sea's level, and high water of springs
ISLAND_KM2, AGES, FINE = 10, range(11_500, 5_999, -500), range(11_700, 5_999, -100)
EIGHT = np.ones((3, 3))


def ground(raw: Raw):
    """Height, m; the mainland each square is nearest to; its side of Britain; today's mainlands."""
    shape, to = (NORTH - SOUTH, EAST - WEST), rasterio.transform.from_origin(WEST * 1e3, NORTH * 1e3, 1e3, 1e3)
    z = np.full(shape, np.nan, "f4")
    with rasterio.open(raw.find(FLOOR)) as f:
        reproject(rasterio.band(f, 1), z, dst_crs="EPSG:27700", dst_transform=to, resampling=Resampling.average, dst_nodata=np.nan)
    g = gpd.read_file(f"zip://{raw.find(LANDS)}").clip(box(-20, 40, 25, 65)).to_crs(27700).union_all().buffer(1)
    parts = list(g.geoms)
    main = {}
    for k, (lon, lat) in SEAT.items():
        at = Point(*Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat))
        main[k] = rasterize([p for p in parts if p.contains(at)], shape, transform=to) > 0
    dry = rasterize(parts, shape, transform=to) > 0
    z = np.where(dry, np.maximum(np.nan_to_num(z, nan=5.0), 0.1), np.minimum(np.nan_to_num(z, nan=-999.0), -0.1))
    owner = np.argmin([ndimage.distance_transform_edt(~m) for m in main.values()], 0)
    y, x = np.mgrid[NORTH - 0.5 : SOUTH : -1, WEST + 0.5 : EAST]
    shore = [np.array([(p.x, p.y) for p in (LineString(s).interpolate(d) for d in np.arange(0, LineString(s).length, 2))]) for s in SIDES.values()]
    side = np.argmin([cKDTree(s).query(np.c_[x.ravel(), y.ravel()])[0] for s in shore], 0).reshape(shape)
    return z, owner, side, main


def seas(raw: Raw, shape):
    """Mean sea level and the half range of a spring tide by thousand years, m."""
    y, x = np.mgrid[NORTH * 1e3 - 500 : SOUTH * 1e3 : -1e3, WEST * 1e3 + 500 : EAST * 1e3 : 1e3]
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    with np.load(raw.find(DATA)) as g:
        at = [np.interp(v, a, np.arange(len(a))) if a[1] > a[0] else np.interp(v, a[::-1], np.arange(len(a))[::-1]) for v, a in ((lat, g["lat"]), (lon, g["lon"]))]
        mean = np.stack([ndimage.map_coordinates(g["rsl"][k].astype(float), at, order=1, mode="nearest") for k in KYR])
        tide = []
        for k in KYR:
            ok = (g["wet"][k] == 1) & (g["amp_m2"][k] > 0)
            i = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
            tide.append(ndimage.map_coordinates(g["amp_m2"][k][tuple(i)].astype(float), at, order=0, mode="nearest") * SPRING)
    return mean, np.stack(tide)


def land(z, mean, tide, age: float, add: float, high: bool) -> np.ndarray:
    k = min(int(age // 1000), len(KYR) - 2)
    a = age / 1000 - k
    level = mean[k] * (1 - a) + mean[k + 1] * a + add + (tide[k] * (1 - a) + tide[k + 1] * a if high else 0)
    parts, _ = ndimage.label(z < level, EIGHT)
    rim = np.unique(np.r_[parts[0], parts[-1], parts[:, 0], parts[:, -1]])
    return ~((z < level) & np.isin(parts, rim[rim > 0]))


def joined(dry, half, main) -> np.ndarray:
    parts, _ = ndimage.label(dry & half, EIGHT)
    own = np.unique(parts[main & dry & half])
    return np.isin(parts, own[own > 0])


def edge(a, b) -> int:
    return int((a[1:] & b[:-1]).sum() + (a[:-1] & b[1:]).sum() + (a[:, 1:] & b[:, :-1]).sum() + (a[:, :-1] & b[:, 1:]).sum())


def gap(a, b) -> tuple[float, np.ndarray, np.ndarray]:
    """Sea between the nearest squares of two lands, km, and the squares."""
    p, q = (np.argwhere(m & ~ndimage.binary_erosion(m, EIGHT)) for m in (a, b))
    d, j = cKDTree(q).query(p)
    i = d.argmin()
    return max(d[i] - 1, 0.0), p[i], q[j[i]]


def hop(a, b, dry, most: float) -> float:
    """Widest sea to cross at one go from a to b, islands of ISLAND_KM2 and more used."""
    parts, _ = ndimage.label(dry, EIGHT)
    use = (np.bincount(parts.ravel())[parts] >= ISLAND_KM2) & (parts > 0) | a | b
    d = ndimage.distance_transform_edt(~use)
    lo, hi = 0.0, most + 1
    while hi - lo > 1:
        m = (lo + hi) / 2
        near, _ = ndimage.label(d <= m / 2, EIGHT)
        lo, hi = (lo, m) if np.intersect1d(near[a], near[b]).size else (m, hi)
    return max(min(hi - 1, most), 0)


def main(out: str) -> None:
    raw, out = Raw.default(download=False), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z, owner, side, mains = ground(raw)
    mean, tide = seas(raw, z.shape)
    today, at = {}, {name: side == s for s, name in enumerate(SIDES)}
    at[OPEN] = at["south"] & (np.arange(WEST, EAST)[None] < BEACHY_KM)
    for name, here in at.items():
        beyond = 1 if name == "west" else 2
        d, p, q = gap(mains["britain"] & here, mains["ireland" if beyond == 1 else "continent"])
        n = int(np.hypot(*(q - p)) * 2) + 1
        line = np.unique(np.round(np.linspace(p, q, n)).astype(int), axis=0)
        line = line[~(mains["britain"] | mains["ireland"] | mains["continent"])[line[:, 0], line[:, 1]]]
        today[name] = (beyond, line)
        print(f"{name}: today {d:.0f} km, from ({WEST + p[1]}, {NORTH - p[0]}) to ({WEST + q[1]}, {NORTH - q[0]}) km")
    rows, last = [], {}
    for choice, (add, high) in CHOICES.items():
        for age in sorted({*FINE, *AGES}, reverse=True):
            dry = land(z, mean, tide, age, add, high)
            ours = joined(dry, owner == 0, mains["britain"])
            theirs = {b: joined(dry, owner == b, mains["ireland" if b == 1 else "continent"]) for b in (1, 2)}
            for name, (beyond, line) in today.items():
                mine = ours & at[name]
                km = edge(mine, theirs[beyond]) * np.pi / 4
                if km > 0:
                    last[name, choice] = age
                if age not in AGES and age != 11_700:
                    continue
                d = 0.0 if km > 0 else gap(mine, theirs[beyond])[0]
                rest = dry & ~((owner == 0) & ~at[name])
                rows.append({"side": name, "age_bp": age, "sea": choice, "narrowest_sea_km": round(d), "widest_hop_km": round(hop(mine, theirs[beyond], rest, d)) if d else 0,
                             "dry_share_of_todays_way": round(float(dry[line[:, 0], line[:, 1]].mean()), 2), "frontier_km": round(km)})
    with (out / "frontier.csv").open("w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (list(at).index(r["side"]), -r["age_bp"], list(CHOICES).index(r["sea"]))))
    with (out / "partings.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["side", "sea", "last_joined_bp"])
        w.writerows([n, c, last.get((n, c), "not since 11700")] for n in at for c in CHOICES)
    draw(rows, list(SIDES), out / "frontier.png")
    by = {(r["side"], r["age_bp"], r["sea"]): r for r in rows}
    for name in at:
        print(name, "last joined", {c: last.get((name, c)) for c in CHOICES})
        for age in (11_700, *AGES):
            print(f"  {age:6}", " | ".join(f"{k} " + "/".join(str(by[name, age, c][k]) for c in CHOICES) for k in list(rows[0])[3:]))


def draw(rows, sides, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, blue = "#1f1f1e", "#6b6a66", "#2a6fb8"
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), dpi=130, sharex=True, sharey="row", facecolor="white")
    for j, name in enumerate(sides):
        for i, (key, what) in enumerate((("narrowest_sea_km", "Sea to cross, km"), ("frontier_km", "Shared land frontier, km"))):
            ax, v = axes[i, j], {c: np.array([(r["age_bp"], r[key]) for r in rows if r["side"] == name and r["sea"] == c]).T for c in CHOICES}
            ax.fill_between(v["best"][0], v["driest"][1], v["wettest"][1], color=blue, alpha=0.18, linewidth=0)
            ax.plot(*v["best"], color=blue, linewidth=2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#c9c8c3")
            ax.grid(axis="y", color="#ecebe6", linewidth=0.8)
            ax.tick_params(colors=soft, labelsize=9, length=0)
            if i == 0:
                ax.set_title(f"{name.capitalize()}, to {'Ireland' if name == 'west' else 'the Continent'}", loc="left", fontsize=11, color=ink)
            if j == 0:
                ax.set_ylabel(what, color=ink, fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)
    axes[0, 0].set_xlim(11_700, 6_000)
    axes[0, 0].set_xticks([11_000, 9_000, 7_000], ["11,000", "9,000", "7,000"])
    fig.supxlabel("Years before present. Line: Bradley's mean sea level. Band: 3 m lower, to 3 m higher at high water of springs", fontsize=9.5, color=soft)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main(*sys.argv[1:])
