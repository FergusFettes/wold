"""Mapped old channels against the drawn rivers, by the marks of drowned_rivers.yaml. Prints numbers and no places.

uv run python experiments/drowned_rivers_score.py RIVERS.npz CHANNELS [NAME_COLUMN]     CHANNELS: lines or shapes geopandas can read, only what is to be scored. Seconds"""

import sys

import geopandas as gpd
import numpy as np
from scipy import ndimage

NEAR_KM, SHIFT_KM, LEAST_KM2, HIT, OVER = 5, 20, 1000, 0.60, 0.20


def moved(a: np.ndarray, down: int, right: int) -> np.ndarray:
    return ndimage.shift(a.astype("u1"), (down, right), order=0, cval=0) > 0


def shares(river: np.ndarray, bounds, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Share of the points with a river near, and the same for the rivers shifted, mean of eight ways."""
    r, c = ((bounds[3] - y) // 1000).astype(int), ((x - bounds[0]) // 1000).astype(int)

    def share(a):
        return float((ndimage.distance_transform_edt(~a)[r, c] <= NEAR_KM).mean())

    slant = round(SHIFT_KM / 2**0.5)
    ways = [(i * (SHIFT_KM if 0 in (i, j) else slant), j * (SHIFT_KM if 0 in (i, j) else slant)) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
    return share(river), float(np.mean([share(moved(river, *w)) for w in ways]))


def points(shape) -> np.ndarray:
    """Every 500 m along lines; a shape is taken by its squares of 500 m, so a wide one counts by area."""
    if shape.geom_type.endswith("Polygon"):
        w, s, e, n = shape.bounds
        x, y = np.meshgrid(np.arange(w + 250, e + 250, 500), np.arange(s + 250, n + 250, 500))
        at = gpd.GeoSeries(gpd.points_from_xy(x.ravel(), y.ravel())).loc[lambda p: p.within(shape)]
    else:
        at = [shape.interpolate(d) for d in np.arange(250, max(shape.length, 251), 500)]
    return np.array([(p.x, p.y) for p in at]).reshape(-1, 2)


def main(rivers: str, channels: str, name: str | None = None) -> None:
    with np.load(rivers) as f:
        area, known, land, bounds = f["area"], f["known"], f["land"], f["bounds"]
    g = gpd.read_file(channels).to_crs(27700).explode(index_part=False)
    p = [points(s) for s in g.geometry]
    who = np.concatenate([[str(k)] * len(v) for k, v in zip(g[name] if name else [""] * len(g), p, strict=True)])
    x, y = np.concatenate(p).T
    on = (x > bounds[0]) & (x < bounds[2]) & (y > bounds[1]) & (y < bounds[3])
    on[on] = land[((bounds[3] - y[on]) // 1000).astype(int), ((x[on] - bounds[0]) // 1000).astype(int)]
    print(f"{on.sum() / 2:.0f} km (or squares of 500 m, halved) on land of the time, {(~on).mean():.0%} left out as sea or off the map")
    x, y, who = x[on], y[on], who[on]
    for what, river in (("all drawn rivers, THE MARK", area >= LEAST_KM2), ("only those known", (area >= LEAST_KM2) & (np.nan_to_num(known, nan=1) >= 0.8))):
        got, shifted = shares(river, bounds, x, y)
        print(f"{what}: {got:.2f} near a river, {shifted:.2f} when shifted; {'PASSES' if got >= HIT and got - shifted >= OVER else 'FAILS'}")
    for i, k in enumerate(np.unique(who)):
        print(f"   river {i + 1}: {(who == k).sum() / 2:.0f} km, {shares(area >= LEAST_KM2, bounds, x[who == k], y[who == k])[0]:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
