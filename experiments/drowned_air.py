"""How sun, damp, wind and warmth can be carried over land that the sea has taken, tried by hiding belts of today's coast (drowned_air.yaml).

uv run python experiments/drowned_air.py STORE [judge WAY]     about a minute; WOLD_RAW_PATH set. Without `judge` only the half that picks is read"""

import sys

import numpy as np
from scipy.ndimage import binary_propagation, distance_transform_edt
from scipy.spatial import cKDTree

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.climate import DAYS, _uk, penman_monteith
from wold.sources.rasters import warp
from wold.store import fetch

BRITAIN = (0, 0, 660_000, 1_230_000)
LAYERS = ("sun", "damp", "wind", "tas", "dtr")
SEASON = slice(3, 9)
BLOCK, AROUND, MANY, LOW_M, HILL_M = 10, 100.0, 30, 100.0, 200.0


def air(raw: Raw, grid: Grid) -> np.ndarray:
    """Hours of sun a day, vapour pressure, kPa, wind, m/s, warmth and the day's range: (rows, columns, months, LAYERS)."""
    v = {}
    for k in ("sun", "pv", "sfcWind", "tas", "tasmax", "tasmin"):
        a, t, _ = _uk(str(raw.get("hadukgrid", f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")), k)
        v[k] = np.stack([warp(m.astype(float), t, "EPSG:27700", grid, "average") for m in a], -1)
    return np.stack([v["sun"] / DAYS, v["pv"] / 10, v["sfcWind"], v["tas"], v["tasmax"] - v["tasmin"]], -1)


def evaporation(v: np.ndarray, lat, high) -> np.ndarray:
    return penman_monteith(v[..., 3], v[..., 4], v[..., 0], v[..., 1], v[..., 2], lat, high)


def carried(have, want, at, high, seen, light) -> dict[str, np.ndarray]:
    """The layers at squares `want`, (n, 12, 5), from squares `have` with layers `seen`, by each way. `at`: km east and south of every square; `light`: CHELSA's sun."""
    p, q = at[have], at[want]
    tree, low = cKDTree(p), np.flatnonzero(high[have] < LOW_M)
    near = tree.query(q)[1]
    lowest = low[cKDTree(p[low]).query(q)[1]]
    hill = np.flatnonzero(high[have] < HILL_M)
    far, some = cKDTree(p[hill]).query(q, MANY)
    some, w = hill[some], 1 / np.maximum(far, 1) ** 2
    w /= w.sum(1, keepdims=True)
    y = seen.reshape(len(have), -1)
    block = q // BLOCK
    names, which = np.unique(block, axis=0, return_inverse=True)
    by_height, plane = np.empty((len(names), y.shape[1])), np.empty((len(want), y.shape[1]))
    for b in range(len(names)):
        mine = np.flatnonzero(which.ravel() == b)
        mid = q[mine].mean(0)
        reach = tree.query(mid)[0] + AROUND
        on = np.array(tree.query_ball_point(mid, reach))
        on = on[:: max(len(on) // 3000, 1)]
        d = p[on] - mid
        x = np.c_[np.ones(len(on)), d / 100, high[have][on] / 100]
        root = np.sqrt(1 / np.maximum(np.hypot(*d.T), 1))[:, None]
        k = np.linalg.lstsq(x * root, y[on] * root, rcond=None)[0]
        by_height[b] = k[3]
        plane[mine] = np.c_[np.ones(len(mine)), (q[mine] - mid) / 100, high[want][mine] / 100] @ k
    rise = by_height[which.ravel()] / 100
    level = y[lowest] + rise * (high[want] - high[have][lowest])[:, None]
    mean = (y[some] * w[..., None]).sum(1) + rise * (high[want] - (high[have][some] * w).sum(1))[:, None]
    out = {"nearest": y[near], "near at one height": level, "mean": mean, "plane": plane}
    out = {k: v.reshape(len(want), 12, len(LAYERS)).copy() for k, v in out.items()}
    sun = out["near at one height"].copy()
    sun[..., 0] *= light[want] / light[have][lowest]
    return out | {"sun by CHELSA": sun}


def main(store: str, half: str = "pick", only: str | None = None) -> None:
    raw, grid = Raw.default(), Grid("EPSG:27700", 1000.0, *BRITAIN)
    f = fetch(BRITAIN, "open", store).fields
    true, high, light = air(raw, grid), np.nan_to_num(f["elevation"].astype(float)).ravel(), f["rsds"].reshape(-1, 12).astype(float)
    ny, nx = grid.shape
    r, c = np.divmod(np.arange(ny * nx), nx)
    land = np.isfinite(true).all((2, 3)) & (np.nan_to_num(f["land_fraction"]) >= 0.5) & np.isfinite(f["rsds"]).all(-1)
    sea = ~(np.isfinite(true[..., 0, 0]) | (np.nan_to_num(f["land_fraction"]) > 0))
    edge = np.zeros_like(sea)
    edge[[0, -1]], edge[:, [0, -1]] = True, True
    away = distance_transform_edt(~binary_propagation(edge & sea, mask=sea))
    lat, at, y = grid.latitudes().ravel(), np.c_[c, r].astype(float), true.reshape(-1, 12, len(LAYERS))
    hidden = {"25 km": away <= 25, "50 km": away <= 50, "the east": (away <= 100) & (c >= 480).reshape(ny, nx) & (r >= ny - 480).reshape(ny, nx)}
    turn = (r // 50 + c // 50) % 2 == (0 if half == "pick" else 1)
    print("half that", half + "s;", "% of evaporation: middle miss either way (lean), of the year and of April to September; then the lean of each layer, %, warmth in degrees")
    for name, h in hidden.items():
        have, want = np.flatnonzero((land & ~h).ravel()), np.flatnonzero((land & h).ravel() & turn)
        real = evaporation(y[want], lat[want], high[want])
        print(f"\n{name}: {len(want):,} squares hidden, {len(have):,} left; true evaporation {real.sum(1).mean():.0f} mm a year")
        warmth = f["pet"].reshape(-1, 12).astype(float)
        lender = have[cKDTree(at[have]).query(at[want])[1]]
        whole = {"the old form": warmth[want], "ratio": warmth[want] * evaporation(y[lender], lat[lender], high[lender]) / np.maximum(warmth[lender], 1)}
        ways = dict.fromkeys(whole) | carried(have, want, at, high, y[have], light)
        for way, v in ways.items():
            if only and way not in (only, "nearest", "the old form"):
                continue
            e = whole[way] if v is None else evaporation(v, lat[want], high[want])
            off = [100 * (e[:, s].sum(1) / real[:, s].sum(1) - 1) for s in (slice(None), SEASON)]
            text = "  ".join(f"{np.nanmedian(np.abs(o)):5.1f} ({np.nanmedian(o):+5.1f})" for o in off)
            lean = "" if v is None else "  ".join(f"{k} {np.median(v[..., j].mean(1) - y[want][..., j].mean(1)):+.2f}" if k == "tas" else f"{k} {100 * np.median(v[..., j].mean(1) / y[want][..., j].mean(1) - 1):+.1f}" for j, k in enumerate(LAYERS))
            print(f"  {way:20}{text}   {lean}")


if __name__ == "__main__":
    main(*sys.argv[1:])
