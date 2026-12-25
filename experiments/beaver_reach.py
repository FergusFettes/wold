"""Which rivers of lowland Britain beavers could dam (beaver_reach.yaml).

uv run python experiments/beaver_reach.py reaches NETWORK STORE
uv run python experiments/beaver_reach.py share NETWORK STORE     each under a minute; WOLD_RAW_PATH set"""

import sys

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import Affine

from wold.rivers import RES, Network
from wold.sources import Raw
from wold.store import fetch, load_manifest

WIDTH_M, WIDTH_AS = (0.0, 1.5, 3.5, 5.0, 8.0), (0.0, 0.5, 1.0, 0.5, 0.0)  # Dennis et al. 2024, fig. 3C; no dam on no channel
SLOPE, SLOPE_AS = (0.0, 0.05, 0.10, 0.1001), (1.0, 0.5, 1 / 15, 0.0)  # the same, fig. 3A
DEEP_M = 0.68  # Swinnen et al., p. 15
SUMMER = slice(5, 8)
LOW_M = (200.0, 100.0)
REGIONS = ("Scotland", "Wales", "north", "midlands", "east", "south-east", "south-west")


def regions(shape) -> np.ndarray:
    """Which of REGIONS each square kilometre of Britain is in."""
    ny, nx = shape
    border = gpd.read_file(next(p for d in Raw.default().dirs for p in d.glob("ons/england_buc.geojson"))).to_crs("EPSG:27700")
    england = rasterize(border.geometry, shape, transform=Affine(1000, 0, 0, 0, -1000, ny * 1000), all_touched=True).astype(bool)
    x, y = np.meshgrid(np.arange(nx) + 0.5, ny - np.arange(ny) - 0.5)
    inside = np.select([y >= 400, (x >= 480) & (y >= 210), y >= 230, x >= 400], [2, 4, 3, 5], 6)
    return np.where(england, inside, np.where(y < 400, 1, 0))


def lines(net: Network) -> dict:
    """Of each river pixel: its length, km, its square, its width and summer depth, m, and its slope."""
    nx, f = net.shape[1], round(1000 / RES)
    r, c = np.divmod(net.cell, nx)
    to = np.where(net.down >= 0, net.down, np.arange(len(net.down)))
    step = np.hypot(r - r[to], c - c[to])
    return dict(km=np.where(net.down >= 0, step, 1.0) * RES / 1000, square=r // f * (nx // f) + c // f,
                wide=net.width(net.mean), deep=net.depth()[:, SUMMER].mean(1), slope=net.slope, area=net.area_km2)


CASES = {  # pond, ha a km of line that can be dammed; share of all bank held at once; share cut, and how far from the water, m
    "low": (0.4 * 0.012, 0.1, 0.06, 30), "middle": (0.13, 0.37 * 0.793, 0.19, 20), "high": (4 * 0.12, 1.0, 0.19, 20)}
FAR_M, BROOK_KM2 = (10, 20, 30), 0.25


def longer(v: dict, on: np.ndarray) -> float:
    """How many times as long the lines would be if they began where BROOK_KM2 drains."""
    a = np.array([16, 8, 4, 2, 1.0])
    return float(BROOK_KM2 ** np.polyfit(np.log(a), np.log([v["km"][on & (v["area"] >= k)].sum() for k in a]), 1)[0])


def share(network: str, store: str) -> None:
    f = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    high, land = f["elevation"], np.nan_to_num(f["land_fraction"]).ravel()
    at, v = regions(high.shape).ravel(), lines(Network.load(network))
    can = (v["wide"] < WIDTH_M[-1]) & (v["slope"] <= SLOPE[2]) & (v["deep"] < DEEP_M)
    for under in LOW_M:
        low = (np.nan_to_num(high, nan=1e9) < under).ravel()
        times = longer(v, low[v["square"]])
        print(f"\nland under {under:.0f} m, % of it. Within 10, 20, 30 m of a line; opened at one time, low, middle, high case. Then the same with brooks from {BROOK_KM2} km2, {times:.2f} times the length")
        for j, name in enumerate((*REGIONS, "all")):
            here = low if name == "all" else low & (at == j)
            r, km2 = here[v["square"]], land[here].sum()
            km, dam = v["km"][r].sum(), v["km"][r & can].sum()
            brooks = km * (times - 1)  # all of them narrow, so all can be dammed
            row = []
            for extra in (0, brooks):
                row += [100 * (km + extra) * 2 * d / 1000 / km2 for d in FAR_M]
                row += [100 * ((dam + extra) * pond / 100 + (km + extra) * 2 * d / 1000 * held * cut) / km2 for pond, held, cut, d in CASES.values()]
            print(f"{name:11}", " ".join(f"{x:5.2f}" for x in row[:3]), " |", " ".join(f"{x:5.2f}" for x in row[3:6]), " ||", " ".join(f"{x:5.2f}" for x in row[6:9]), " |", " ".join(f"{x:5.2f}" for x in row[9:]))


def reaches(network: str, store: str) -> None:
    f = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    high, land = f["elevation"], np.nan_to_num(f["land_fraction"])
    at, v = regions(high.shape).ravel(), lines(Network.load(network))
    can = (v["wide"] < WIDTH_M[-1]) & (v["slope"] <= SLOPE[2]) & (v["deep"] < DEEP_M)
    good = np.interp(v["wide"], WIDTH_M, WIDTH_AS) * np.interp(v["slope"], SLOPE, SLOPE_AS) * can
    for under in LOW_M:
        low = (np.nan_to_num(high, nan=1e9) < under).ravel()
        on = low[v["square"]]
        print(f"\nland under {under:.0f} m: {land.ravel()[low].sum():,.0f} km2. km of line a km2; share that can be dammed; share weighed by where dams stand; and shut out by width, slope, depth")
        for j, name in enumerate((*REGIONS, "all")):
            here, r = (low, on) if name == "all" else (low & (at == j), on & (at[v["square"]] == j))
            km = v["km"][r]
            out = [km[m[r]].sum() / km.sum() for m in (v["wide"] >= WIDTH_M[-1], v["slope"] > SLOPE[2], v["deep"] >= DEEP_M)]
            print(f"{name:11} {land.ravel()[here].sum():8,.0f} km2  {km.sum():8,.0f} km  {km.sum() / land.ravel()[here].sum():.2f}  {km[can[r]].sum() / km.sum():.2f}  {(km * good[r]).sum() / km.sum():.2f}   {out[0]:.2f} {out[1]:.2f} {out[2]:.2f}")
        a = np.array([16, 8, 4, 2, 1.0])
        km = np.array([v["km"][on & (v["area"] >= k)].sum() for k in a])
        p = -np.polyfit(np.log(a), np.log(km), 1)[0]
        print("km of lines draining 16, 8, 4, 2, 1 km2 and more:", *(f"{k:,.0f}" for k in km), f"; so by area to the power -{p:.2f}, and from 0.25 km2 {4**p:.2f} times as long")
    b = (np.nan_to_num(high, nan=1e9) < LOW_M[0]).ravel()[v["square"]]
    print("\nmiddle width, m, summer depth, m, and slope of lowland lines:", *(f"{np.median(v[k][b]):.3f}" for k in ("wide", "deep", "slope")))


if __name__ == "__main__":
    {"reaches": reaches, "share": share}[sys.argv[1]](*sys.argv[2:])
