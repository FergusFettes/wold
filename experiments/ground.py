"""wold's ground against England's lidar: heights, the river's level, height over the river, slope (ground.yaml).

uv run python experiments/ground.py LIDAR.npz LINES     (after lidar_squares.py; WOLD_RAW_PATH set)"""

import sys

import numpy as np
from scipy import ndimage

from wold.grid import Grid
from wold.habitat import bank_top, channel_width, slope_deg
from wold.rivers import YEAR_S, Network
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

RIVER_KM2, BESIDE_M = 20.0, 250.0
KINDS = ("low", "chalk river", "river", "hill", "other")


def fifty(a, how=np.nanmean):
    return how(a.reshape(20, 5, 20, 5).swapaxes(1, 2).reshape(20, 20, 25), -1)


def squares(path: str, lines: str) -> list[dict]:
    """For each 1 km square: wold's 50 m ground, the lidar's, and its channel pixels with the level wold and the lidar give the water."""
    d, raw, net, out = np.load(path), Raw.default(download=False), Network.load(lines), []
    row, col = net.cell // net.shape[1], net.cell % net.shape[1]
    for i in range(len(d["x"])):
        x, y = int(d["x"][i]), int(d["y"][i])
        ours = os_terrain50(raw, Grid("EPSG:27700", 50, x - 50, y - 50, x + 1050, y + 1050))
        r0, c0 = (1_230_000 - y - 1000) // 50, x // 50
        on = np.flatnonzero((row >= r0) & (row < r0 + 20) & (col >= c0) & (col < c0 + 20) & (net.area_km2 >= RIVER_KM2))
        s = dict(kind=str(d["kind"][i]), x=x, y=y, ours=ours[1:-1, 1:-1], slope=slope_deg(ours, 50)[0][1:-1, 1:-1])
        s["r"], s["c"] = row[on] - r0, col[on] - c0
        s["km2"], s["floor"] = net.area_km2[on], net.floor[on]
        s["wide"] = channel_width(net.mean[on] * YEAR_S / 1000)
        s["water"] = net.floor[on] - bank_top(s["wide"]) * np.maximum(1 - s["wide"] / 50, 0)  # as habitat.route
        for when in ("", "_2022"):
            if "mean" + when in d:
                ten, low = d["mean" + when][i].astype(float), d["low" + when][i].astype(float)
                s["lidar" + when], s["slope10" + when] = fifty(ten), fifty(slope_deg(ten, 10)[0])
                s["slope50" + when] = slope_deg(s["lidar" + when], 50)[0]
                # The water is the lowest 10 m of the channel pixel and its neighbours: our line may lie a pixel off the river
                around = ndimage.minimum_filter(fifty(low, np.nanmin), size=3, mode="nearest")
                s["seen" + when] = around[s["r"], s["c"]]
        out.append(s)
    return out


def say(name, miss, unit="m"):
    miss = miss[np.isfinite(miss)]
    if len(miss):
        print(f"    {name:34s} n {len(miss):6d}  middle {np.median(miss):+6.2f}  middle miss {np.median(np.abs(miss)):5.2f}  within 1 {unit} {np.mean(np.abs(miss) < 1):.2f}  nine in ten within {np.quantile(np.abs(miss), 0.9):5.2f}")


def over_river(s, water, ground):
    """Height of each land pixel within BESIDE_M of a big channel over the nearest such pixel's water; nan elsewhere."""
    if not len(s["r"]):
        return np.full((20, 20), np.nan)
    on = np.ones((20, 20), bool)
    on[s["r"], s["c"]] = False
    level = np.zeros((20, 20))
    level[s["r"], s["c"]] = water
    far, at = ndimage.distance_transform_edt(on, return_indices=True)
    return np.where(on & (far * 50 <= BESIDE_M), ground - level[tuple(at)], np.nan)


def main(path: str, lines: str) -> None:
    all_ = squares(path, lines)
    for kind in KINDS:
        S = [s for s in all_ if s["kind"] == kind]
        flat = lambda k, S=S: np.concatenate([np.ravel(s[k]) for s in S])  # noqa: E731
        print(f"{kind}: {len(S)} squares")
        say("ground, wold less lidar", flat("ours") - flat("lidar"))
        say("river level, wold less lidar", flat("water") - flat("seen"))
        say("  as terrain, no bank taken off", flat("floor") - flat("seen"))
        if len(flat("r")):
            pix = np.concatenate([s["lidar"][s["r"], s["c"]] for s in S])
            say("  of it, the survey", flat("floor") - pix)
            say("  the 50 m pixel, over the water", pix - flat("seen"))
            say("  the bank wold takes off", flat("floor") - flat("water"))
        ours, true = (np.concatenate([over_river(s, s[w], s[g]).ravel() for s in S]) for w, g in (("water", "ours"), ("seen", "lidar")))
        say("height over the river", ours - true)
        near = np.isfinite(ours) & np.isfinite(true)
        if near.any():
            print(f"      its middle: wold {np.median(ours[near]):.2f}, lidar {np.median(true[near]):.2f} m")
        a, b, t = (np.nanmean(flat(k)) for k in ("slope", "slope50", "slope10"))
        print(f"    slope, degrees: wold 50 m {a:.2f}, lidar 50 m {b:.2f}, lidar 10 m {t:.2f}")
        if "lidar_2022" in S[0]:
            moved = np.array([np.nanmax(np.abs(s["lidar"] - s["lidar_2022"]), initial=0) > 0.01 for s in S])
            if moved.any():
                T = [s for s, m in zip(S, moved, strict=True) if m]
                print(f"    two lidar maps, {moved.sum()} squares flown again")
                say("ground, today less 2022", np.concatenate([(s["lidar"] - s["lidar_2022"]).ravel() for s in T]))
                say("river level, today less 2022", np.concatenate([s["seen"] - s["seen_2022"] for s in T]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
