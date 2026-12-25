"""Why flat ground is too steep on the 50 m map, and what mends it: on the building squares only (flat_slope.yaml).

uv run python experiments/flat_slope.py why
uv run python experiments/flat_slope.py mends     each a few seconds; WOLD_RAW_PATH set"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from wold.grid import Grid
from wold.habitat import slope_deg
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

KINDS, PAD = ("low", "chalk river", "river", "hill", "other"), 10
FLAT_DEG, WIDE = 3.0, 3.0


def squares(raw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(Path(__file__).parents[1] / "checks/data/ground_build.npz")
    p = PAD * 50
    ours = np.stack([os_terrain50(raw, Grid("EPSG:27700", 50, x - p, y - p, x + 1000 + p, y + 1000 + p)) for x, y in zip(d["x"].tolist(), d["y"].tolist(), strict=True)])
    return d["kind"], ours.astype(float), d["mean"].astype(float)


def inside(s: np.ndarray) -> np.ndarray:
    """Pixels of a square whose slope lidar can tell, leaving out its edge."""
    return s[1:-1, 1:-1]


def blurred(z: np.ndarray, sigma: float) -> np.ndarray:
    if not np.isnan(z).any():
        return gaussian_filter(z, sigma, mode="nearest")
    on = np.isfinite(z)
    return np.where(on, gaussian_filter(np.where(on, z, 0), sigma, mode="nearest") / np.maximum(gaussian_filter(on.astype(float), sigma, mode="nearest"), 1e-9), np.nan)


def flat_only(z: np.ndarray, sigma: float) -> np.ndarray:
    w = np.clip(1 - slope_deg(blurred(z, WIDE), 50)[0] / FLAT_DEG, 0, 1)
    return w * slope_deg(blurred(z, sigma), 50)[0] + (1 - w) * slope_deg(z, 50)[0]


BELLS = (0.5, 0.75, 1.0, 1.5)
MENDS = {"now": lambda z: slope_deg(z, 50)[0], "wide": lambda z: slope_deg(z, 50, 2)[0]}
MENDS |= {f"smooth {b}": lambda z, b=b: slope_deg(blurred(z, b), 50)[0] for b in BELLS}
MENDS |= {f"smooth where flat {b}": lambda z, b=b: flat_only(z, b) for b in BELLS}
MENDS |= {f"less {n}": lambda z, n=n: np.sqrt(np.maximum(slope_deg(z, 50)[0] ** 2 - n**2, 0)) for n in (0.2, 0.3, 0.4, 0.5, 0.6)}


def why(kind, ours, lidar) -> None:
    core = ours[:, PAD:-PAD, PAD:-PAD]
    v = core[np.isfinite(core)]
    print("the map's heights are whole tenths:", f"{np.mean(np.isclose(v * 10, np.round(v * 10), atol=1e-3)):.3f} of pixels")
    for k in KINDS:
        at = np.flatnonzero(kind == k)
        steep = lambda zs: np.nanmean([np.nanmean(inside(slope_deg(z, 50)[0])) for z in zs])  # noqa: E731
        true = steep(lidar[at])
        miss = core[at] - lidar[at]
        miss = miss - np.nanmean(miss, (1, 2), keepdims=True)
        like = [np.nanmean(miss[:, :, n:] * miss[:, :, :-n]) / np.nanmean(miss**2) for n in (1, 2, 4)]
        alone = np.random.default_rng(1).permuted(miss.reshape(len(at), -1), axis=1).reshape(miss.shape)
        print(f"{k:12} lidar {true:.3f} deg; rounded to 0.1 m {steep(np.round(lidar[at], 1)) / true:.4f}; the map {steep(core[at]) / true:.3f}; miss sd {np.sqrt(np.nanmean(miss**2)):.2f} m, "
              f"alike at 1, 2, 4 pixels {like[0]:.2f} {like[1]:.2f} {like[2]:.2f}; lidar with the miss added at random spots {steep(lidar[at] + alone) / true:.3f}")
    low = np.flatnonzero(kind == "low")
    r = np.array([np.nanmean(inside(slope_deg(core[i], 50)[0])) / np.nanmean(inside(slope_deg(lidar[i], 50)[0])) for i in low])
    print("low squares one by one, times too steep:", *np.round(np.sort(r), 2))


def mends(kind, ours, lidar) -> None:
    nth = np.array([np.sum(kind[:i] == kind[i]) for i in range(len(kind))])
    truth = np.stack([inside(slope_deg(z, 50)[0]) for z in lidar])
    got = {}
    for name, rule in MENDS.items():
        s = np.stack([inside(rule(z)[PAD:-PAD, PAD:-PAD]) for z in ours])
        for part, on in (("pick", nth % 2 == 0), ("judge", nth % 2 == 1)):
            for k in KINDS:
                at = on & (kind == k)
                got[name, part, k] = np.nanmean(s[at]) / np.nanmean(truth[at]), np.nanmedian(np.abs(s[at] - truth[at]))
    def marks(name, part):
        ratio, miss = ({k: got[name, part, k][j] / (1 if j == 0 else got["now", part, k][1]) for k in KINDS} for j in (0, 1))
        moved = max(abs(ratio[k] / got["now", part, k][0] - 1) for k in KINDS[1:])
        return 1 / 1.1 <= ratio["low"] <= 1.1, moved <= 0.01, max(miss.values()) <= 1 and miss["low"] <= 0.9
    def show(name, part):
        print(f"{part:6}{name:24}", "  ".join(f"{k} {got[name, part, k][0]:.3f} ({got[name, part, k][1]:.3f})" for k in KINDS), marks(name, part))
    print("mean slope over lidar's, and the middle miss of a pixel in degrees; marks 1, 2, 3")
    for name in MENDS:
        show(name, "pick")
    good = [n for n in MENDS if n != "now" and all(marks(n, "pick")[1:])]
    if not good:
        return print("none keeps marks 2 and 3 on the squares that pick")
    best = min(good, key=lambda n: abs(np.log(got[n, "pick", "low"][0])))
    print("picked:", best)
    show("now", "judge")
    show(best, "judge")


if __name__ == "__main__":
    {"why": why, "mends": mends}[sys.argv[1]](*squares(Raw.default()))
