"""How high floodplains stand over their rivers in cuts of several sizes, and in lidar (fine_cuts.yaml, the river's level).

uv run python experiments/fine_rivers.py OUT LINES     OUT as fine_cuts.py left it; LINES the national river lines; WOLD_RAW_PATH set"""

import sys
from pathlib import Path

import numpy as np
from fine_cuts import BOXES, SQUARES
from scipy import ndimage

from wold import habitat
from wold.engine.stream import ACROSS, NORTH, PIXEL_M, WEST
from wold.grid import Grid, block_mean, blocks
from wold.sources import Raw
from wold.sources.terrain import ea_lidar
from wold.store import fetch

RIVER_KM2, BESIDE_M = 20.0, 250.0


def truth(raw: Raw, lines: str, box: tuple) -> np.ndarray:
    """On squares of 50 m, the lidar's ground over the lidar's water in the nearest river of RIVER_KM2 or more, within BESIDE_M; the water is the lowest 10 m of nine squares."""
    ten = ea_lidar(raw, Grid("EPSG:27700", 10, *box))
    ground, low = block_mean(ten, 5), ndimage.minimum_filter(np.nanmin(blocks(ten, 5), -1), 3, mode="nearest")
    with np.load(lines) as z:
        r, c = np.divmod(z["cell"], ACROSS)
        r, c = r - round((NORTH - box[3]) / PIXEL_M), c - round((box[0] - WEST) / PIXEL_M)
        on = (r >= 0) & (r < ground.shape[0]) & (c >= 0) & (c < ground.shape[1]) & (z["area_km2"] >= RIVER_KM2)
    river = np.zeros(ground.shape, bool)
    river[r[on], c[on]] = True
    if not river.any():
        return np.full(ground.shape, np.nan)
    far, at = ndimage.distance_transform_edt(~river, return_indices=True)
    return np.where(~river & (far * PIXEL_M <= BESIDE_M), ground - low[tuple(at)], np.nan)


def main(out: str, lines: str) -> None:
    raw, k = Raw.default(download=False), habitat.NAMES.index("floodplain")
    for name, (x, y) in BOXES.items():
        if not Path(f"{out}/{name}-1000m").exists():
            continue
        box = (x, y, x + 5000, y + 5000)
        true = truth(raw, lines, box) if name in SQUARES else None
        fine = {}
        for res in (1000, 100, 50):
            f = fetch(box, "open", f"{out}/{name}-{res}m").fields
            share, h = (np.nan_to_num(f[v][..., k]) for v in ("site_fraction[class]", "height_over_stream[class]"))
            fine[res] = [v.repeat(res // PIXEL_M, 0).repeat(res // PIXEL_M, 1) for v in (share, h)]
            print(f"{name:10} {res:5} m: floodplain {share.mean():.1%}, {(share * h).sum() / max(share.sum(), 1e-9):.2f} m over its river", flush=True)
        if true is None:
            continue
        on = np.isfinite(true) & (fine[100][0] > 0.5) & (fine[50][0] > 0.5)
        if on.any():
            print(f"{name:10} beside large rivers, {on.sum() * PIXEL_M**2 / 1e6:.1f} km2 that both call floodplain: lidar {np.median(true[on]):.2f} m; "
                  + "; ".join(f"cells of {res} m {np.median(h[on]):.2f}, {np.median(np.abs(h - true)[on]):.2f} out in the middle" for res, (_, h) in fine.items() if res < 1000), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
