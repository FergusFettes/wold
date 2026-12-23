"""Floodplain below its river's bank, on lidar at 10 m, build squares only (backswamps.yaml).   uv run python experiments/backswamps.py     seconds"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyflwdir
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from ground_data import river  # noqa: E402

from wold.sources import Raw  # noqa: E402

PLAIN_M, OVER_M, BANK_M, REACH_M, WATER_M = 500, 3.0, (10, 40), 100, 0.3


def main() -> None:
    data = SimpleNamespace(part="build", raw=Raw.default(download=False), file=lambda name: ROOT / "checks/data" / name)
    d = np.load(ROOT / "checks/data/ground_build.npz")
    seen = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(d["x"], d["y"], strict=True))}
    squares = river(data)
    means = {s["lidar"].tobytes(): s for s in squares}
    rows = []
    for (x, y), i in seen.items():
        s = means.get(d["mean"][i].astype(float).tobytes())
        if s is None:
            continue
        with np.load(ROOT / f"out/ground/build-squares/{x}_{y}.npz") as f:
            z, low = f["arr_0"].astype(float), f["arr_1"].astype(float)
        at = np.stack([s["r"], s["c"]], 1) * 5 + 2.0  # channel pixels, in 10 m pixels
        p = np.stack(np.mgrid[0:100, 0:100], -1).reshape(-1, 2)
        far, k = cKDTree(at).query(p)
        far, level = far.reshape(100, 100) * 10, s["seen"][k].reshape(100, 100)
        water = (far <= 75) & (low <= level + WATER_M)
        if water.sum() < 10:
            continue
        off = ndimage.distance_transform_edt(~water) * 10
        plain = (off > 0) & (off <= PLAIN_M) & (z - level < OVER_M) & np.isfinite(z)
        beside = plain & (off >= BANK_M[0]) & (off <= BANK_M[1])
        if beside.sum() < 20:
            continue
        near = cKDTree(np.argwhere(beside)).query_ball_point(at, REACH_M / 10)
        ground = z[beside]
        top = np.array([np.median(ground[n]) if len(n) >= 5 else np.nan for n in near])[k].reshape(100, 100)
        back = plain & (off > BANK_M[1]) & np.isfinite(top)
        held = np.where(water | ~np.isfinite(z), -9999, z).astype("float32")
        filled = pyflwdir.dem.fill_depressions(held, nodata=-9999)[0]
        rows.append(dict(kind=s["kind"], under=(top - z)[back], over=(z - level)[back], bank=(top - level)[back], hole=(filled - z)[back]))
    print(f"{'':14s}{'squares':>8s}{'plain km2':>10s}{'bank over water':>16s}{'plain over water':>17s}{'below bank':>11s}  depth under, middle and deepest tenth of plain   over 0.5 m under   hollows over 0.1 m, share and middle depth")
    for kind in (*dict.fromkeys(r["kind"] for r in rows), "all"):
        some = [r for r in rows if kind in (r["kind"], "all")]
        u, o, b, h = (np.concatenate([r[k] for r in some]) for k in ("under", "over", "bank", "hole"))
        if len(u):
            print(f"{kind:14s}{len(some):8d}{len(u) / 1e4:10.1f}{np.median(b):16.2f}{np.median(o):17.2f}{(u > 0).mean():11.0%}  {np.median(u[u > 0]):12.2f}{np.percentile(u, 90):12.2f}{(u > 0.5).mean():34.0%}{(h > 0.1).mean():22.1%}{np.median(h[h > 0.1]) if (h > 0.1).any() else 0:8.2f}")
    print("share of a square's plain over 0.5 m under its bank, by square, tenths:", np.percentile([np.mean(r["under"] > 0.5) for r in rows if len(r["under"]) > 500], range(10, 100, 20)).round(2))
    print("spread of the plain's height within a square, m: middle", np.median([np.std(r["over"]) for r in rows if len(r["over"]) > 500]).round(2))


if __name__ == "__main__":
    main()
