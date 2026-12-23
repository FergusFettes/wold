"""1.2 Slope of wold's 50 m ground against lidar at 50 m, and what 50 m, 250 m and 1 km lose of the slope at 10 m."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ground_data import AROUND_M, KINDS, lidar, slope_at, terrain  # noqa: E402

from wold.habitat import slope_deg  # noqa: E402

CHECK = dict(
    id="1.2", mark="mean slope at 50 m within a tenth of the lidar's on every kind of ground; the loss by pixel size reported", data=["checks/data/ground_*.npz", "os_terrain50"],
    licence="Open Government Licence v3 (Environment Agency lidar; Ordnance Survey Terrain 50)", kind="split", parts=["build", "test", "sealed"],
    levels=["full"], minutes=1, expected="FAIL on test: low ground 1.1 to 1.3 times too steep, the rest within 0.06. Written after build, before any test lidar was fetched",
)


def run(level, data):
    d = lidar(data)
    rows = {k: [] for k in KINDS}
    for k, x, y, z, ten in zip(d["kind"], d["x"], d["y"], d["mean"], d["slope10"], strict=True):
        wide = terrain(data, int(x), int(y), AROUND_M)
        p = AROUND_M // 50
        ours = wide[p : p + 20, p : p + 20]
        inside = lambda a: np.nanmean(slope_deg(a.astype(float), 50)[0][1:-1, 1:-1])  # noqa: E731
        rows[str(k)].append((inside(ours), inside(z), np.nanmean(ten), slope_at(wide, AROUND_M, 50), slope_at(wide, AROUND_M, 250), slope_at(wide, AROUND_M, 1000)))
    mean = {k.replace(" ", "_"): np.mean(v, 0) for k, v in rows.items() if v}
    ratio = {k: float(v[0] / v[1]) for k, v in mean.items()}
    value = max(max(r, 1 / r) for r in ratio.values())
    parts = {f"ours_over_lidar_{k}": r for k, r in ratio.items()} | {f"degrees_at_10_m_{k}": float(v[2]) for k, v in mean.items()}
    for j, res in ((3, "50_m"), (4, "250_m"), (5, "1_km")):
        parts |= {f"kept_at_{res}_{k}": float(v[j] / v[2]) for k, v in mean.items()}
    return dict(value=value, unit="times out, worst kind of ground", n=len(d["x"]), passed=value <= 1.1, parts=parts)
