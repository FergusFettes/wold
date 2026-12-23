"""1.1 Height of wold's 50 m ground against the mean of England's lidar in the same pixel."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ground_data import KINDS, lidar, terrain  # noqa: E402

CHECK = dict(
    id="1.1", mark="nine pixels in ten within 1 m on low ground", data=["checks/data/ground_*.npz", "os_terrain50"],
    licence="Open Government Licence v3 (Environment Agency lidar; Ordnance Survey Terrain 50)", kind="split", parts=["build", "test", "sealed"],
    levels=["full"], minutes=1, expected="PASS on test: 0.87 to 0.95 on low ground, hills 0.75 to 0.87. Written after build, before any test lidar was fetched",
)


def run(level, data):
    d = lidar(data)
    miss = {k: [] for k in KINDS}
    for k, x, y, z in zip(d["kind"], d["x"], d["y"], d["mean"], strict=True):
        miss[str(k)].append((terrain(data, int(x), int(y), 0) - z).ravel())
    miss = {k: np.concatenate(v) for k, v in miss.items() if v}
    miss = {k: v[np.isfinite(v)] for k, v in miss.items()}
    low = miss["low"]
    value = float(np.mean(np.abs(low) < 1))
    parts = {f"within_1_m_{k.replace(' ', '_')}": float(np.mean(np.abs(v) < 1)) for k, v in miss.items()}
    parts |= {f"middle_miss_{k.replace(' ', '_')}": float(np.median(np.abs(v))) for k, v in miss.items()}
    parts["lean_low"] = float(np.median(low))
    return dict(value=value, unit="share of low pixels within 1 m", better="higher", n=len(low), passed=value >= 0.9, parts=parts)
