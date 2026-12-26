"""Water in the soil of a British hillside beside the engine's rule for it: Dun Fell (hill_soil.yaml).

uv run python experiments/hill_soil.py forecast          reads no water level
uv run python experiments/hill_soil.py score DATA.csv    DATA: soil_river-_hydrology_uk_riparian_observatories_data.csv, EIDC 70109fe8, Open Government Licence"""

import csv
import math
import sys
from unittest.mock import patch

import numpy as np

from wold.engine import Engine, Places
from wold.engine import core

# the square 371000 531000 of wold-gb, average year; the wells stand some 60 m lower
TAS = [-0.42, -0.49, 0.38, 2.29, 5.77, 8.48, 10.38, 10.12, 8.16, 5.00, 2.02, -0.29]
PR = [165.6, 157.4, 125.8, 107.2, 99.6, 108.6, 136.6, 156.6, 155.9, 169.1, 161.0, 184.4]
PET = [0.0, 0.0, 6.5, 27.6, 63.3, 86.3, 99.7, 87.1, 61.1, 36.3, 14.7, 0.0]
SLOPE, LENGTH_M, SOIL_M, LEAKS = 0.31, 150.0, 1.0, (0.2, 1.0)  # 1 m lidar at DF2, land uphill for each metre of width; horizons to 1.0 m; mm a day, hill_speed.yaml
FLAT_M = 0.25  # the simplest rule: the foot of DF2's topsoil, where its grey colours begin, all year
HOLE_M = 0.99  # DF2's sensor; it sees no water below, so no rule is told deeper
GROUND = {"DF2": 695.72, "DF5": 692.73}  # m, surveyed. The only two with a sensor for water; the other four are these two, moved
MONTHS = "J F M A M J J A S O N D".split()


def over(z, k):
    """The mean over the depth, mm a day, of speeds `k` (m a day) at depths `z`, a straight line in the log between them and the same beyond."""
    at = (np.arange(1000) + 0.5) / 1000
    return lambda deep: np.vectorize(lambda d: 1000 * np.exp(np.interp(at * d, z, np.log(k))).mean())(np.maximum(deep, 0.01))


SPEEDS = {
    "texture": None,
    "podzol (Svartberget)": core.hill_speed,
    "Hafren podzol": over([0.14, 0.25], [1.214, 0.092]),  # Chappell 1996 table 3 at 0.25 to 0.45 m; the top borrowed from Greenholes
    "Greenholes gley": over([0.14, 0.285], [1.214, 0.0029]),  # Chappell & Lancaster 2007 table Ia, slug tests
}


def depths(name: str, leak: float) -> np.ndarray:
    """Depth to water by month, m, in the average year."""
    one = np.ones((1, 1))
    p = Places(["DF"], ["steep"], one, SOIL_M * one, 20 * one, 0 * one, np.full((1, 1), "clay_loam"), slope=SLOPE * one, to_channel=np.array([LENGTH_M / 2]), perch=SOIL_M * one, perch_leak=leak * one)
    year = {k: np.array(v, float)[None, None] for k, v in (("tas", TAS), ("pr", PR), ("pet", PET))}
    with patch.object(core, "hill_speed", SPEEDS[name] or core.hill_speed):
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", hill_speed="texture" if name == "texture" else "podzol", steps=core.STEPS | {"simple": 20})
        for _ in range(8):
            y = e.year(year)
    assert np.abs(e.residual()).max() < 1e-6
    return np.minimum(y["water_depth"][0, 0, 0], HOLE_M)


def arms() -> dict:
    return {f"{n}, leak {k}": depths(n, k) for n in SPEEDS for k in LEAKS} | {f"flat, {FLAT_M} m": np.full(12, FLAT_M)}


def told(v) -> str:
    return " ".join(f"{x:5.2f}" for x in v)


def forecast() -> None:
    print("depth to water, m".ljust(34), " ".join(f"{m:>5}" for m in MONTHS))
    for n, v in arms().items():
        print(n.ljust(34), told(v))
    print("mean speed through the soil, m a day:", {n: round(float(f(np.array(SOIL_M))) / 1000, 3) for n, f in SPEEDS.items() if f})


def score(path: str) -> None:
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    head = rows[0]
    when = next(i for i, h in enumerate(head) if "date" in h.lower() or "time" in h.lower())
    print("time column", head[when], "| first", rows[1][when], "| last", rows[-1][when])
    seen = {}
    for well, top in GROUND.items():
        at, by = head.index(f"{well}_WT"), {}
        for r in rows[1:]:
            try:
                v = float(r[at])
            except (ValueError, IndexError):
                continue
            if math.isfinite(v):
                day = r[when].split()[0].split("T")[0].replace("-", "/").split("/")
                month, year = (int(day[1]), day[0]) if len(day[0]) == 4 else (int(day[1]), day[2])
                by.setdefault((year, month), []).append(top - v)
        full = {k: np.mean(v) for k, v in by.items() if len(v) >= 20 * 24}
        seen[well] = np.array([np.mean([v for (_, m), v in full.items() if m == k]) if any(m == k for _, m in full) else np.nan for k in range(1, 13)])
        every = np.concatenate([np.array(v) for v in by.values()])
        print(f"{well}: {len(full)} months of 20 days or more, {len(every)} hours; depth, tenths and middle {np.quantile(every, (0.1, 0.5, 0.9)).round(2)}")
        print("  seen".ljust(34), told(seen[well]))
    ok = np.isfinite(seen["DF2"])
    for n, v in arms().items():
        print(n.ljust(34), told(v), f"  DF2: mean miss {np.abs(v - seen['DF2'])[ok].mean():.2f} m, lean {(v - seen['DF2'])[ok].mean():+.2f}")


if __name__ == "__main__":
    forecast() if sys.argv[1] == "forecast" else score(sys.argv[2])
