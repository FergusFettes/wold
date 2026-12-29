"""Building #8. uv run python experiments/pressure_leak.py LEVELS.csv (as hill_leak.py)."""

import csv
import sys

import numpy as np
from hill_leak import PET, PR, SOIL_M, TAS, WAY_M
from hill_leak import WELLS as TUBES
from slope_wells import DEEPEST_M, LEAKS, MEASURED, RATIO, SPLIT_M, TEXTURE, UPPER, WELLS

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.settings import PROFILES

# Blumstock Table II in slope_wells.yaml, rounded to cm, in WELLS order.
SEEN = np.array([6, 17, 30, 9, -2, -1, -3, 4, -4, 52, 33]) / 100
SEEDS = (52, 53, 54)


def run(site, rain, leak, pressure, steps):
    degrees, texture, height = site
    one = np.ones((1, 1))
    places = Places(
        ["tube"], ["steep"], one, SOIL_M * one, height * one, 0 * one,
        np.full((1, 1), texture), slope=np.tan(np.radians(degrees)) * one,
        to_channel=np.array([WAY_M]), perch=SOIL_M * one, perch_leak=leak * one,
    )
    e = Engine(places, ["simple"], ["simple"], ["off"], cover="grass",
               steps=STEPS | {"simple": steps}, pressure_leak=pressure,
               double_slope=PROFILES["integration"].double_slope)
    climate = {"tas": np.array(TAS), "pr": rain, "pet": np.multiply(PET, MEASURED)}
    for _ in range(8):
        out = e.year({k: v[None, None] for k, v in climate.items()})
    assert np.abs(e.residual()).max() < 1e-7
    return out["water_depth"][0, 0, 0], e.sent[0, 0].copy()


def score(rain, leak, pressure, steps, seen):
    _, sent = run(UPPER, rain, leak, pressure, steps)
    fed = rain + RATIO * sent
    gley = TUBES["II"]
    depths, _ = run((gley["degrees"], gley["texture"], gley["height"]), fed, leak, pressure, steps)
    depths = np.minimum(depths, gley["hole"])
    means = []
    for soil, distance, degrees in WELLS.values():
        low = distance < SPLIT_M
        site = degrees, TEXTURE[soil], 5.0 if low else UPPER[2]
        d, _ = run(site, fed if low else rain, leak, pressure, steps)
        means.append(np.minimum(d, DEEPEST_M).mean())
    errors = np.abs(means - SEEN)
    return np.r_[np.ptp(depths), abs(np.ptp(depths) - np.ptp(seen)),
                 np.abs(depths - seen).mean(), errors.mean(), errors]


def main(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["well"] == "II"]
    seen = np.array([np.mean([float(r["depth_m"]) for r in rows if int(r["month"]) == m]) for m in range(1, 13)])
    print("observed range, constant 0.30 error, best single depth error on eleven",
          np.ptp(seen), np.abs(0.30 - seen).mean(), np.abs(SEEN - np.median(SEEN)).mean())
    print("steps leak seed | II range, range error, monthly MAE, eleven MAE | absolute errors", *WELLS)
    for steps in (20, 80):
        for leak in LEAKS:
            for seed in (None, *SEEDS):
                rain = np.array(PR)
                if seed is not None:
                    # As in rain_days.py, perturb months. Hold the annual total fixed.
                    rain *= np.random.default_rng(seed).uniform(0.75, 1.25, 12)
                    rain *= sum(PR) / rain.sum()
                a, b = [score(rain, leak, on, steps, seen) for on in (False, True)]
                doubled = score(rain, 2 * leak, False, steps, seen)
                for name, values in (("off", a), ("on", b), ("delta", b - a), ("vs_double", b - doubled)):
                    print(steps, leak, seed, name, *(f"{v:.4f}" for v in values))


if __name__ == "__main__":
    main(sys.argv[1])
