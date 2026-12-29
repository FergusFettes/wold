"""Building #8. As pressure_leak.py, with both parts of the slope in one Engine."""

import csv
import sys

import numpy as np
from hill_leak import PET, PR, SOIL_M, TAS, WAY_M
from hill_leak import WELLS as TUBES
from pressure_leak import SEEDS, SEEN
from slope_wells import DEEPEST_M, LEAKS, MEASURED, RATIO, SPLIT_M, TEXTURE, UPPER, WELLS

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.settings import PROFILES


def slope():
    # Each tube gets its own section. Vary only the part holding the tube.
    g = TUBES["II"]
    foot = g["degrees"], g["texture"], g["height"]
    pairs = [(foot, UPPER)]
    indices = [0]
    for soil, distance, degrees in WELLS.values():
        high = distance >= SPLIT_M
        pairs.append((foot, (degrees, TEXTURE[soil], UPPER[2])) if high else
                     ((degrees, TEXTURE[soil], foot[2]), UPPER))
        indices.append(int(high))
    return pairs, indices


def run(rain, leak, steps, bypass, *, length=None, slope_length=None, pet_scale=MEASURED):
    pairs, indices = slope()
    one = np.ones((len(pairs), 2))
    degrees, texture, height = [np.array([[s[k] for s in pair] for pair in pairs]) for k in range(3)]
    places = Places(
        ["II", *WELLS], ["lower_slope", "upper_slope"], one * [1, RATIO] / (1 + RATIO),
        SOIL_M * one, height, 0 * one, texture, slope=np.tan(np.radians(degrees)),
        slab_length=length, slope_length=slope_length, to_channel=np.full(len(pairs), WAY_M), perch=SOIL_M * one, perch_leak=leak * one,
    )
    e = Engine(places, ["simple"], ["simple"], ["off"], cover="grass",
               steps=STEPS | {"simple": steps}, downhill=True, bypass_perch=bypass,
               double_slope=PROFILES["integration"].double_slope)
    climate = {"tas": TAS, "pr": rain, "pet": np.multiply(PET, pet_scale)}
    for _ in range(8):
        out = e.year({k: np.tile(v, (1, len(pairs), 1)) for k, v in climate.items()})
    assert np.abs(e.residual()).max() < 1e-7
    return out["water_depth"][0, np.arange(len(pairs)), indices]


def score(depths, seen):
    tube = np.minimum(depths[0], TUBES["II"]["hole"])
    errors = np.abs(np.minimum(depths[1:], DEEPEST_M).mean(axis=1) - SEEN)
    return np.r_[tube.mean(), np.ptp(tube), np.abs(tube - seen).mean(), errors.mean(), errors]


def main(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["well"] == "II"]
    seen = np.array([np.mean([float(r["depth_m"]) for r in rows if int(r["month"]) == m]) for m in range(1, 13)])
    print("II mean, swing, constant error", seen.mean(), np.ptp(seen), np.abs(0.30 - seen).mean())
    print("steps K seed arm II_mean II_swing II_MAE eleven_MAE", *WELLS)
    for steps in (20, 80):
        for leak in LEAKS:
            for seed in (None, *SEEDS):
                rain = np.array(PR)
                if seed is not None:
                    rain *= np.random.default_rng(seed).uniform(0.75, 1.25, 12)
                    rain *= sum(PR) / rain.sum()
                a, b = [score(run(rain, leak, steps, on), seen) for on in (False, True)]
                for name, values in (("both", a), ("bypass", b), ("delta", b - a)):
                    print(steps, leak, seed, name, *np.rint(values * 1000).astype(int))


if __name__ == "__main__":
    main(sys.argv[1])
