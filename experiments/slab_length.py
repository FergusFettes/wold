"""Building #8. uv run python experiments/slab_length.py LEVELS.csv (hill_leak format)."""

import csv
import sys

import numpy as np
from bypass_perch import LEAKS, PR, SEEDS, SEEN, SPLIT_M, WELLS, run, score
from slope_feeds import TOP_M


def lengths():
    # A tube stands for the midpoint of a strip draining to the next outlet.
    # The upper strip ends at the break of slope. II and III are the reference pair.
    sections = np.tile([SPLIT_M, TOP_M - SPLIT_M], (len(WELLS) + 1, 1))
    local = []
    for distance in [117, *(w[1] for w in WELLS.values())]:
        foot, top = (distance, 337) if distance < SPLIT_M else (117, distance)
        local.append([2 * foot, 2 * (top - SPLIT_M)])
    return {"whole": None, "sections": sections, "local": np.array(local)}


def main(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["well"] == "II"]
    seen = np.array([np.mean([float(r["depth_m"]) for r in rows if int(r["month"]) == m]) for m in range(1, 13)])
    print("II mean, swing, constant MAE, eleven median MAE", seen.mean(), np.ptp(seen),
          np.abs(0.30 - seen).mean(), np.abs(SEEN - np.median(SEEN)).mean())
    print("steps K bypass seed arm II_mean II_swing II_MAE eleven_MAE", *WELLS)
    for steps in (20, 80):
        for leak in LEAKS:
            for bypass in (False, True):
                for seed in (None, *SEEDS):
                    rain = np.array(PR)
                    if seed is not None:
                        rain *= np.random.default_rng(seed).uniform(0.75, 1.25, 12)
                        rain *= sum(PR) / rain.sum()
                    for name, length in lengths().items():
                        depths = run(rain, leak, steps, bypass, length=length, pet_scale=1.0)
                        values = score(depths, seen)
                        assert np.isfinite(values).all()
                        if name == "whole":
                            base = values
                        else:
                            values = values - base
                        print(steps, leak, bypass, seed, name, *np.rint(values * 1000).astype(int))


if __name__ == "__main__":
    main(sys.argv[1])
