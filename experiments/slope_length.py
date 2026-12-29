"""Building #8. uv run python experiments/slope_length.py"""

import numpy as np
from bypass_perch import DEEPEST_M, LEAKS, PR, SEEDS, SEEN, WELLS, run
from slab_length import lengths


def main():
    local = lengths()["local"]
    arms = {"whole": {}, "both": {"length": local}, "slope": {"slope_length": local},
            "mound": {"length": local, "slope_length": np.full_like(local, 550.)}}
    print("median MAE", np.abs(SEEN - np.median(SEEN)).mean())
    print("steps leak bypass seed arm MAE", *WELLS)
    for steps in (20, 80):
        for leak in LEAKS:
            for bypass in (False, True):
                for seed in (None, *SEEDS):
                    rain = np.array(PR)
                    if seed is not None:
                        rain *= np.random.default_rng(seed).uniform(0.75, 1.25, 12)
                        rain *= sum(PR) / rain.sum()
                    for arm, options in arms.items():
                        depths = run(rain, leak, steps, bypass, pet_scale=1., **options)[1:]
                        errors = np.abs(np.minimum(depths, DEEPEST_M).mean(axis=1) - SEEN)
                        assert np.isfinite(errors).all()
                        if arm == "whole":
                            base = errors
                        else:
                            errors -= base
                        print(steps, leak, bypass, seed, arm, *np.rint(1000 * np.r_[errors.mean(), errors]).astype(int))


if __name__ == "__main__":
    main()
