"""Replay an average year. Supply an open sun store and its bounds in metres."""

import argparse

import numpy as np
from weald.processes import rates, water

from wold import Raw, Warmed, fetch


def replay(tile, raw):
    f = tile.fields
    land = f["land_fraction"] >= 0.5
    depth = f["soil_depth[class]"][land].astype(float)
    share = f["site_fraction[class]"][land].astype(float)

    def drought(year, slopes="sun"):
        two = [np.repeat(year[k][land][:, None, None, :], 2, axis=2) for k in ("pr", "pet", "tas")]
        met = water.forclim_bucket(*two, water.AWC_PER_M * depth)
        b = rates.drought_line_b(["oak", "beech", "pine"], "hard", slopes)
        loss = np.clip((1 - met[..., None]) * b, 0, 1)
        return 100 * np.r_[((1 - met) * share).sum(-1).mean(), (loss * share[..., None]).sum(1).mean(0)]

    sun = {k: f[k].astype(float) for k in ("tas", "pr", "pet_sun")}
    sun["pet"] = sun.pop("pet_sun")
    print("land cells", land.sum())
    for slopes, base in (("runs", sun | {"pet": f["pet"].astype(float)}), ("sun", sun)):
        print("annual demand, drought points", base["pet"][land].sum(-1).mean(), drought(base, slopes))
    control = drought(sun)
    for degrees in (0, 1, 2, 4):
        for rain in (0.8, 1, 1.2):
            year = Warmed.monthly(tile, raw, degrees, rain=rain)
            if not degrees and rain == 1:
                for k in sun:
                    np.testing.assert_array_equal(year[k][land], sun[k][land])
            change = drought(year) - control
            assert np.isfinite(change).all()
            print(degrees, rain, (year["pet"] - sun["pet"])[land].sum(-1).mean(), change)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store")
    p.add_argument("bounds", type=float, nargs=4)
    args = p.parse_args()
    replay(fetch(args.bounds, "open", args.store), Raw.default())


def test_made_up_box(store):
    """Run with the fixtures in tests/conftest.py."""
    from conftest import BOX

    replay(fetch(BOX.bounds, "open", store[0]), store[2])
