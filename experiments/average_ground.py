"""Check the average year through MapGround and weald's drought calculation."""

import argparse

import numpy as np
from weald.processes import rates, water

from wold import MapGround, Raw, Warmed, fetch


def replay(store, bounds, raw):
    tile = fetch(bounds, "open", store)

    def run(weather):
        ground = MapGround(store, bounds, weather=weather, block=2, shore=False, yearly_level=True)
        assert ground.pet_form == "sun"
        out = ground.forcing(range(2))
        return {k: v[:, *ground.at].astype(float) for k, v in out.items()
                if k in ("tas", "pet", "pr", "site_fraction", "soil_depth", "water_depth", "aet_pet_tm")}

    def scores(v):
        share = v["site_fraction"][-1]
        climate = [v[k].transpose(1, 0, 2)[:, None] for k in ("pr", "pet", "tas")]
        met = water.forclim_bucket(*climate, water.AWC_PER_M * v["soil_depth"][-1])
        slopes = rates.drought_line_b(["oak", "beech", "pine"], "hard", "sun")
        loss = np.clip((1 - met[..., None]) * slopes, 0, 1)
        summer = v["water_depth"][-1, ..., 5:8].mean(-1)
        wet = np.isfinite(summer) & (share > 0)
        depth = np.average(summer[wet], weights=share[wet])
        return np.r_[v["pet"][-1].sum(-1).mean(), 1000 * depth, 100 * ((1 - met) * share).sum(-1).mean(),
                     100 * (loss * share[..., None]).sum(1).mean(0)]

    plain = run(None)
    base = scores(plain)
    print("cells", len(plain["tas"][0]), "control", base)
    for degrees in (0, 1, 2, 4):
        for rain in (0.8, 1, 1.2):
            v = run(Warmed.average(tile, raw, degrees, rain=rain))
            if degrees == 0 and rain == 1:
                for k in v:
                    np.testing.assert_array_equal(v[k], plain[k])
            change = scores(v) - base
            assert np.isfinite(change).all()
            print(degrees, rain, change.round(4))


def test_average_ground(store):
    from conftest import BOX

    replay(store[0], BOX.bounds, store[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("bounds", type=float, nargs=4)
    args = parser.parse_args()
    replay(args.store, args.bounds, Raw.default())
