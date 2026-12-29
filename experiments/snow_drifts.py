"""Building comparison of snow on exposed ground and in drifts.

NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py rivers BASIN_CELLS.npz FLOW_DIR
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py cold
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py grid BUILD_ONLY.npz

Append --thaw to cross limited drifts with faster exposed melt.
Each row gives seed, fraction moved, relief, extra thaw fraction, scores and changes
from uniform cover. Grid scores are the three median ratios of check 5.7.
Rivers gives days by height, high February store, largest September mean
store (both mm), median error factors overall and in the coldest tenth,
then cold median predicted / observed. Cold gives days, Septembers with
snow and annual change in September store, columns in order of January
temperature then precipitation.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from snow_days import LEAST_MM, OFF, SHARE, SPREAD, YEARS, drawn, winter

from wold import rivers
from wold.engine.params import VALUE
from wold.engine.water import T_RAIN, PatchRule, SnowDays, snow_patches

ROOT = Path(__file__).parents[1]
SEEDS = range(3)
# Prior sensitivity to extra melt on the exposed patch, with and without drifts.
ARMS = [(strength, relief, 0.0) for strength, relief in
        ((0.0, np.inf), (0.5, np.inf), (0.6, np.inf), (0.8, np.inf), (0.6, 120.0))]
THAW = [(strength, 120.0, extra) for strength in (0.0, 0.6) for extra in (0.0, 0.25, 0.5, 1.0)]


def patches(t, p, transfer, days, noise, rain, melt, relief=np.inf, exposure=None, extra_thaw=0.0):
    if exposure is None:
        exposure = np.zeros_like(transfer)
    rule = PatchRule(melt, relief, extra_thaw, SPREAD, LEAST_MM)
    return snow_patches(t, p, transfer, exposure, SnowDays(days, noise, rain), rule)


def weather(years, seed):
    days = np.array(
        [[31, 28 + (y % 4 == 0), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] for y in years]
    ).ravel()
    noise = drawn(len(days), 1, seed)[0]
    rain = np.interp(SPREAD * noise, OFF, SHARE)
    rain[np.arange(31) >= days[:, None]] = 0
    return days, noise, rain / rain.sum(1, keepdims=True)


def compare(t, p, z, years, score):
    bands = np.digitize(z, [200, 400])
    print("cells", np.bincount(bands))
    for seed in SEEDS:
        w = weather(years, seed)
        for strength, relief, extra in ARMS:
            # Exposure proxy, a continuous rise between the card's two boundaries.
            exposure = np.clip((z - 200) / 200, 0, 1)
            cover, liquid, store = patches(
                t, p, strength * exposure, *w, VALUE["melt_open"], relief, exposure, extra
            )
            np.testing.assert_allclose(
                (p - liquid).sum(0), store[-1], atol=1e-7, rtol=0
            )
            result = score(cover, liquid, store, bands)
            if not strength and not extra:
                base = result
            print(
                seed,
                strength,
                relief,
                extra,
                result.round(5),
                "change",
                (result - base).round(5),
                flush=True,
            )


def cold():
    """A repeated synthetic year. Does a drift ever clear by September?"""
    years = range(2000, 2030)
    jan = np.repeat([-3.0, 0.0, 3.0], 3)
    rain = np.tile([80.0, 160.0, 320.0], 3)
    t = jan + 5 * (1 - np.cos(np.arange(12 * len(years))[:, None] * np.pi / 6))
    p = np.broadcast_to(rain, t.shape)

    def score(cover, liquid, store, bands):
        sept = store[8::12]
        return np.stack(
            [
                cover[12:].sum(0) / (len(years) - 1),
                (sept > 0).sum(0),
                (sept[-1] - sept[0]) / (len(years) - 1),
            ]
        )

    compare(t, p, np.full_like(jan, 500), years, score)


def grid(path):
    with np.load(path) as f:
        z = f["height"]
        t, p, seen = (f[k].astype(float) for k in ("tas", "rainfall", "snowLying"))
    assert t.shape == p.shape == seen.shape == (len(YEARS), 12, 3893)

    land = np.isfinite(z)
    z = z[land]
    t, p, seen = (a[..., land] for a in (t, p, seen))
    assert np.isfinite(t).all() and np.isfinite(p).all()

    def score(cover, liquid, store, bands):
        y = winter(seen)
        x = winter(cover.reshape(seen.shape))
        ratio = np.nanmean(np.where(np.isfinite(y), x, np.nan), 0) / np.maximum(
            np.nanmean(y, 0), 0.1
        )
        return np.array([np.nanmedian(ratio[bands == i]) for i in range(3)])

    compare(t.reshape(-1, len(z)), p.reshape(-1, len(z)), z, YEARS, score)


def basins(path, folder):
    from rain_passes import flows

    rows = {
        r["id"]: float(r["km2"])
        for r in csv.DictReader(open(ROOT / "checks/data/leak_basins.csv"))
        if r["part"] == "build"
    }
    with np.load(path) as f:
        ids, idx = np.unique(f["of"], return_inverse=True)
        assert set(ids) <= rows.keys()
        index = {s: i for i, s in enumerate(f["sq"])}
        at = np.array([index[s] for s in f["in_sq"]])
        weight = f["weight"]
        t, p, e, z = (
            f["f " + k].astype(float) for k in ("tas", "pr", "pet", "elevation")
        )
        rock = rivers.waiting_rock(f["f bedrock_class"], f["f superficial_class"])

    def mean(x):
        return np.bincount(idx, weight * x[at]) / np.bincount(idx, weight)

    cold = mean(t[:, [11, 0, 1]].mean(1))
    obs = np.stack([flows(Path(folder) / f"{i}.csv", rows[i], 2001, 19) for i in ids])
    valid = np.isfinite(obs).sum(1).min(1) >= 10

    def ratio(q):
        return q[:, [11, 0, 1]].mean(1) / q[:, 5:8].mean(1)

    real = ratio(np.nanmean(obs[valid], 1))
    low = cold[valid] <= np.quantile(cold[valid], 0.1)
    print(
        "valid, cold",
        len(real),
        low.sum(),
        cold[valid][low].min(),
        cold[valid][low].max(),
    )
    share = np.array(list(rivers.TWICE.values()))[rock][:, None]

    def errors(q):
        routed = (1 - share) * q + share * rivers.wait(q, rivers.TWICE_DAYS)
        pred = ratio(np.stack([mean(m) for m in routed.T], 1)[valid])
        miss = np.exp(np.abs(np.log(pred / real)))
        return [np.median(miss), np.median(miss[low]), np.median((pred / real)[low])]

    for rule in ("month_mean", "drawn_days"):
        print(
            rule,
            errors(rivers.monthly_runoff(t, p, e, table="simple", snow=rule)),
            flush=True,
        )

    def score(cover, liquid, store, bands):
        def years(x):
            return x.reshape(-1, 12, len(z))[1:].mean(0).T

        # Already partitioned. Clamp below the growth threshold so no second snowfall.
        q = rivers.soil_runoff(np.maximum(t, T_RAIN), years(liquid), e, table="simple", snow="month_mean")
        q = rivers.to_year(q, rivers.habitat.runoff(p, e))
        days = years(cover).sum(1)
        high = bands == 2
        return np.array(
            [
                *(np.median(days[bands == i]) for i in range(3)),
                np.median(years(store)[high, 1]),
                np.max(years(store)[:, 8]),
                *errors(q),
            ]
        )

    compare(np.tile(t.T, (11, 1)), np.tile(p.T, (11, 1)), z, range(2000, 2011), score)


if __name__ == "__main__":
    if sys.argv[-1] == "--thaw":
        sys.argv.pop()
        ARMS = THAW
    {"rivers": basins, "grid": grid, "cold": cold}[sys.argv[1]](*sys.argv[2:])
