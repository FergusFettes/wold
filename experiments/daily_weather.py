"""Building comparison on COSMOS-UK daily observations. See daily_weather.yaml."""

import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd

from wold.engine.water import DAY_SPREAD, SNOW_WET_PERSIST, snow_days_weather

URL = ("https://cosmos-api.ceh.ac.uk/collections/1D/locations/{}?"
       "datetime=2015-01-01T00:00:00Z/2022-12-31T00:00:00Z&parameter-name=ta,precip")


def observations(site):
    with urllib.request.urlopen(URL.format(site), timeout=30) as response:
        c = json.load(response)["coverages"][0]
    ix = pd.to_datetime(c["domain"]["axes"]["t"]["values"], utc=True)
    frame = pd.DataFrame({k: c["ranges"][k]["values"] for k in ("ta", "precip")}, index=ix)
    print(site, hashlib.sha256(frame.to_csv().encode()).hexdigest())
    frame = frame.reindex(pd.date_range("2015-01-01", "2022-12-31", tz="UTC"))
    return list(frame.groupby([frame.index.year, frame.index.month]))


def longest(mask):
    return np.diff(np.flatnonzero(~np.r_[False, mask, False])).max() - 1


def metrics(t, p):
    return np.array([longest(p >= 1), longest(t < 0), p.max()])


def compare(months, seed):
    # Model year zero is leap. Begin on the year before a leap year.
    args = (96, seed, 36)
    wet, _ = snow_days_weather(*args, persistence=SNOW_WET_PERSIST)
    burst, _ = snow_days_weather(*args, bursts=True)
    same, _ = snow_days_weather(*args, persistence=SNOW_WET_PERSIST, bursts=True)
    rng = np.random.default_rng(seed)
    for i, ((_, m), obs) in enumerate(months):
        n = len(obs)
        assert n == burst.days[i]
        order = rng.permutation(n)
        if obs.isna().any().any() or obs.precip.min() < 0:
            continue
        t, p = obs.ta.to_numpy(), obs.precip.to_numpy()
        truth = metrics(t, p)
        temp = t.mean() + DAY_SPREAD * burst.noise[i, :n]
        rain = p.sum() * burst.rain[i, :n]
        assert abs(temp.mean() - t.mean()) < 1e-10 and abs(rain.sum() - p.sum()) < 1e-10
        arms = [metrics(np.full(n, t.mean()), np.full(n, p.mean())),
                metrics(temp, p.sum() * wet.rain[i, :n]),
                metrics(temp, p.sum() * same.rain[i, :n]),
                metrics(temp[order], rain[order]), metrics(temp, rain)]
        yield m, truth, np.array(arms)


def main():
    results = {}
    for site in "BUNNY CARDT CRICH GLENS LIZRD".split():
        months = observations(site)
        results[site] = [list(compare(months, seed)) for seed in range(33, 36)]
        assert results[site][0], site
    for winter in (False, True):
        print("winter only", winter)
        pool, distances = [], []
        for site, runs in results.items():
            paired = np.array([[np.vstack((truth, arms)) for m, truth, arms in run
                                if not winter or m in (11, 12, 1, 2, 3)] for run in runs])
            errors = np.abs(paired[:, :, 1:] - paired[:, :, :1])
            ranked = np.sort(paired, axis=1)
            distances.append(np.abs(ranked[:, :, 1:] - ranked[:, :, :1]).mean(1))
            pool.append(errors)
            diff = errors.mean(1)[:, 4] - errors.mean(1)[:, 1]
            print(site, errors.shape[1], diff.min(0).round(3), diff.max(0).round(3))
        mae = np.concatenate(pool, axis=1).mean(1)
        print("mean station W1", np.mean(distances, axis=0).round(3))
        print("steady, wet, gamma only, shuffled, bursts", mae.round(3))
        print("paired vs wet", (mae[:, 4] - mae[:, 1]).round(3))
        print("paired vs shuffled", (mae[:, 4] - mae[:, 3]).round(3))


if __name__ == "__main__":
    main()
