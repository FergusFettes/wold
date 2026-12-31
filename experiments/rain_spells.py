"""Building on complete adjacent MIDAS months. See rain_spells.yaml."""

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from daily_weather import metrics
from day_rain import rain, warmth
from day_spread import ROOT
from snow_days import YEARS

from wold.engine.water import DAY_SPREAD, SNOW_WET_PERSIST, snow_days_weather


def draws(seed):
    # Align February with the calendar. 1971 is three years past leap year.
    args = (12 * len(YEARS), seed, 36)
    wet, burst, spells = [
        snow_days_weather(*args, persistence=p, bursts=b)[0]
        for p, b in [(SNOW_WET_PERSIST, False), (None, True), (SNOW_WET_PERSIST, True)]
    ]
    for arm in (wet, burst, spells):
        assert np.array_equal(arm.noise, wet.noise)
        assert np.max(abs(arm.noise.sum(1))) < 1e-10
        assert np.max(abs(arm.rain.sum(1) - 1)) < 1e-10
    return wet, burst, spells


def complete(folder, name, lengths):
    t = warmth(folder / "daily-temperature" / name)
    p = rain(folder / "daily-rain" / name)
    start = date(YEARS.start, 1, 1)
    months = {}
    for k, n in enumerate(lengths):
        assert start.day == 1 and start.month == k % 12 + 1
        days = [start + timedelta(i) for i in range(n)]
        start += timedelta(int(n))
        if all(d in t and d in p and p[d] >= 0 for d in days):
            obs = np.array([(t[d], p[d]) for d in days]).T
            if np.isfinite(obs).all():
                months[k] = obs
    return months


def scores(months, arms):
    windows = []
    previous = None
    for k, obs in months.items():
        t, p = obs
        n = len(t)
        current = np.array([obs, [np.full(n, t.mean()), np.full(n, p.mean())],
                            *[[t.mean() + DAY_SPREAD * a.noise[k, :n],
                               p.sum() * a.rain[k, :n]] for a in arms]])
        assert np.max(abs(current[:, 1].sum(1) - p.sum())) < 1e-10
        assert np.max(abs(current[:, 0].mean(1) - t.mean())) < 1e-10
        if k - 1 in months:
            windows.append([metrics(*pair) for pair in np.concatenate((previous, current), axis=2)])
        previous = current
    ranked = np.sort(windows, axis=0)
    return abs(ranked[:, 1:] - ranked[:, :1]).mean(0)


def main(folder):
    with open(ROOT / "checks/data/midas_split.csv") as stream:
        build = {r["src_id"].zfill(5): int(float(r["y"]) // 200000)
                 for r in csv.DictReader(stream) if r["part"] == "build"}
    runs = [draws(seed) for seed in range(3)]
    errors, regions = [], []
    for path in sorted((folder / "daily-rain").iterdir()):
        key = path.name[:5]
        if key not in build or key == "01086" or not (folder / "daily-temperature" / path.name).is_dir():
            continue
        months = complete(folder, path.name, runs[0][0].days)
        count = sum(k - 1 in months for k in months)
        if count < 20:
            continue
        score = np.array([scores(months, arms) for arms in runs])
        errors.append(score)
        regions.append(build[key])
        delta = score[:, -1] - score[:, -2]
        print(key, count, delta[:, 0].round(3), delta[:, 2].round(3))
    errors = np.array(errors)
    print("steady, wet, bursts, spells", errors.mean(0).round(4))
    for region in sorted(set(regions)):
        rest = errors[np.array(regions) != region]
        print("omit", region, (rest[:, :, -1] - rest[:, :, -2]).mean(0).round(4))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
