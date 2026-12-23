"""Days a year a river stands over its natural bank, from its area and rock, fitted on the build gauges (floods.yaml).

uv run python experiments/floods_rule.py"""

import csv
from pathlib import Path

import numpy as np
from floods_bank import measure
from floods_seen import gauges

ROOT = Path(__file__).parents[1]
basin = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/flood_basins.csv"))}
g = [r for r in gauges("build") if r["id"] in basin]
m = [measure(r["q"], r["year"], r["month"]) for r in g]
days, longest, wet, winter = (np.array([v[k] for v in m]) for k in ("days", "longest", "wet_year", "winter"))
col = lambda k: np.array([float(basin[r["id"]][k]) for r in g])  # noqa: E731
km2, chalk, other, slope = col("km2"), col("chalk"), col("limestone") + col("sand"), col("slope")
months = np.stack([col(f"m{k + 1}") for k in range(12)], 1)
area = np.array([int(r["id"]) // 1000 for r in g])
y, one = np.log(days), np.ones(len(g))
print(len(g), "build gauges,", len(np.unique(area)), "areas; chalk over half", (chalk > 0.5).sum())


def fit(X, on):
    """Least absolute error, by reweighting."""
    w = np.ones(on.sum())
    for _ in range(100):
        b = np.linalg.lstsq(X[on] * w[:, None], y[on] * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(y[on] - X[on] @ b), 0.02))
    return b


def left_out(X):
    p = np.empty(len(y))
    for a in np.unique(area):
        p[area == a] = X[area == a] @ fit(X, area != a)
    return p


rules = {"one number": [one], "area": [one, np.log(km2)], "rock": [one, chalk, other], "area and rock (the rule)": [one, np.log(km2), chalk, other],
         "with slope": [one, np.log(km2), chalk, other, np.log(slope)], "months of the model": [one, np.log(months.max(1) / months.min(1))]}
base = None
for name, X in rules.items():
    X = np.stack(X, 1)
    e = np.abs(y - left_out(X))
    base = np.median(e) if base is None else base
    print(f"{name:26s} left out: middle factor {np.exp(np.median(e)):.2f}, error {np.median(e) / base:.2f} of one number's, within 2 {np.mean(e < np.log(2)):.0%}   {fit(X, np.ones(len(y), bool)).round(3)}")
print("longest over yearly days", np.quantile(longest / days, [0.1, 0.5, 0.9]).round(2), " wettest of ten over mean", np.quantile(wet / days, [0.1, 0.5, 0.9]).round(2),
      " winter share", np.quantile(winter, [0.1, 0.5, 0.9]).round(2))
for name, q in (("chalk over half", chalk > 0.5), ("other water-bearing over half", other > 0.5), ("neither, under 100 km2", (chalk + other < 0.3) & (km2 < 100)), ("neither, over 100", (chalk + other < 0.3) & (km2 >= 100))):
    if q.sum():
        print(f"{name:32s}{q.sum():4d}  days {np.quantile(days[q], [0.25, 0.5, 0.75]).round(1)}  longest {np.median(longest[q]):.1f}")

swing, runoff = np.log(months.max(1) / months.min(1)), np.log(col("mean_flow") * 31557.6 / km2)
print("\nafter the first look: chosen on build, so only the test can prove them. Mean factor beside the middle one")
more = {"one number": [one], "chalk": [one, chalk], "model's months": [one, swing], "runoff": [one, runoff], "chalk, months": [one, chalk, swing], "chalk, runoff": [one, chalk, runoff]}
for name, X in more.items():
    X = np.stack(X, 1)
    p = left_out(X)
    e = np.abs(y - p)
    each = [np.median(np.abs(y - left_out(X))[area == a]) - np.median(np.abs(y - left_out(np.stack([one], 1)))[area == a]) for a in np.unique(area)]
    print(f"{name:16s} middle {np.exp(np.median(e)):.2f} ({np.median(e) / base:.2f} of one number's), mean {np.exp(e.mean()):.2f}, within 2 {np.mean(e < np.log(2)):.0%}, better in {np.sum(np.array(each) < 0)} of {len(each)} areas"
          f"   chalk rivers' middle {np.exp(np.median(e[chalk > 0.5])):.2f}   {fit(X, np.ones(len(y), bool)).round(3)}")
rank = lambda a, b: np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]  # noqa: E731
print("rank of days with runoff", rank(y, runoff).round(2), "with the model's months", rank(y, swing).round(2), "; runoff with months", rank(runoff, swing).round(2))
