"""How the days a river stands over its natural bank differ between years, build gauges (floods.yaml).

uv run python experiments/floods_years.py"""

import numpy as np
from floods_bank import WINTER, YEARS
from floods_seen import gauges

days, wet, area = [], [], []
for r in gauges("build"):
    ys = np.unique(r["year"])
    bank = np.quantile([r["q"][r["year"] == y].max() for y in ys], 1 - 1 / YEARS)
    d = np.array([(r["q"][r["year"] == y] > bank).sum() for y in ys])
    w = np.array([r["q"][(r["year"] == y) & np.isin(r["month"], WINTER)].mean() for y in ys])
    days.append(d / d.mean())
    wet.append(w / w.mean())
    area.append(np.full(len(ys), int(r["id"]) // 1000))
x, w, a = map(np.concatenate, (days, wet, area))
at = [0.25, 0.33, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99]
rng = np.random.default_rng(0)
print(len(x), "gauge years; share with none", (x == 0).mean().round(2), "spread", x.std().round(2), " years over their mean at", at)
print("measured     ", np.quantile(x, at).round(2))
some = x[x > 0]
shape = some.mean() ** 2 / some.var()
print(f"years with any: mean {some.mean():.2f}, gamma shape {shape:.2f}")
print("none or gamma", np.quantile(np.where(rng.random(200_000) < (x == 0).mean(), 0, rng.gamma(shape, some.mean() / shape, 200_000)), at).round(2))
print("none or exponential", np.quantile(np.where(rng.random(200_000) < 1 / 3, 0, rng.exponential(1.5, 200_000)), at).round(2))
rank = lambda p, q: np.corrcoef(p.argsort().argsort(), q.argsort().argsort())[0, 1]  # noqa: E731
print("rank with the winter's flow over its mean:", np.median([rank(d + 1e-6 * v, v) for d, v in zip(days, wet, strict=True)]).round(2))
for lo, hi in ((0, 0.6), (0.6, 0.8), (0.8, 1), (1, 1.2), (1.2, 1.5), (1.5, 9)):
    q = (w >= lo) & (w < hi)
    print(f"  winter flow {lo} to {hi} of its mean: {q.mean():.0%} of years, none in {np.mean(x[q] == 0):.0%}, days over their mean {x[q].mean():.2f}")
for power in (1, 2, 3, 4, 5):
    f = np.concatenate([v**power / np.mean(v**power) for v in wet])
    print(f"  days as winter flow to the power {power}: rank {rank(f, x):.2f}, mean size of error {np.abs(f - x).mean():.2f}, one number {np.abs(1 - x).mean():.2f}; top 2 % {np.quantile(f, 0.98):.1f}")
