"""Is the gap between halves in the dates wold meets more than luck of the deal (leak_rivals.yaml, tenth round). Building dates only; prints counts and shares, and no date or place.

Run with the experiments folder of exp/leak-range on the path: RANGE PREPARED RIVALS OUT STORE COUNTRIES TENTHS SAMPLE WHOLE LAST"""

import csv
import sys
from pathlib import Path

import numpy as np

MANY = 10_000
NINE = ("full-d0064", "full-d0031", "full-d0000", "old-c0106", "old-c0075", "old-b0058", "old-c0061", "old-c0049", "old-c0015")


def lot(wealth, main, rng):
    """Halves dealt as whole_sample.py deals them: within a nation, neighbours in mapped deep peat parted by a coin."""
    half = np.zeros(len(main), int)
    for c in range(3):
        q = np.flatnonzero(main == c)
        q = q[np.argsort(-wealth[q])]
        for a in range(0, len(q), 2):
            half[q[a : a + 2]] = rng.permutation(2)[: len(q[a : a + 2])]
    return half


def gap(hit, half):
    """Filter less test, points, for each row of hits."""
    return 100 * (hit[..., half == 0].mean(-1) - hit[..., half == 1].mean(-1))


def odds(age, hit):
    """Odds of a hit by age: a line in the log of the odds, fitted to shares."""
    x, b = np.stack([np.ones(len(age)), (age - age.mean()) / 1000], 1), np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (hit - p))
    return 1 / (1 + np.exp(-x @ b)), b


def alike(r, of):
    """How alike misses are within a cluster: mean product of standardised leftovers over pairs in one cluster, over their mean square."""
    n = np.bincount(of)
    both = np.bincount(of, r) ** 2 - np.bincount(of, r * r)
    return both.sum() / (n * (n - 1)).sum() / (r * r).mean()


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last):
    sys.path.insert(0, ranged)
    import peat_dates
    import whole_sample as ws
    from scipy.stats import norm

    _, s, g, _, block, half, _ = ws.setting(prepared, rivals, out, store, countries, tenths)
    main_ = np.array([np.bincount(np.select([s.england, s.wales], [0, 1], 2)[block == b], minlength=3).argmax() for b in range(block.max() + 1)])
    wealth = np.bincount(block, s.deep * s.known)
    near, age, has = g["near"], g["near_age"].astype(float), (g["near"] >= 0).any(1)
    at = {b: j for j, b in zip(block, map(tuple, s.g.at // 50), strict=True)}
    first = [near[j][near[j] >= 0][0] if has[j] else 0 for j in range(len(near))]
    own = np.array([at.get(tuple(g["at"][a] // 50), -1) for a in first])
    rows = [v for v in csv.DictReader(open(peat_dates.file("payne2016/build.csv"))) if v["oldest_uncal"].replace(".", "").isdigit()]
    assert [v["place"] for v in rows] == list(g["near_place"])
    num = lambda v: np.unique(v, return_inverse=True)[1]  # noqa: E731
    place, study, blocks = num(g["near_place"])[has], num([v["source"].strip().lower() for v in rows])[has], num(own)[has]
    own, age = own[has], age[has]
    side = np.where(own >= 0, half[own], 0)
    hit = []
    for name in NINE:
        z = [np.load(Path(last) / f"{name}-{j}.npz")["start"] for j in range(3)]
        hit.append([(np.where(near[..., None] >= 0, v[np.maximum(near, 0)], 0)[has] > age[:, None, None]).any((1, 2)) for v in z])
    hit = np.array(hit)
    print(f"{has.sum()} dates, {len(set(place))} places, {len(set(study))} studies, {len(set(blocks))} blocks; {np.bincount(side).tolist()} on filter and test; {(own < 0).sum()} in blocks that were never dealt")
    for name, h in zip(NINE, hit, strict=True):
        print(f"  {name}: filter {100 * h[:, side == 0].mean(1).min():.0f} to {100 * h[:, side == 0].mean(1).max():.0f}, test {100 * h[:, side == 1].mean(1).min():.0f} to {100 * h[:, side == 1].mean(1).max():.0f}")
    each = np.median(gap(hit, side), 1)
    seen, mean = each.mean(), hit.mean((0, 1))
    print(f"GAP seen, mean of nine {seen:.1f} points, {each.min():.1f} to {each.max():.1f}. Middle age, filter and test: {[int(np.median(age[side == h])) for h in (0, 1)]}")
    rng = np.random.default_rng(10)
    p, b = odds(age, mean)
    print(f"odds by age: times {np.exp(b[1]):.2f} for each 1,000 years older; gap that ages alone give {gap(p, side):.1f}, so left over {seen - gap(p, side):.1f}")
    left = (mean - p) / np.sqrt(p * (1 - p))
    size = lambda of: np.sort(np.bincount(of))[::-1]  # noqa: E731
    print("CLUSTERS, largest five:", {k: size(v)[:5].tolist() for k, v in (("place", place), ("study", study), ("block", blocks))})
    # the nine draws share their misses: one set of hits for each made world, as whole-numbered as the mean of nine is not, scaled to its spread
    firm = float(np.sqrt((left**2).mean()))
    for name, of in (("date by date", np.arange(len(age))), ("place", place), ("study", study), ("block", blocks)):
        r = max(alike(left, of), 0) if name != "date by date" else 0.0
        z = np.sqrt(r) * rng.normal(size=(MANY, of.max() + 1))[:, of] + np.sqrt(1 - r) * rng.normal(size=(MANY, len(age)))
        made = gap(p + firm * np.sqrt(p * (1 - p)) * z, side)
        raw = gap((norm.cdf(np.sqrt(min(1.5 * r, 0.99)) * rng.normal(size=(MANY, of.max() + 1))[:, of] + np.sqrt(1 - min(1.5 * r, 0.99)) * rng.normal(size=(MANY, len(age)))) < p) * 1.0, side)
        print(f"AS GOOD EVERYWHERE, clusters by {name}: alike {r:.2f}; gap of made worlds 5 to 95 % {np.quantile(made, 0.05):.1f} to {np.quantile(made, 0.95):.1f}; as wide as seen in {100 * (np.abs(made) >= abs(seen)).mean():.1f} %, as yes or no dates {100 * (np.abs(raw) >= abs(seen)).mean():.1f} %")
    dealt = np.array([gap(mean, np.where(own >= 0, lot(wealth, main_, rng)[own], 0)) for _ in range(MANY)])
    print(f"DEALT AGAIN, real hits: 5 to 95 % {np.quantile(dealt, 0.05):.1f} to {np.quantile(dealt, 0.95):.1f}; as wide as seen in {100 * (np.abs(dealt) >= abs(seen)).mean():.1f} %")
    for name, of in (("date by date", np.arange(len(age))), ("place", place), ("study", study), ("block", blocks)):
        wide = []
        for on in (age > 0, side == 0, side == 1):
            n, got = (np.bincount(num(of[on]), v) for v in (np.ones(on.sum()), mean[on]))
            j = rng.integers(len(n), size=(MANY, len(n)))
            wide.append(float(np.ptp(np.quantile(100 * got[j].sum(1) / n[j].sum(1), (0.05, 0.95))) / 2))
        print(f"  half width of the share met, 5 to 95 %, redrawn by {name}: all {wide[0]:.1f}, filter half {wide[1]:.1f}, test half {wide[2]:.1f} points")
    with np.load(sample) as z:
        dated, whose = z["dated"], z["place"]
    for lead in "abcd":
        got = []
        for f in sorted(Path(last if lead == "d" else whole).glob(f"{lead}[0-9]*.npz")):
            h = np.zeros(len(near), bool)
            np.logical_or.at(h, whose, np.load(f)["start"][dated] > g["near_age"][whose])
            got.append(h[has])
        got = np.array(got)
        v = gap(got, side)
        m, q = got.mean(0), got.mean(1)
        like = (q >= 0.45) & (q <= 0.65)
        print(f"wave {lead}, {len(got)} draws, by the sample: meets {100 * q.mean():.0f} %, gap {np.median(v):.1f} ({np.quantile(v, 0.05):.1f} to {np.quantile(v, 0.95):.1f}), wider than nought in {100 * (v > 0).mean():.0f} %; of the {like.sum()} that meet 45 to 65 %, gap {np.median(v[like]) if like.any() else np.nan:.1f}; link of its misses with the nine's {np.corrcoef(m, mean)[0, 1]:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
