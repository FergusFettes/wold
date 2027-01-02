"""Do days drawn inside each recorded month look like a gauge's? See drawn_days.yaml.

uv run python experiments/drawn_days.py build MIDAS        the open hill stations the rule was fitted on
uv run python experiments/drawn_days.py cosmos             open COSMOS-UK stations, mostly low ground, fitted to nothing
uv run python experiments/drawn_days.py test MIDAS         the stations held back: once, and only on Fergus's word
uv run python experiments/drawn_days.py snow BUILD         snow lying at the open stations, as in snow_build.py
uv run python experiments/drawn_days.py fit MIDAS          how the numbers were found"""

import calendar
import csv
import json
import sys
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from day_rain import rain, warmth
from day_spread import ROOT

from wold.engine import days, water
from wold.engine.water import DAY_SPREAD, drift_weather, hidden_days

YEARS, SEEDS = range(1971, 2026), range(3)
MONTHS, START = 12 * len(YEARS), 36  # 1971 is the year before a leap year, as model year 3 is
LEAST_MONTHS, LEAST_PAIRS = 60, 20
NAMES = ("longest wet run, days", "longest dry run, days", "wettest day, mm", "wet days", "wettest 5 days, mm")
COSMOS = "https://cosmos-api.ceh.ac.uk/collections/1D/locations"
# Left unread: shut for something else, or in Ireland.
NOT_READ = {"PLYNL", "MOORH", "WYTH1", "TADHM", "HILLB", "FIVET", "GLENW"}


def whole_months(rainy: dict, warm: dict, least: int) -> dict:
    """(rain, temperature) of each month with every day's rain, by months since January 1971. Temperature is nan where it has a gap."""
    out = {}
    for k in range(MONTHS):
        y, m = YEARS.start + k // 12, k % 12 + 1
        want = [date(y, m, 1) + timedelta(i) for i in range(calendar.monthrange(y, m)[1])]
        if all(d in rainy for d in want):
            p = np.array([rainy[d] for d in want])
            t = np.array([warm.get(d, np.nan) for d in want])
            if np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0:
                out[k] = p, t if np.isfinite(t).all() else np.full(len(t), np.nan)
    return out if len(out) >= least else {}


def midas(folder: Path, part: str) -> dict:
    """By station, its region (200 km of northing) and its months. Moor House stays out."""
    out = {}
    with open(ROOT / "checks/data/midas_split.csv") as stream:
        rows = {r["src_id"].zfill(5): r for r in csv.DictReader(stream) if r["part"] == part and "moor-house" not in r["file"]}
    for path in sorted((folder / "daily-rain").iterdir()):
        r = rows.get(path.name[:5])
        if r is None or path.name[:5] == "01086":
            continue
        air = folder / "daily-temperature" / path.name
        if got := whole_months(rain(path), warmth(air) if air.is_dir() else {}, LEAST_MONTHS):
            out[path.name[:5]] = int(float(r["y"]) // 200000), got
    return out


def cosmos() -> dict:
    """By station, its region (2 degrees of latitude) and its months."""
    def ask(url):
        with urllib.request.urlopen(url, timeout=60) as response:
            return json.load(response)

    out = {}
    for f in ask(COSMOS)["features"]:
        key = f["id"]
        if key in NOT_READ or key == "CAMBO":  # Camborne's record gives an error
            continue
        c = ask(f"{COSMOS}/{key}?datetime=2013-01-01T00:00:00Z/2025-12-31T00:00:00Z&parameter-name=ta,precip")["coverages"][0]
        when = [date.fromisoformat(t[:10]) for t in c["domain"]["axes"]["t"]["values"]]
        p, t = ({d: float(v) for d, v in zip(when, c["ranges"][k]["values"], strict=True) if v is not None} for k in ("precip", "ta"))
        if got := whole_months(p, t, 36):
            out[key] = int(f["geometry"]["coordinates"][0] // 2), got
    return out


def longest(mask) -> int:
    return np.diff(np.flatnonzero(~np.r_[False, mask, False])).max() - 1


def measures(p) -> list[float]:
    return [longest(p >= 1), longest(p < 1), p.max(), (p >= 1).sum(), np.convolve(p, np.ones(5), "valid").max()]


def even(k, p):
    return np.full(len(p), p.mean())


def by_rule(rule, seed):
    """Rain on days by one of wold's daily rules."""
    if rule != "drifts_drawn":
        share = drift_weather(rule, MONTHS, seed, START)[0].rain
        return lambda k, p: p.sum() * share[k, :len(p)]
    hidden, out = hidden_days(MONTHS, seed, START)[0].rain, np.zeros(31)

    def lay(k, p):
        days.shares(hidden[k], float(days.wet_level(p.sum(), len(p))), len(p), out)
        return p.sum() * out[:len(p)]

    return lay


def borrowed(stations, seed):
    """The plain rival: real days of an open hill station's month of the same name, one of the ten nearest in rain, scaled. Never from the same station or the same year."""
    pool = [[(p.sum(), key, k // 12, p) for key, (_, months) in stations.items() for k, (p, _) in months.items() if k % 12 == m] for m in range(12)]
    totals = [np.array([q[0] for q in v]) for v in pool]
    rng = np.random.default_rng([seed, 2])

    def lay(key, k, p):
        m = k % 12
        near = [pool[m][i] for i in np.argsort(abs(totals[m] - p.sum()))[:200]]
        near = [q for q in near if q[1] != key and q[2] != k // 12 and len(q[3]) >= len(p)][:10]
        x = near[rng.integers(len(near))][3][:len(p)]
        return p.sum() * x / x.sum() if x.sum() else even(k, p)

    return lay


def score(stations: dict, donors: dict) -> None:
    """Two months that follow each other, longest runs across the join. Each station's values are sorted, the gaps between ranks averaged, then stations."""
    rules = ("drifts_wet", "drifts_joined", "drifts_drawn")
    arms = [("even", 0, even)] + [(r, s, by_rule(r, s)) for r in rules for s in SEEDS]
    lent = [borrowed(donors, s) for s in SEEDS]
    names = [a[:2] for a in arms] + [("borrowed", s) for s in SEEDS] + [("floor", s) for s in SEEDS]
    first = [i for i, n in enumerate(names) if n[0] == "drifts_drawn"]
    errors, leans, regions, cold, pairs = [], [], [], [], 0
    thaw = hidden_days(MONTHS, 0, START)[0].noise
    for key, (region, months) in stations.items():
        laid = {k: [p, *(f(k, p) for _, _, f in arms), *(f(key, k, p) for f in lent)] for k, (p, _) in months.items()}
        for x in laid.values():
            assert max(abs(v.sum() - x[0].sum()) for v in x) < 1e-9
        both = [k for k in laid if k - 1 in laid]
        if len(both) < LEAST_PAIRS:
            continue
        pairs += len(both)
        got = np.array([[measures(np.r_[a, b]) for a, b in zip(laid[k - 1], laid[k], strict=True)] for k in both], float)
        ranked = np.sort(got, 0)
        gap = abs(ranked[:, 1:] - ranked[:, :1]).mean(0)
        # The least a rule could miss by: one seed of the rule scored on the next.
        floor = [abs(ranked[:, 1 + i] - ranked[:, 1 + j]).mean(0) for i, j in zip(first, first[1:] + first[:1], strict=True)]
        errors.append(np.concatenate([gap, floor]))
        leans.append((got[:, 1:] - got[:, :1]).mean(0))
        regions.append(region)
        frost = [k for k in both if k % 12 in (0, 1, 2, 11) and np.isfinite(months[k][1]).all() and np.isfinite(months[k - 1][1]).all()]
        if len(frost) >= LEAST_PAIRS:
            t = {k: months[k][1] for k in {*frost, *(k - 1 for k in frost)}}
            made = {k: (v, v.mean() + DAY_SPREAD * thaw[k, :len(v)], np.full(len(v), v.mean())) for k, v in t.items()}
            runs = np.sort([[longest(np.r_[a, b] < 0) for a, b in zip(made[k - 1], made[k], strict=True)] for k in frost], 0)
            cold.append([*abs(runs[:, 1:] - runs[:, :1]).mean(0), (runs[:, 1] - runs[:, 0]).mean()])
    errors, leans, regions = np.array(errors), np.array(leans), np.array(regions)
    print(f"{len(errors)} stations, {pairs} pairs of months. {', '.join(NAMES)}")
    for i, (name, seed) in enumerate(names):
        print(f"  {name:14s} {seed}  miss {errors[:, i].mean(0).round(2)}" + (f"  leans {leans[:, i].mean(0).round(2)}" if name != "floor" else ""))
    mean = {n: errors[:, [i for i, v in enumerate(names) if v[0] == n]].mean(1) for n in dict.fromkeys(v[0] for v in names)}
    for rival in ("drifts_joined", "borrowed"):
        less = mean["drifts_drawn"] - mean[rival]
        kept = np.array([less[regions != r].mean(0) for r in sorted(set(regions))])
        print(f"  drawn less {rival}: {less.mean(0).round(2)}, leaving out each region {kept.min(0).round(2)} to {kept.max(0).round(2)}, nearer at {(less < 0).mean(0).round(2)} of stations")
    if cold:
        print(f"  longest run under 0 degC, December to March, {len(cold)} stations: miss of drawn days, of the month's mean, lean of drawn {np.mean(cold, 0).round(2)}")
    warm_and_wet(stations)


def warm_and_wet(stations: dict) -> None:
    """How much likelier a wet day is for each degree over the month's mean, and the snow that falls, all -1 degC and under, none at 3."""
    lay = [(hidden_days(MONTHS, s, START)[0].noise, by_rule("drifts_drawn", s), by_rule("drifts_joined", s)) for s in SEEDS]
    top, under, snow = np.zeros((3, 12)), np.zeros((3, 12)), np.zeros((3, 3))
    for _, months in stations.values():
        for k, (p, t) in months.items():
            if not np.isfinite(t).all():
                continue
            made = [(DAY_SPREAD * z[k, :len(p)], f(k, p).copy(), g(k, p)) for z, f, g in lay]
            for i, sets in enumerate(([(t - t.mean(), p)], [(z, a) for z, a, _ in made], [(z, b) for z, _, b in made])):
                for s, (z, q) in enumerate(sets):
                    wet = q >= 1
                    top[i, k % 12] += z @ (wet - wet.mean())
                    under[i, k % 12] += z @ z
                    snow[i, s] += (q * np.clip((water.T_RAIN - t.mean() - z) / (water.T_RAIN - water.T_SNOW), 0, 1)).sum()
    if under.all():
        for i, name in enumerate(("seen", "drifts_drawn", "drifts_joined")):
            print(f"  chance of a wet day for each degree, January on, {name}: {(top[i] / under[i]).round(3)}; snow that falls over that seen {(snow[i, :1 if not i else 3] / snow[0, 0]).round(3)}")


def fit(stations: dict) -> None:
    """Every other station, seeds 0 and 1: the sum of the five misses, each over a size of its own, by Nelder and Mead's search."""
    from scipy.optimize import minimize

    some, size = list(stations.values())[::2], np.array([1, 1, 4, 2, 6]) * 5
    names = ("WET_MEMORY", "WET_SETTLED", "WET_POWER", "WET_DAYS")

    def miss(x):
        fast, slow, settled, power, a, b = x
        if not (0 <= fast < slow < 0.97 and 0 <= settled <= 1 and 0.8 < power < 4 and a > 0.1 and 0.3 < b < 1.1):
            return 9.0
        for name, v in zip(names, ((fast, slow), settled, power, (a, b)), strict=True):
            setattr(days, name, v)
        hidden, out = [hidden_days(MONTHS, s, START)[0].rain for s in (0, 1)], []
        for _, months in some:
            laid = {}
            for k, (p, _) in months.items():
                over = [np.maximum(h[k, :len(p)] + days.wet_level(p.sum(), len(p)), 0) ** power for h in hidden]
                laid[k] = [p, *(p.sum() * v / v.sum() if v.any() else even(k, p) for v in over)]
            got = np.sort([[measures(np.r_[a, b]) for a, b in zip(laid[k - 1], laid[k], strict=True)] for k in laid if k - 1 in laid], 0)
            if len(got) >= LEAST_PAIRS:
                out.append(abs(got[:, 1:] - got[:, :1]).mean((0, 1)))
        return (np.mean(out, 0) / size).sum()

    start = np.array([0.4, 0.9, 0.3, 1.9, 0.48, 0.62])
    steps = np.vstack([start, start + np.diag([0.1, -0.05, 0.12, 0.25, 0.05, 0.06])])
    best = minimize(miss, start, method="Nelder-Mead", options={"maxfev": 220, "xatol": 0.005, "fatol": 0.002, "initial_simplex": steps})
    print("memory fast and slow, settled share, power, a, b", best.x.round(3), "miss", round(best.fun, 3), "after", best.nfev, "tries")


def snow(folder: Path) -> None:
    """Snow lying at the open stations, as snow_build.py scores it, the same draws of warmth and another laying of the rain."""
    import snow_build

    for rule in ("drifts_joined", "drifts_drawn"):
        print(rule, flush=True)
        if rule == "drifts_drawn":
            draws = [hidden_days(MONTHS, s)[0] for s in SEEDS]
        else:
            draws = [drift_weather(rule, MONTHS, s)[0] for s in SEEDS]
        snow_build.stations(folder, draws=draws, hidden=rule == "drifts_drawn")


if __name__ == "__main__":
    what, *where = sys.argv[1:]
    if what == "snow":
        snow(Path(where[0]))
    elif what == "fit":
        fit(midas(Path(where[0]), "build"))
    elif what == "cosmos":
        score(cosmos(), midas(Path(where[0]), "build"))
    elif what == "test":
        score(midas(Path(where[0]), "test"), midas(Path(where[0]), "build"))
    else:
        score(midas(Path(where[0]), "build"), midas(Path(where[0]), "build"))
