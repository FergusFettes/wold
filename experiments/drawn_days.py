"""Do days drawn inside each recorded month look like a gauge's? See drawn_days.yaml.

uv run python experiments/drawn_days.py build MIDAS        the open hill stations the rule was fitted on
uv run python experiments/drawn_days.py cosmos MIDAS       open COSMOS-UK stations, mostly low ground, fitted to nothing
uv run python experiments/drawn_days.py test MIDAS         the stations held back: once, and only on Fergus's word
uv run python experiments/drawn_days.py snow BUILD         snow lying at the open stations, as in snow_build.py
uv run python experiments/drawn_days.py fit MIDAS          how the numbers were found"""

import calendar
import csv
import json
import sys
import urllib.request
from contextlib import redirect_stdout
from datetime import date, timedelta
from functools import cache
from io import StringIO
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
OLD_TIE = 0.25  # the tie of wetness to warmth, all year, that makes a wet day likelier for each degree by as much as the older rule does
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
            if np.isfinite(p).all() and (p >= 0).all():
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
    """The plain rival: real days of an open hill station's month of the same name, one of the ten nearest in rain, scaled. Never from the same station or the same year, nor a month with no rain to scale."""
    pool = [[(p.sum(), key, k // 12, p) for key, (_, months) in stations.items() for k, (p, _) in months.items() if k % 12 == m and p.any()] for m in range(12)]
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
    names = [a[:2] for a in arms] + [("borrowed", s) for s in SEEDS] + [("between seeds", s) for s in SEEDS]
    first = [i for i, n in enumerate(names) if n[0] == "drifts_drawn"]
    errors, leans, regions, cold, pairs = [], [], [], [], 0
    warmths = [hidden_days(MONTHS, s, START)[0].noise for s in SEEDS]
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
        # One seed of the rule scored on the next: how far two draws differ. It says nothing of the miss against a gauge.
        between = [abs(ranked[:, 1 + i] - ranked[:, 1 + j]).mean(0) for i, j in zip(first, first[1:] + first[:1], strict=True)]
        errors.append(np.concatenate([gap, between]))
        leans.append((got[:, 1:] - got[:, :1]).mean(0))
        regions.append(region)
        frost = [k for k in both if k % 12 in (0, 1, 2, 11) and np.isfinite(months[k][1]).all() and np.isfinite(months[k - 1][1]).all()]
        if len(frost) >= LEAST_PAIRS:
            t = {k: months[k][1] for k in {*frost, *(k - 1 for k in frost)}}
            made = {k: (v, np.full(len(v), v.mean()), *(v.mean() + DAY_SPREAD * z[k, :len(v)] for z in warmths)) for k, v in t.items()}
            runs = np.array([[longest(np.r_[a, b] < 0) for a, b in zip(made[k - 1], made[k], strict=True)] for k in frost], float)
            ranks = np.sort(runs, 0)
            cold.append([abs(ranks[:, 1:] - ranks[:, :1]).mean(0), (runs[:, 1:] - runs[:, :1]).mean(0)])
    errors, leans, regions = np.array(errors), np.array(leans), np.array(regions)
    print(f"{len(errors)} stations, {pairs} pairs of months. {', '.join(NAMES)}")
    for i, (name, seed) in enumerate(names):
        print(f"  {name:14s} {seed}  miss {errors[:, i].mean(0).round(2)}" + (f"  leans {leans[:, i].mean(0).round(2)}" if name != "between seeds" else ""))
    mean = {n: errors[:, [i for i, v in enumerate(names) if v[0] == n]].mean(1) for n in dict.fromkeys(v[0] for v in names)}
    for rival in ("drifts_joined", "borrowed"):
        less = mean["drifts_drawn"] - mean[rival]
        kept = np.array([less[regions != r].mean(0) for r in sorted(set(regions))])
        print(f"  drawn less {rival}: {less.mean(0).round(2)}, leaving out each region {kept.min(0).round(2)} to {kept.max(0).round(2)}, nearer at {(less < 0).mean(0).round(2)} of stations")
    if cold:
        miss, lean = np.mean(cold, 0)
        print(f"  longest run under 0 degC, December to March, {len(cold)} stations: the month's mean misses by {miss[0]:.2f}")
        print(f"    drawn days, seed by seed, miss {miss[1:].round(2)}, leans {lean[1:].round(2)}; mean of seeds {miss[1:].mean():.2f} and {lean[1:].mean():.2f}")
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


def size_of_miss(stations: list, x, seeds) -> float:
    """The five misses of numbers `x`, each over a size of its own, summed. Days are laid by the engine's own `shares`."""
    fast, slow, settled, power, a, b = x
    kept = {n: getattr(days, n) for n in ("WET_MEMORY", "WET_SETTLED", "WET_DAYS")}
    days.WET_MEMORY, days.WET_SETTLED, days.WET_DAYS = (fast, slow), settled, (a, b)
    try:
        hidden, out = [hidden_days(MONTHS, s, START)[0].rain for s in seeds], []
        for _, months in stations:
            laid = {k: [p, *(np.zeros(len(p)) for _ in seeds)] for k, (p, _) in months.items()}
            for k, (p, *made) in laid.items():
                level = float(days.wet_level(p.sum(), len(p)))
                for h, v in zip(hidden, made, strict=True):
                    days.shares(h[k], level, len(p), v, power)
                    v *= p.sum()
            got = np.sort([[measures(np.r_[a, b]) for a, b in zip(laid[k - 1], laid[k], strict=True)] for k in laid if k - 1 in laid], 0)
            if len(got) >= LEAST_PAIRS:
                out.append(abs(got[:, 1:] - got[:, :1]).mean((0, 1)))
    finally:
        for n, v in kept.items():
            setattr(days, n, v)
    return (np.mean(out, 0) / (np.array([1, 1, 4, 2, 6]) * 5)).sum()


def fit(stations: dict) -> None:
    """Every other station, seeds 0 and 1, by Nelder and Mead's search. Then the numbers found and those in the engine, on both halves, seed by seed."""
    from scipy.optimize import minimize

    used, rest = list(stations.values())[::2], list(stations.values())[1::2]

    def miss(x):
        fast, slow, settled, power, a, b = x
        allowed = 0 <= fast < slow < 0.97 and 0 <= settled <= 1 and 0.8 < power < 4 and a > 0.1 and 0.3 < b < 1.1
        return size_of_miss(used, x, (0, 1)) if allowed else 9.0

    start = np.array([0.4, 0.9, 0.3, 1.9, 0.48, 0.62])
    steps = np.vstack([start, start + np.diag([0.1, -0.05, 0.12, 0.25, 0.05, 0.06])])
    best = minimize(miss, start, method="Nelder-Mead", options={"maxfev": 220, "xatol": 0.005, "fatol": 0.002, "initial_simplex": steps})
    print("memory fast and slow, settled share, power, a, b", best.x.round(3), "miss", round(best.fun, 3), "after", best.nfev, "tries")
    for name, x in (("found", best.x), ("in the engine", (*days.WET_MEMORY, days.WET_SETTLED, days.WET_POWER, *days.WET_DAYS))):
        print(f"  {name}: stations used {[round(size_of_miss(used, x, (s,)), 3) for s in SEEDS]}, the rest {[round(size_of_miss(rest, x, (s,)), 3) for s in SEEDS]}")


def own_days(folder: Path, key: str) -> tuple[dict, dict]:
    """A station's own months, by months since January 1971: warmth of each day less the month's mean, degC, and each day's share of the rain."""
    warm, wet = {}, {}
    for kind, read, out in (("daily-temperature", warmth, warm), ("daily-rain", rain, wet)):
        for path in (folder / kind).glob(f"{key}_*"):
            got = read(path)
            for k in range(MONTHS):
                y, m = YEARS.start + k // 12, k % 12 + 1
                v = np.array([got.get(date(y, m, 1) + timedelta(i), np.nan) for i in range(calendar.monthrange(y, m)[1])])
                if np.isfinite(v).all() and (out is warm or v.sum() > 0):
                    out[k] = v
    return warm, wet


def fitted_to(v, n: int):
    """A seen February given the model's length: its last day dropped, or said twice."""
    return v[:n] if len(v) >= n else np.r_[v, v[-1]]


def snow_arms(folder: Path) -> dict:
    """By arm, a function that gives a station's daily weather from its name and a seed. The first five go from the older rule to the new one a step at a time.
    The last two put the station's own days in place of drawn ones, in each month that it has whole."""
    with np.load(folder / "midas-build/haduk_5km_build_stations_rainfall.npz") as f:
        fallen = {key: np.nan_to_num(f["rainfall"][..., i].astype(float).ravel()) for i, key in enumerate(f["src_id"])}
    old = [drift_weather("drifts_joined", MONTHS, s)[0] for s in SEEDS]
    new, tie = [hidden_days(MONTHS, s)[0] for s in SEEDS], days.WET_WARM
    days.WET_WARM = (OLD_TIE, 0.0, 0.0)
    loose = [hidden_days(MONTHS, s)[0] for s in SEEDS]
    days.WET_WARM = tie
    own = cache(lambda key: own_days(folder / "midas-build/midas", key))

    def old_amounts(order, s):
        """The older rule's daily amounts, the largest on the wettest day of `order`, and so on down."""
        out = np.zeros_like(order.rain)
        for k, n in enumerate(order.days):
            out[k, np.argsort(order.rain[k, :n])] = np.sort(old[s].rain[k, :n])
        return order._replace(rain=out)

    def cut(hidden, key):
        """The new rule's amounts, by the station's own monthly rain."""
        level = np.ascontiguousarray(days.wet_level(fallen[key], hidden.days))[None]
        return hidden._replace(rain=days.all_shares(hidden.rain, level, hidden.days)[0])

    def seen(key, s, rain_too):
        warm, wet = own(key)
        noise, hidden = new[s].noise.copy(), new[s].rain.copy()
        for k, v in warm.items():
            n = new[s].days[k]
            v = fitted_to(v, n)
            noise[k, :n] = (v - v.mean()) / DAY_SPREAD
            hidden[k, :n] = days.wetness(s, k, [water._days_in(k - i) for i in (3, 2, 1, 0)], noise[k, :n])
        made = cut(new[s]._replace(noise=noise, rain=hidden), key)
        for k, v in wet.items() if rain_too else ():
            v = fitted_to(v, made.days[k])
            if k in warm and v.sum() > 0:
                made.rain[k, :len(v)] = v / v.sum()
        return made

    return {
        "older rule": lambda key, s: old[s],
        "its amounts, new order, old tie to warmth": lambda key, s: old_amounts(loose[s], s),
        "its amounts, new order, new tie": lambda key, s: old_amounts(new[s], s),
        "new amounts, new order, old tie": lambda key, s: cut(loose[s], key),
        "new rule": lambda key, s: cut(new[s], key),
        "seen warmth, drawn rain": lambda key, s: seen(key, s, False),
        "seen warmth, seen rain": lambda key, s: seen(key, s, True),
    }


def lying(folder: Path, arms: dict, only=None) -> tuple[list, dict]:
    """The stations in their order, and by arm what snow_build.py scores at them."""
    import snow_build

    keys, got = [], {}
    for name, weather in arms.items():
        def told(key, s, weather=weather):
            keys.append(key)
            return weather(key, s)

        with redirect_stdout(StringIO()):
            got[name] = snow_build.stations(folder, draws=told, only=only)
    return list(dict.fromkeys(keys)), got


def since_october(whole):
    """Of months from January 1971, those from October to April where every month from that October on is whole, so that the snow carried in fell on whole months too."""
    out = np.zeros(len(whole), bool)
    for k in range(9, len(whole)):
        m = k % 12
        out[k] = whole[k] and (m == 9 or ((m > 9 or m < 4) and out[k - 1]))
    return out


def snow(folder: Path) -> None:
    """Days with snow lying at the open stations, as snow_build.py scores them, in every arm of `snow_arms`. Then four arms on matched months alone:
    every day read for warmth, rain and snow, and every day of warmth and rain since October."""
    from snow_build import group

    with open(ROOT / "checks/data/midas_split.csv") as stream:
        where = {r["src_id"].zfill(5): group(r) for r in csv.DictReader(stream)}
    arms = snow_arms(folder)
    at, got = lying(folder, arms)
    for place in dict.fromkeys(where[k] for k in at):
        print(f"{place}, {sum(where[k] == place for k in at)} stations, every month with snow read")
        for name, results in got.items():
            days_lying = np.array([[r[:2] for r in results[place, s, water.SNOW_TRANSFER, False]] for s in SEEDS])
            print(f"  {name:42s} median {np.median(days_lying[..., 1], 1).round(2)}, seen {np.median(days_lying[..., 0], 1)[0]:.2f}")

    length = np.array([calendar.monthrange(YEARS.start + k // 12, k % 12 + 1)[1] for k in range(MONTHS)])
    months = {}

    def matched(key, read):
        warm, wet = own_days(folder / "midas-build/midas", key)
        months[key] = since_october(np.array([k in warm and k in wet for k in range(MONTHS)])) & (read >= length)
        return months[key]

    at, got = lying(folder, {k: arms[k] for k in ("older rule", "new rule", "seen warmth, drawn rain", "seen warmth, seen rain")}, matched)
    for place in dict.fromkeys(where[k] for k in at):
        here = [k for k in at if where[k] == place]
        print(f"{place}, matched months: {len(here)} stations with {[int(months[k].sum()) for k in here]} months, {here}")
        for name, results in got.items():
            days_lying = np.array([[r[:2] for r in results[place, s, water.SNOW_TRANSFER, False]] for s in SEEDS])
            seen, made = days_lying[0, :, 0], days_lying[..., 1]
            less = made.mean(0) - seen
            print(f"  {name:26s} mean {made.mean(1).round(2)}, seen {seen.mean():.2f}; less seen {less.mean():.2f}, standard error over stations {less.std(ddof=1) / len(less) ** 0.5:.2f}, station by station {less.round(1)}")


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
