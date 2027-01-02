"""Yearly strongest gusts at British lowland MIDAS stations beside the storm rule (midas_gusts.yaml).

uv run python experiments/midas_gusts.py MIDAS_FOLDER build
MIDAS_FOLDER holds mean-wind/ of MIDAS Open hourly files (scripts/fetch_midas.py). Only stations
whose part in checks/data/midas_split.csv is the one named are read; sealed is refused. Yearly
peaks and terrain are cached in out/ under a hash of the files and split rows they came from, so
a changed delivery is never scored from an older cache. Height, place and part come from the split.
"""

import calendar
import csv
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from hill_pairs import fifty
from low_gusts import british_land, coast_distances

from wold.cut import HILL_REACH_M, LIFT_M
from wold.engine import storm
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

ROOT = Path(__file__).parents[1]
KNOT = 0.514444
LOW_M = 250
COVER = 0.8  # share of a half-year's hours required per variable
S_HOURS = 4392  # April to September, every year


def w_hours(year: int) -> int:
    """Hours from October of `year` to March. February falls in year + 1, so a winter is
    4,392 hours when that February has 29 days and 4,368 otherwise."""
    return 4392 if calendar.isleap(year + 1) else 4368
CANDIDATE = {"rise": 1.10, "shelter": 0.15}  # frozen in midas_gusts.yaml before any test look
EVEN = CANDIDATE | {"shake_wind": 24.0}  # the same with turbulence alike in every region, frozen in shake_forecast there
Y10, Y50 = float(-np.log(-np.log(0.9))), float(-np.log(-np.log(0.98)))


def station(folder: Path) -> tuple[str, dict]:
    """Per October year: gust and mean report counts in each half, the half and year peaks, the year's
    strongest hourly mean wind, and the median gust over mean on hours with a mean of 20 kt or more."""
    hours = {}
    for p in sorted(folder.glob("*.csv.gz")):
        rows = gzip.open(p, "rt", encoding="latin1").read().splitlines()
        if "data" not in rows:
            continue
        for r in csv.DictReader(rows[rows.index("data") + 1:]):
            if r.get("ob_hour_count") != "1":
                continue
            gust, mean = r.get("max_gust_speed"), r.get("mean_wind_speed")
            gust = float(gust) if gust not in ("NA", "", None) else None
            mean = float(mean) if mean not in ("NA", "", None) else None
            if gust is None and mean is None:
                continue
            was = hours.get(r["ob_end_time"])
            if was is None or (gust or 0) > (was[0] or 0):
                hours[r["ob_end_time"]] = (gust, mean)
    years = {}
    for when, (gust, mean) in hours.items():
        year, month = int(when[:4]), int(when[5:7])
        d = years.setdefault(year - (month <= 9), {"w_n": 0, "s_n": 0, "w_mean_n": 0, "s_mean_n": 0, "w": 0.0, "s": 0.0, "mean": 0.0, "gf": []})
        half = "w" if month >= 10 or month <= 3 else "s"
        if gust is not None:
            d[half + "_n"] += 1
            d[half] = max(d[half], gust)
        if mean is not None:
            d[half + "_mean_n"] += 1
            d["mean"] = max(d["mean"], mean)
            if gust is not None and mean >= 20:
                d["gf"].append(gust / mean)
    return folder.name[:5], {
        str(y): {"w_n": d["w_n"], "s_n": d["s_n"],
                 "w_mean_n": d["w_mean_n"], "s_mean_n": d["s_mean_n"],
                 "gust": round(max(d["w"], d["s"]) * KNOT, 3), "winter": round(d["w"] * KNOT, 3),
                 "mean": round(d["mean"] * KNOT, 3), "gf": round(float(np.median(d["gf"])), 4) if len(d["gf"]) >= 20 else None}
        for y, d in sorted(years.items())
    }


def delivery_mark(folder: Path, jobs: list[Path]) -> str:
    """A hash of the delivered files themselves (names and bytes). The job list already follows
    the split, so a changed delivery or a changed split both move the cache to a new name."""
    mark = hashlib.sha256()
    for p in sorted(f for s in jobs for f in s.glob("*.csv.gz")):
        mark.update(p.relative_to(folder).as_posix().encode())
        with open(p, "rb") as raw:
            for chunk in iter(lambda: raw.read(1 << 20), b""):
                mark.update(chunk)
    return mark.hexdigest()[:12]


def peaks(folder: Path, part: str, deal: dict) -> dict:
    jobs = [p for p in sorted((folder / "mean-wind").iterdir()) if p.name[:5] in deal]
    if not jobs:
        raise ValueError(f"no {part} stations under {folder}/mean-wind")
    keep = ROOT / f"out/midas-gusts-v2-{part}-{delivery_mark(folder, jobs)}.json"
    if keep.exists():
        return json.loads(keep.read_text())
    with ProcessPoolExecutor(2) as ex:
        got = dict(ex.map(station, jobs))
    keep.parent.mkdir(exist_ok=True)
    keep.write_text(json.dumps(got, indent=1))
    return got


def panel(got: dict, deal: dict, terrain: dict, least: int, era: tuple | None = None, winter: bool = False) -> list[dict]:
    """Stations on the wind map with at least `least` covered years in `era` (October years)."""
    top, right = (np.array(storm.WIND_MAP.shape) - 1) * storm.GRID_M
    rows = []
    for src, years in got.items():
        x, y, height = (float(deal[src][k]) for k in ("x", "y", "height_m"))
        if src not in terrain or not (0 <= x <= right and 0 <= y <= top):
            continue
        vals = {
            int(y): d["winter" if winter else "gust"]
            for y, d in years.items()
            if d["w_n"] >= COVER * w_hours(int(y)) and (winter or d["s_n"] >= COVER * S_HOURS) and (era is None or era[0] <= int(y) <= era[1])
        }
        if len(vals) < least:
            continue
        arr = np.array([vals[y] for y in sorted(vals)])
        g50, spread = fifty(arr)
        rows.append({
            "name": deal[src]["name"], "x": x, "y": y, "h": height, "n": len(vals), "years": sorted(vals), "arr": arr,
            "g50": float(g50), "g10": float(g50 * (1 + spread * (Y10 - Y50))), "sp": float(spread),
            "horizon": terrain[src].get("horizon"),
            "lift": terrain[src]["lift_near"], "dsea": terrain[src]["nearest_km"], "reg": int(y // 200_000),
        })
    return rows


@dataclass(frozen=True)
class Errors:
    rms50: float
    both: int
    worst50: float
    worst10: float
    all_below: bool


def errors(p50, o50, o10) -> Errors:
    """Count stations within the inclusive band at both periods, before rounding."""
    ratio50, ratio10 = p50 / o50, storm.gust(p50, 0.9) / o10
    both = (0.9 <= ratio50) & (ratio50 <= 1.1) & (0.9 <= ratio10) & (ratio10 <= 1.1)
    return Errors(float(np.sqrt(np.mean(np.log(ratio50) ** 2))), int(both.sum()),
                  float(np.max(np.abs(ratio50 - 1))), float(np.max(np.abs(ratio10 - 1))),
                  bool(all(np.all((0.9 < r) & (r < 1.1)) for r in (ratio50, ratio10))))


def forecast(climate25, climate20, whole20) -> None:
    """Apply the frozen MIDAS marks separately from check 5.4's stricter station rule."""
    least, climate = (25, climate25) if len(climate25) >= 10 else (20, climate20)
    print(f"\nClimate mark panel: at least {least} years")
    for name, rows in (("climate", climate), ("whole record", whole20)):
        if not rows:
            print(f"  {name}: no stations, cannot judge")
            continue
        o50, o10 = (np.array([r[k] for r in rows]) for k in ("g50", "g10"))
        x, y, lift = (np.array([r[k] for r in rows]) for k in ("x", "y", "lift"))
        default = errors(storm.fifty_year_gust(x, y, lift), o50, o10)
        candidate = errors(storm.fifty_year_gust(x, y, lift, **CANDIDATE), o50, o10)
        if name == "climate":
            spread = np.median([r["sp"] for r in rows])
            passed = (candidate.rms50 <= 0.10 and candidate.rms50 < default.rms50
                      and candidate.both / len(rows) >= 0.60)
            print(f"  climate gust marks met {passed}, median spread {spread:.4f} in band {0.07 <= spread <= 0.08}")
            passed = passed and 0.07 <= spread <= 0.08
        else:
            passed = candidate.rms50 <= 0.11 and candidate.both >= default.both
        # Check 5.4 compares with the station mean separately at each return period.
        simple = max(np.max(np.abs(obs.mean() / obs - 1)) for obs in (o10, o50))
        worst = max(candidate.worst10, candidate.worst50)
        print(f"  {name}: forecast marks met {passed}, worst at either period "
              f"default {max(default.worst10, default.worst50):.1%}, candidate {worst:.1%}, "
              f"station mean {simple:.1%}, candidate below 10% everywhere {candidate.all_below}")
        even = errors(storm.fifty_year_gust(x, y, lift, **EVEN), o50, o10)
        limit = 0.10 if name == "climate" else 0.11
        print(f"  {name}: even shake rms50 {even.rms50:.4f}, joint {even.both}/{len(rows)}, candidate {candidate.rms50:.4f}, {candidate.both}; "
              f"shake marks met {even.rms50 <= limit and even.rms50 < candidate.rms50}")


def minimax(p50, o50, o10):
    """At unit rise the two extreme ratios a and b bound every station and period.
    Balance the opposite errors 1 - rise*a and rise*b - 1 to minimise the larger.
    """
    ratios = np.concatenate((p50 / o50, storm.gust(p50, 0.9) / o10))
    a, b = ratios.min(), ratios.max()
    return 2 / (a + b), (b - a) / (a + b)


def compare_rule(rows, candidate, sky, o50, o10, name="skyline"):
    """Paired changes against the frozen candidate on build stations only."""
    delta50 = np.abs(np.log(sky / o50)) - np.abs(np.log(candidate / o50))
    delta10 = np.abs(np.log(storm.gust(sky, .9) / o10)) - np.abs(np.log(storm.gust(candidate, .9) / o10))
    for r, a, b in zip(rows, delta50, delta10, strict=True):
        print(f"  {name} {r['name']} change in absolute log error 50/10 {a:+.4f} {b:+.4f}")
    for reg in sorted({r["reg"] for r in rows}):
        mask = np.array([r["reg"] != reg for r in rows])
        if mask.any():
            old, new = (errors(p[mask], o50[mask], o10[mask]) for p in (candidate, sky))
            print(f"  {name} excluding {reg}: delta rms50 {new.rms50 - old.rms50:+.4f}, joint {new.both - old.both:+d}")
    # Separate local shelter from a change in the overall wind level.
    bands = np.array([r["reg"] for r in rows])
    if len(np.unique(bands)) > 1:
        for label, pred in (("candidate", candidate), (name, sky)):
            adjusted = pred.copy()
            for band in np.unique(bands):
                train = bands != band
                adjusted[~train] *= np.exp(np.mean(np.log(o50[train] / pred[train])))
            e = errors(adjusted, o50, o10)
            print(f"  regional fit {label}: rms50 {e.rms50:.4f}, joint {e.both}")
    for seed in (42, 43, 44):
        idx = np.random.default_rng(seed).integers(len(rows), size=(2000, len(rows)))
        old, new = (np.sqrt(np.mean(np.log(p[idx] / o50[idx]) ** 2, axis=1)) for p in (candidate, sky))
        print(f"  {name} seed {seed} delta rms50 p05/50/95", np.quantile(new - old, [.05, .5, .95]))


def score(rows: list[dict], label: str, *, building: bool = False) -> None:
    if not rows:
        print(f"\n{label}: no stations")
        return
    o50, o10 = (np.array([r[k] for r in rows]) for k in ("g50", "g10"))
    base = np.array([1.52 * float(storm.region(r["x"], r["y"])) * float(storm.on_hill(r["lift"])) for r in rows])
    print(f"\n{label}: {len(rows)} stations, a median of {np.median([r['n'] for r in rows]):.0f} years, "
          f"median spread {np.median([r['sp'] for r in rows]):.4f}, implied rise {np.exp(np.log(o50 / base).mean()):.3f} (geometric mean)")

    def show(name: str, pred) -> np.ndarray:
        p50 = np.asarray(pred, float)
        p10 = storm.gust(p50, 0.9)
        e = errors(p50, o50, o10)
        print(f"  {name:28s} rms50 {e.rms50:.3f} rms10 {np.sqrt((np.log(p10 / o10) ** 2).mean()):.3f} "
              f"mean50 {(p50 / o50 - 1).mean():+.1%} both {e.both:2d}/{len(rows)} "
              f"worst50 {e.worst50:.1%} worst10 {e.worst10:.1%}")
        return p50

    gust = lambda r, **kw: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], **kw))  # noqa: E731
    show("constant", [np.exp(np.log(o50).mean())] * len(rows))
    show("altitude", [float(storm.fifty_year_gust_by_altitude(r["x"], r["y"], r["h"])) for r in rows])
    default = show("default", [gust(r) for r in rows])
    candidate = show("candidate", [gust(r, **CANDIDATE) for r in rows])
    show("coast (opt-in)", [gust(r, coast_km=r["dsea"]) for r in rows])
    show("rise fitted here", [gust(r, rise=float(np.exp(np.log(o50 / base).mean()))) for r in rows])
    if building:
        inputs = (np.array([r[k] for r in rows]) for k in ("x", "y", "lift", "horizon"))
        sky = show("skyline", skyline_gust(*inputs))
        compare_rule(rows, candidate, sky, o50, o10)
        even = show("even shake", [gust(r, **EVEN) for r in rows])
        compare_rule(rows, candidate, even, o50, o10, "even shake")
        # Whatever the cap, shelter leaves non-negative lifts alone.
        exposed = np.array([r["lift"] >= 0 for r in rows])
        unit = np.array([gust(r, rise=1., shelter=CANDIDATE["shelter"]) for r in rows])
        if exposed.any():
            _, floor = minimax(unit[exposed], o50[exposed], o10[exposed])
            print(f"  {exposed.sum()} non-negative lifts bound worst error for any rise and shelter to at least {floor:.2%}")
        rise, _ = minimax(unit, o50, o10)
        show(f"minimax rise {rise:.4f}, shelter", unit * rise)
    if len(rows) < 5:
        return
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(rows), (2000, len(rows)))
    change = np.sqrt((np.log(candidate[idx] / o50[idx]) ** 2).mean(1)) - np.sqrt((np.log(default[idx] / o50[idx]) ** 2).mean(1))
    print(f"  candidate minus default rms50: {np.sqrt((np.log(candidate / o50) ** 2).mean()) - np.sqrt((np.log(default / o50) ** 2).mean()):+.4f} "
          f"(90% station bootstrap {np.quantile(change, 0.05):+.4f} to {np.quantile(change, 0.95):+.4f})")
    for reg in sorted({r["reg"] for r in rows}):
        m = np.array([r["reg"] != reg for r in rows])
        if not m.any():
            continue
        print(f"  leaving out northing band {reg}: candidate rms50 {np.sqrt((np.log(candidate[m] / o50[m]) ** 2).mean()):.3f}, default {np.sqrt((np.log(default[m] / o50[m]) ** 2).mean()):.3f}")
    diagnostics(rows)


def diagnostics(rows: list[dict]) -> None:
    """Leftover 50-year error by distance to the sea, and the shelter test the candidate rests on:
    with each 200 km northing band held out in turn, the rise is fitted on the rest with shelter
    0 and with shelter 0.15, and the held-out stations are scored under each."""
    if len(rows) < 10:
        return
    o50 = np.array([r["g50"] for r in rows])
    o10 = np.array([r["g10"] for r in rows])
    dsea, lift = np.array([r["dsea"] for r in rows]), np.array([r["lift"] for r in rows])
    gust = lambda r, **kw: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], **kw))  # noqa: E731
    cand = np.array([gust(r, **CANDIDATE) for r in rows])
    deft = np.array([gust(r) for r in rows])
    print("  by distance to the sea, mean log error at 50 years (candidate, then default):")
    for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 60), (60, None)):
        m = (dsea >= lo) & (dsea < hi if hi else True)
        if m.any():
            print(f"    {lo}-{hi if hi else '+'} km: n {m.sum():2d}, candidate {np.log(cand[m] / o50[m]).mean():+.3f}, default {np.log(deft[m] / o50[m]).mean():+.3f}")
    corr = np.corrcoef(np.log10(np.maximum(dsea, 0.1)), np.log(cand / o50))[0, 1]
    print(f"    correlation of candidate log error with log10(distance): {corr:+.2f}")
    base = {sh: np.array([1.52 * float(storm.region(r["x"], r["y"])) * float(storm.on_hill(r["lift"], shelter=sh)) for r in rows]) for sh in (0.0, 0.15)}
    hollow = lift < -0.02
    if hollow.any() and (~hollow).any():
        print(f"  implied rise at stations of lift under -0.02 ({hollow.sum()} stations): {np.exp(np.log(o50[hollow] / base[0.0][hollow]).mean()):.3f};"
              f" at the rest: {np.exp(np.log(o50[~hollow] / base[0.0][~hollow]).mean()):.3f}")
    if len({r["reg"] for r in rows}) < 2:
        return
    pooled = {0.0: [0, 0.0], 0.15: [0, 0.0]}  # held-out stations within 10% at both periods, squared log errors
    for reg in sorted({r["reg"] for r in rows}):
        out_m = np.array([r["reg"] == reg for r in rows])
        held = f"  held-out band {reg} ({out_m.sum()} stations):"
        for sh in (0.0, 0.15):
            rise = float(np.exp(np.log(o50[~out_m] / base[sh][~out_m]).mean()))
            p50 = np.array([gust(r, rise=rise, shelter=sh) for r in rows])
            e = errors(p50[out_m], o50[out_m], o10[out_m])
            pooled[sh][0] += e.both
            pooled[sh][1] += e.rms50 ** 2 * out_m.sum()
            held += f" shelter {sh}: rise {rise:.3f}, rms50 {e.rms50:.3f}, both {e.both}/{out_m.sum()};"
        print(held)
    n = len(rows)
    print(f"  pooled held-out: shelter 0 both {pooled[0.0][0]}/{n}, rms50 {np.sqrt(pooled[0.0][1] / n):.3f};"
          f" shelter 0.15 both {pooled[0.15][0]}/{n}, rms50 {np.sqrt(pooled[0.15][1] / n):.3f}")


def eras(got: dict, deal: dict) -> None:
    """Paired change at one station between the years before 1995 and from 1995: strongest gust,
    strongest hourly mean, and the gust over the mean on strong hours (needs 12 covered years a side)."""
    diff = {"gust": [], "mean": [], "gf": []}
    for src, years in got.items():
        if src not in deal:
            continue
        # Compare the two maxima over exactly the same October years.
        ok = {
            int(y): d for y, d in years.items()
            if min(d["w_n"], d["w_mean_n"]) >= COVER * w_hours(int(y))
            and min(d["s_n"], d["s_mean_n"]) >= COVER * S_HOURS
        }
        for key in diff:
            sides = [[d[key] for y, d in ok.items() if (y < 1995) == early and d[key]] for early in (True, False)]
            if min(map(len, sides)) >= 12:
                diff[key].append(np.log(np.mean(sides[1]) / np.mean(sides[0])))
    for key, v in diff.items():
        v = np.array(v)
        print(f"from 1995 against before, {key}: median {np.median(v):+.3f}, mean {v.mean():+.3f}, {len(v)} stations")


def horizon(z, row, col):
    """Mean positive skyline slope along the six storm bearings, out to 25 km."""
    angles = np.radians(storm.STORM_WINDS)
    steps = np.arange(1, int(HILL_REACH_M / LIFT_M) + 1)[:, None]
    north = np.rint(steps * np.cos(angles)).astype(int)
    east = np.rint(steps * np.sin(angles)).astype(int)
    slopes = (z[row - north, col + east] - z[row, col]) / (LIFT_M * np.hypot(north, east))
    return float(np.maximum(slopes.max(axis=0), 0).mean())


def skyline_gust(x, y, lift, slope):
    """Keep crest speed-up. Replace negative lift with shelter from higher ground upwind."""
    return storm.fifty_year_gust(x, y, np.maximum(lift, 0) - slope, **CANDIDATE)


def terrain_of(stations: list[dict], keep: Path, *, building=False) -> dict:
    """Hill lift and distance to the sea of each station, as in low_gusts.build_terrain.
    A station the mapped outline cannot place (a small island) is left out and named."""
    raw, land, out = Raw.default(download=False), british_land(), {}
    for s in stations:
        x, y, h = s["x"], s["y"], s["height_m"]
        try:
            nearest, _ = coast_distances(land, x, y)
        except ValueError:
            print(f"outside the mapped land, left out: {s['src_id']} at {x:.0f}, {y:.0f}")
            continue
        a, b = (np.floor(v / LIFT_M) * LIFT_M for v in (x, y))
        pad = HILL_REACH_M + 2 * LIFT_M
        z = np.nan_to_num(os_terrain50(raw, Grid("EPSG:27700", LIFT_M, a - pad, b - pad, a + pad + LIFT_M, b + pad + LIFT_M)))
        up, m = storm.lift(z, LIFT_M), z.shape[0] // 2
        _, lift, _, row, col = min((abs(z[r, c] - h), float(up[r, c]), float(z[r, c]), r, c) for r in range(m - 1, m + 2) for c in range(m - 1, m + 2))
        out[s["src_id"]] = {"lift_near": round(lift, 4), "nearest_km": nearest}
        if building:
            out[s["src_id"]]["horizon"] = horizon(z, row, col)
    keep.write_text(json.dumps(out, indent=1))
    return out


def period_rises(rows, references, *, fit_tail=False, power=0, rule=CANDIDATE):
    """Estimate a common level and a year-matched level outside each target's band."""
    pooled, matched, missing = [], [], []
    counts = []
    for target in rows:
        donors = [r for r in references if r["reg"] != target["reg"]]
        if not donors:
            raise ValueError("no reference stations outside the target band")
        unit = storm.fifty_year_gust(
            *[np.array([r[k] for r in donors]) for k in ("x", "y", "lift")],
            **rule | {"rise": 1.},
        )
        records = [dict(zip(r["years"], r["arr"], strict=True)) for r in donors]
        years = sorted(set().union(*records))
        peaks = np.array([[d.get(y, np.nan) for d in records] for y in years])
        pooled.append(storm.rise_from_peaks(peaks, unit))
        use = np.isin(years, target["years"])
        n = len(target["years"])
        # Give years without a reference report the frozen level. Keep every target.
        missing.append(n - int(use.sum()))
        counts.extend(np.isfinite(peaks[use]).sum(axis=1))
        weights = None
        if power:
            # Different northing bands ensure nonzero distances.
            distance = np.array([np.hypot(r["x"] - target["x"], r["y"] - target["y"]) for r in donors])
            weights = (distance.min() / distance) ** power
        if fit_tail and use.any() and not (np.isfinite(peaks[use]).sum(axis=0) >= 2).any():
            raise ValueError(f"no repeat reference outside band {target['reg']} for years {target['years']}")
        level = storm.rise_from_peaks(peaks[use], unit, fit_tail=fit_tail, weights=weights) if use.any() else 0.
        matched.append((level * use.sum() + CANDIDATE["rise"] * missing[-1]) / n)
    if fit_tail:
        print(f"  minimum reporting stations per covered reference year {min(counts, default=0)}")
    return np.array(pooled), np.array(matched), missing


def map_slopes(got: dict, deal: dict, terrain: dict, panels: list) -> None:
    """Does a wind map twice as strong in the log mean a 50-year gust, and a 50-year hourly mean, twice as strong?
    Least squares of each on the log of the map, the hill's share taken off, and 2,000 station resamples.
    Also splits coastal (<5 km) and inland (>=15 km) stations to separate coastal smoothness from regional contrast."""
    hourly = {s: {y: d | {"gust": d["mean"], "w_n": min(d["w_n"], d["w_mean_n"]), "s_n": min(d["s_n"], d["s_mean_n"])} for y, d in v.items()} for s, v in got.items()}
    name_to_src = {deal[s]["name"]: s for s in terrain if s in deal}
    for label, rows, least, era in panels:
        mean = {r["name"]: r["g50"] for r in panel(hourly, deal, terrain, least, era)}
        rows = [r for r in rows if r["name"] in mean]
        x, y, lift, g50, dsea = (np.array([r[k] for r in rows]) for k in ("x", "y", "lift", "g50", "dsea"))
        wind = np.log(storm.region(x, y))
        gust = np.log(g50 / storm.on_hill(lift, shelter=CANDIDATE["shelter"]))
        flat = np.log([mean[r["name"]] for r in rows]) - np.log1p(np.clip(storm.VALUE["hill_shear"] * lift, -CANDIDATE["shelter"], storm.VALUE["hill_most"]))
        idx = np.random.default_rng(42).integers(len(rows), size=(2000, len(rows)))
        print(f"map slopes, {label}: {len(rows)} stations, typical map wind {np.exp(wind.mean()):.2f} m/s")
        for name, v in (("gust", gust), ("hourly mean", flat), ("gust over mean", gust - flat)):
            w, t = wind[idx], v[idx]
            w = w - w.mean(1, keepdims=True)
            slopes = (w * t).sum(1) / (w * w).sum(1)
            print(f"  {name:15s} {np.polyfit(wind, v, 1)[0]:+.2f} (90% of resamples {np.quantile(slopes, .05):+.2f} to {np.quantile(slopes, .95):+.2f})")
        for sub, mask in (("coastal <5 km", dsea < 5.0), ("inland >=15 km", dsea >= 15.0)):
            if mask.sum() >= 6:
                wm, gm, fm = wind[mask], gust[mask], flat[mask]
                sg, sm = np.polyfit(wm, gm, 1)[0], np.polyfit(wm, fm, 1)[0]
                m_idx = np.random.default_rng(42).integers(len(wm), size=(2000, len(wm)))
                ww = wm[m_idx]
                ww = ww - ww.mean(1, keepdims=True)
                sr = (ww * (gm - fm)[m_idx]).sum(1) / (ww * ww).sum(1)
                print(f"  {sub:15s} (n={int(mask.sum()):2d}): gust {sg:+.2f}, hourly mean {sm:+.2f}, gust over mean {sg - sm:+.2f} (90% {np.quantile(sr, .05):+.2f} to {np.quantile(sr, .95):+.2f})")
        ld = np.log10(np.maximum(dsea, 0.1))
        X = np.column_stack([np.ones_like(ld), ld])
        w_r = wind - X @ np.linalg.lstsq(X, wind, rcond=None)[0]
        X2 = np.column_stack([np.ones_like(ld), wind, ld])
        ratio = gust - flat
        r_r = ratio - X @ np.linalg.lstsq(X, ratio, rcond=None)[0]
        print(f"  50-yr ratio corr: with log10(dsea) {np.corrcoef(ratio, ld)[0, 1]:+.2f}, with log(map) {np.corrcoef(ratio, wind)[0, 1]:+.2f}, partial | log10(dsea) {np.corrcoef(r_r, w_r)[0, 1]:+.2f}")
        for name, v in (("gust | dsea", gust), ("mean | dsea", flat), ("ratio | dsea", ratio)):
            b = np.linalg.lstsq(X2, v, rcond=None)[0][1]
            boots = [np.linalg.lstsq(X2[k], v[k], rcond=None)[0][1] for k in idx]
            print(f"  {name:15s} {b:+.2f} (90% of resamples {np.quantile(boots, .05):+.2f} to {np.quantile(boots, .95):+.2f})")
        gfs = np.array([
            float(np.median([got[name_to_src[r["name"]]][str(yr)]["gf"] for yr in r["years"] if got[name_to_src[r["name"]]][str(yr)]["gf"] is not None]))
            for r in rows
        ])
        gf_r = gfs - X @ np.linalg.lstsq(X, gfs, rcond=None)[0]
        print(f"  hourly median gf corr: with log10(dsea) {np.corrcoef(gfs, ld)[0, 1]:+.2f}, with log(map) {np.corrcoef(gfs, wind)[0, 1]:+.2f}, partial | log10(dsea) {np.corrcoef(gf_r, w_r)[0, 1]:+.2f}")


def coast_and_contrast(panels: list) -> None:
    """Build-only test of coastal exposure combined with even_shake (scaling mean wind vs full gust, nearest vs
    six storm bearings) and nested leave-one-band-out fitting of a wind-map power."""
    land = british_land()
    shake = storm.VALUE["gust_shake"]
    cache = {}

    def upwind_factor(x, y):
        key = (round(x, 1), round(y, 1))
        if key not in cache:
            _, rays = coast_distances(land, x, y)
            cache[key] = float(np.mean(storm.near_sea([0.0] * 6 if rays is None else rays)))
        return cache[key]

    print("\nCoast and map-contrast checks (building, leave-one-northing-band-out rise fit):")
    for label, rows in panels:
        if len(rows) < 10:
            continue
        x, y, lift, dsea, o50, o10 = (np.array([r[k] for r in rows]) for k in ("x", "y", "lift", "dsea", "g50", "g10"))
        bands = np.array([r["reg"] for r in rows])
        v = storm.region(x, y)
        hill = np.clip(storm.VALUE["hill_shear"] * lift, -CANDIDATE["shelter"], storm.VALUE["hill_most"])
        up6 = np.array([upwind_factor(r["x"], r["y"]) for r in rows])
        u_even = storm.fifty_year_gust(x, y, lift, rise=1.0, shelter=CANDIDATE["shelter"], shake_wind=EVEN["shake_wind"])
        u_near_mean = storm.fifty_year_gust(x, y, lift, rise=1.0, coast_km=dsea, shelter=CANDIDATE["shelter"], shake_wind=EVEN["shake_wind"])
        u_near_full = u_even * storm.near_sea(dsea)
        u_up6_mean = storm.VALUE["gust_factor"] * (v * up6 * (1 + hill) + shake * EVEN["shake_wind"]) / (1 + shake)
        u_up6_full = u_even * up6

        def lbo(unit):
            pred = np.empty_like(o50)
            for b in np.unique(bands):
                tr = bands != b
                pred[~tr] = unit[~tr] * np.exp(np.mean(np.log(o50[tr] / unit[tr])))
            return pred

        def lbo_power(coast_fac):
            pred = np.empty_like(o50)
            for b in np.unique(bands):
                tr = bands != b
                p, a = np.polyfit(np.log(v[tr] / EVEN["shake_wind"]), np.log(o50[tr] / (storm.VALUE["gust_factor"] * EVEN["shake_wind"] * storm.on_hill(lift[tr], shelter=CANDIDATE["shelter"]) * coast_fac[tr])), 1)
                pred[~tr] = storm.VALUE["gust_factor"] * EVEN["shake_wind"] * np.exp(a) * ((v[~tr] / EVEN["shake_wind"]) ** p) * storm.on_hill(lift[~tr], shelter=CANDIDATE["shelter"]) * coast_fac[~tr]
            return pred

        p_even = lbo(u_even)
        print(f"  {label} (n={len(rows)}):")
        for name, pred in (
            ("even", p_even),
            ("even + near (mean)", lbo(u_near_mean)),
            ("even + near (full)", lbo(u_near_full)),
            ("even + up6 (mean)", lbo(u_up6_mean)),
            ("even + up6 (full)", lbo(u_up6_full)),
            ("nested power", lbo_power(np.ones_like(v))),
            ("nested power + up6", lbo_power(up6)),
        ):
            e = errors(pred, o50, o10)
            r10 = float(np.sqrt(np.mean(np.log(storm.gust(pred, 0.9) / o10) ** 2)))
            extra = ""
            if name != "even":
                parts = []
                for s in (42, 43, 44):
                    idx = np.random.default_rng(s).integers(len(rows), size=(2000, len(rows)))
                    q = np.quantile(
                        np.sqrt(np.mean(np.log(pred[idx] / o50[idx]) ** 2, 1)) - np.sqrt(np.mean(np.log(p_even[idx] / o50[idx]) ** 2, 1)),
                        [0.05, 0.5, 0.95],
                    )
                    parts.append(f"s{s} {q[1]:+.4f} [{q[0]:+.4f}, {q[2]:+.4f}]")
                extra = "  " + "  ".join(parts)
            print(f"    {name:20s} rms50 {e.rms50:.4f} rms10 {r10:.4f} both {e.both:2d}/{len(rows)} worst {max(e.worst50, e.worst10):.1%}{extra}")


def compare_periods(rows, references):
    pooled, matched, missing = period_rises(rows, references)
    unit = storm.fifty_year_gust(
        *[np.array([r[k] for r in rows]) for k in ("x", "y", "lift")],
        rise=1., shelter=CANDIDATE["shelter"],
    )
    o50, o10 = (np.array([r[k] for r in rows]) for k in ("g50", "g10"))
    frozen = unit * CANDIDATE["rise"]
    new = unit * matched
    tail = unit * period_rises(rows, references, fit_tail=True)[1]
    print(f"  period missing {sum(missing)} of {sum(r['n'] for r in rows)}, rise {matched.min():.4f}-{matched.max():.4f}")
    for name, p in (("frozen", frozen), ("pooled", unit * pooled), ("matched", new), ("tail", tail)):
        e = errors(p, o50, o10)
        rms10 = np.sqrt(np.mean(np.log(storm.gust(p, .9) / o10) ** 2))
        print(f"  period {name} joint {e.both} rms50/10 {e.rms50:.4f} {rms10:.4f} worst50/10 {e.worst50:.1%} {e.worst10:.1%}")
    for i, r in enumerate(rows):
        a, b = (abs(np.log(p[i] / o50[i])) for p in (frozen, new))
        c, d = (abs(np.log(storm.gust(p[i], .9) / o10[i])) for p in (frozen, new))
        print(f"  matched {r['name']} missing {missing[i]} change in absolute log error 50/10 {b-a:+.4f} {d-c:+.4f}")
    compare_levels(rows, frozen, new, o50, o10, "period")
    compare_levels(rows, new, tail, o50, o10, "tail")
    for power in (.5, 1, 2):
        local = unit * period_rises(rows, references, fit_tail=True, power=power)[1]
        label = f"distance^{power}"
        e = errors(local, o50, o10)
        rms10 = np.sqrt(np.mean(np.log(storm.gust(local, .9) / o10) ** 2))
        print(f"  {label} joint {e.both} rms50/10 {e.rms50:.4f} {rms10:.4f} worst50/10 {e.worst50:.1%} {e.worst10:.1%}")
        for i, r in enumerate(rows):
            d50 = abs(np.log(local[i] / o50[i])) - abs(np.log(tail[i] / o50[i]))
            d10 = abs(np.log(storm.gust(local[i], .9) / o10[i])) - abs(np.log(storm.gust(tail[i], .9) / o10[i]))
            print(f"  {label} {r['name']} change in absolute log error 50/10 {d50:+.4f} {d10:+.4f}")
        compare_levels(rows, tail, local, o50, o10, label)
        if power == 1:
            even = storm.fifty_year_gust(*[np.array([r[k] for r in rows]) for k in ("x", "y", "lift")], **EVEN | {"rise": 1.})
            even = even * period_rises(rows, references, fit_tail=True, power=power, rule=EVEN)[1]
            e = errors(even, o50, o10)
            print(f"  {label} with even shake joint {e.both} rms50 {e.rms50:.4f} worst50/10 {e.worst50:.1%} {e.worst10:.1%}")
            compare_levels(rows, local, even, o50, o10, f"{label} with even shake")


def compare_levels(rows, frozen, new, o50, o10, label):
    bands = np.array([r["reg"] for r in rows])
    for band in np.unique(bands):
        keep = bands != band
        if keep.any():
            old, after = (errors(p[keep], o50[keep], o10[keep]) for p in (frozen, new))
            print(f"  {label} excluding {band} joint {after.both-old.both:+d} rms50 {after.rms50-old.rms50:+.4f}")
    for seed in (42, 43, 44):
        idx = np.random.default_rng(seed).integers(len(rows), size=(2000, len(rows)))
        before, after = (np.sqrt(np.mean(np.log(p[idx] / o50[idx]) ** 2, axis=1)) for p in (frozen, new))
        print(f"  {label} seed {seed} delta rms50 p05/50/95", np.quantile(after - before, [.05, .5, .95]))


def main(folder: Path, part: str) -> None:
    if part == "sealed":
        raise ValueError("sealed stations are never read here")
    deal = {r["src_id"]: r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv")) if r["part"] == part and float(r["height_m"]) < LOW_M}
    got = peaks(folder, part, deal)
    stations = [{"src_id": s, "x": float(deal[s]["x"]), "y": float(deal[s]["y"]), "height_m": float(deal[s]["height_m"])} for s in sorted(got) if s in deal]
    rows_mark = hashlib.sha256("\n".join(f"{s['src_id']},{s['x']},{s['y']},{s['height_m']}" for s in stations).encode()).hexdigest()[:12]
    tag = "skyline" if part == "build" else "terrain"
    keep = ROOT / f"out/midas-gusts-{tag}-{part}-{rows_mark}.json"
    terrain = json.loads(keep.read_text()) if keep.exists() else terrain_of(stations, keep, building=part == "build")
    eras(got, deal)
    climate25 = panel(got, deal, terrain, 25, (1980, 2009))
    climate20 = panel(got, deal, terrain, 20, (1980, 2009))
    whole20 = panel(got, deal, terrain, 20)
    winters = panel(got, deal, terrain, 14, (1999, 2012), winter=True)
    panels = [
        ("1981-2010 climate (October years 1980-2009), 25 years or more", climate25),
        ("1981-2010 climate, 20 years or more", climate20),
        ("whole record, 30 years or more", panel(got, deal, terrain, 30)),
        ("whole record, 20 years or more", whole20),
        ("1999-2024, 20 years or more", panel(got, deal, terrain, 20, (1999, 2024))),
        ("winters 1999-2012 (the NOAA window)", winters),
    ]
    if part == "build":
        winter_refs = panel(got, deal, terrain, 20, winter=True)
        map_slopes(got, deal, terrain, [("climate_25", climate25, 25, (1980, 2009)), ("whole_30", panels[2][1], 30, None), ("whole_20", whole20, 20, None), ("modern", panels[4][1], 20, (1999, 2024))])
        coast_and_contrast(panels)
    for label, rows in panels:
        score(rows, label, building=part == "build")
        if part == "build" and rows:
            compare_periods(rows, winter_refs if rows is winters else whole20)
    forecast(climate25, climate20, whole20)
    for name in ("LARKHILL", "ESKDALEMUIR", "TIREE"):
        r = next((r for r in whole20 if name in r["name"]), None)
        if r:
            pred = float(storm.fifty_year_gust(r["x"], r["y"], r["lift"]))
            print(f"{r['name']}: {r['n']} years, seen 50/10 {r['g50']:.1f}/{r['g10']:.1f}, default {pred:.1f}/{float(storm.gust(pred, 0.9)):.1f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
