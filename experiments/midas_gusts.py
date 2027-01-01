"""Yearly strongest gusts at British lowland MIDAS stations beside the storm rule (midas_gusts.yaml).

uv run python experiments/midas_gusts.py MIDAS_FOLDER build
MIDAS_FOLDER holds mean-wind/ of MIDAS Open hourly files (scripts/fetch_midas.py). Only stations
whose part in checks/data/midas_split.csv is the one named are read; sealed is refused. Yearly
peaks and terrain are cached in out/. Height, place and part come from the split, never the folder.
"""

import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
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
COVER = 0.8  # share of a half-year's hours that must hold a gust
W_HOURS, S_HOURS = 4368, 4392  # October to March, April to September
CANDIDATE = {"rise": 1.10, "shelter": 0.15}  # frozen in midas_gusts.yaml before any test look
Y10, Y50 = float(-np.log(-np.log(0.9))), float(-np.log(-np.log(0.98)))


def station(folder: Path) -> tuple[str, dict]:
    """Per October year: hours holding a gust in each half, the half and year peaks, the year's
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
        d = years.setdefault(year - (month <= 9), {"w_n": 0, "s_n": 0, "w": 0.0, "s": 0.0, "mean": 0.0, "gf": []})
        half = "w" if month >= 10 or month <= 3 else "s"
        if gust is not None:
            d[half + "_n"] += 1
            d[half] = max(d[half], gust)
        if mean is not None:
            d["mean"] = max(d["mean"], mean)
            if gust is not None and mean >= 20:
                d["gf"].append(gust / mean)
    return folder.name[:5], {
        str(y): {"w_n": d["w_n"], "s_n": d["s_n"], "gust": round(max(d["w"], d["s"]) * KNOT, 3), "winter": round(d["w"] * KNOT, 3),
                 "mean": round(d["mean"] * KNOT, 3), "gf": round(float(np.median(d["gf"])), 4) if len(d["gf"]) >= 20 else None}
        for y, d in sorted(years.items())
    }


def peaks(folder: Path, part: str, deal: dict) -> dict:
    keep = ROOT / f"out/midas-gusts-{part}.json"
    if keep.exists():
        return json.loads(keep.read_text())
    jobs = [p for p in sorted((folder / "mean-wind").iterdir()) if p.name[:5] in deal]
    if not jobs:
        raise ValueError(f"no {part} stations under {folder}/mean-wind")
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
            if d["w_n"] >= COVER * W_HOURS and (winter or d["s_n"] >= COVER * S_HOURS) and (era is None or era[0] <= int(y) <= era[1])
        }
        if len(vals) < least:
            continue
        arr = np.array([vals[y] for y in sorted(vals)])
        g50, spread = fifty(arr)
        rows.append({
            "name": deal[src]["name"], "x": x, "y": y, "h": height, "n": len(vals), "years": sorted(vals), "arr": arr,
            "g50": float(g50), "g10": float(g50 * (1 + spread * (Y10 - Y50))), "sp": float(spread),
            "lift": terrain[src]["lift_near"], "dsea": terrain[src]["nearest_km"], "reg": int(y // 200_000),
        })
    return rows


def score(rows: list[dict], label: str) -> None:
    if len(rows) < 5:
        print(f"\n{label}: only {len(rows)} stations")
        return
    o50, o10 = (np.array([r[k] for r in rows]) for k in ("g50", "g10"))
    base = np.array([1.52 * float(storm.region(r["x"], r["y"])) * float(storm.on_hill(r["lift"])) for r in rows])
    print(f"\n{label}: {len(rows)} stations, a median of {np.median([r['n'] for r in rows]):.0f} years, "
          f"median spread {np.median([r['sp'] for r in rows]):.4f}, implied rise {np.exp(np.log(o50 / base).mean()):.3f} (geometric mean)")

    def show(name: str, pred) -> np.ndarray:
        p50 = np.asarray(pred, float)
        p10 = storm.gust(p50, 0.9)
        both = (np.abs(p50 / o50 - 1) <= 0.1) & (np.abs(p10 / o10 - 1) <= 0.1)
        print(f"  {name:28s} rms50 {np.sqrt((np.log(p50 / o50) ** 2).mean()):.3f} rms10 {np.sqrt((np.log(p10 / o10) ** 2).mean()):.3f} "
              f"mean {(p50 / o50 - 1).mean():+.1%} both {both.sum():2d}/{len(rows)} worst {np.max(np.abs(p50 / o50 - 1)):.1%}")
        return p50

    gust = lambda r, **kw: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], **kw))  # noqa: E731
    show("constant", [np.exp(np.log(o50).mean())] * len(rows))
    show("altitude", [float(storm.fifty_year_gust_by_altitude(r["x"], r["y"], r["h"])) for r in rows])
    default = show("default", [gust(r) for r in rows])
    candidate = show("candidate", [gust(r, **CANDIDATE) for r in rows])
    show("coast (opt-in)", [gust(r, coast_km=r["dsea"]) for r in rows])
    show("rise fitted here", [gust(r, rise=float(np.exp(np.log(o50 / base).mean()))) for r in rows])
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(rows), (2000, len(rows)))
    change = np.sqrt((np.log(candidate[idx] / o50[idx]) ** 2).mean(1)) - np.sqrt((np.log(default[idx] / o50[idx]) ** 2).mean(1))
    print(f"  candidate minus default rms50: {np.sqrt((np.log(candidate / o50) ** 2).mean()) - np.sqrt((np.log(default / o50) ** 2).mean()):+.4f} "
          f"(90% station bootstrap {np.quantile(change, 0.05):+.4f} to {np.quantile(change, 0.95):+.4f})")
    for reg in sorted({r["reg"] for r in rows}):
        m = np.array([r["reg"] != reg for r in rows])
        print(f"  leaving out northing band {reg}: candidate rms50 {np.sqrt((np.log(candidate[m] / o50[m]) ** 2).mean()):.3f}, default {np.sqrt((np.log(default[m] / o50[m]) ** 2).mean()):.3f}")


def eras(got: dict, deal: dict) -> None:
    """Paired change at one station between the years before 1995 and from 1995: strongest gust,
    strongest hourly mean, and the gust over the mean on strong hours (needs 12 covered years a side)."""
    diff = {"gust": [], "mean": [], "gf": []}
    for src, years in got.items():
        if src not in deal:
            continue
        ok = {int(y): d for y, d in years.items() if d["w_n"] >= COVER * W_HOURS and d["s_n"] >= COVER * S_HOURS}
        for key in diff:
            sides = [[d[key] for y, d in ok.items() if (y < 1995) == early and d[key]] for early in (True, False)]
            if min(map(len, sides)) >= 12:
                diff[key].append(np.log(np.mean(sides[1]) / np.mean(sides[0])))
    for key, v in diff.items():
        v = np.array(v)
        print(f"from 1995 against before, {key}: median {np.median(v):+.3f}, mean {v.mean():+.3f}, {len(v)} stations")


def terrain_of(stations: list[dict], keep: Path) -> dict:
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
        _, lift, _ = min((abs(z[r, c] - h), float(up[r, c]), float(z[r, c])) for r in range(m - 1, m + 2) for c in range(m - 1, m + 2))
        out[s["src_id"]] = {"lift_near": round(lift, 4), "nearest_km": nearest}
    keep.write_text(json.dumps(out, indent=1))
    return out


def main(folder: Path, part: str) -> None:
    if part == "sealed":
        raise ValueError("sealed stations are never read here")
    deal = {r["src_id"]: r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv")) if r["part"] == part and float(r["height_m"]) < LOW_M}
    got = peaks(folder, part, deal)
    keep = ROOT / f"out/midas-gusts-terrain-{part}.json"
    if keep.exists():
        terrain = json.loads(keep.read_text())
    else:
        stations = [{"src_id": s, "x": float(deal[s]["x"]), "y": float(deal[s]["y"]), "height_m": float(deal[s]["height_m"])} for s in sorted(got) if s in deal]
        terrain = terrain_of(stations, keep)
    eras(got, deal)
    for label, rows in [
        ("1981-2010 climate (October years 1980-2009), 25 years or more", panel(got, deal, terrain, 25, (1980, 2009))),
        ("1981-2010 climate, 20 years or more", panel(got, deal, terrain, 20, (1980, 2009))),
        ("whole record, 30 years or more", panel(got, deal, terrain, 30)),
        ("whole record, 20 years or more", panel(got, deal, terrain, 20)),
        ("1999-2024, 20 years or more", panel(got, deal, terrain, 20, (1999, 2024))),
        ("winters 1999-2012 (the NOAA window)", panel(got, deal, terrain, 14, (1999, 2012), winter=True)),
    ]:
        score(rows, label)
    rows = panel(got, deal, terrain, 20)
    for name in ("LARKHILL", "ESKDALEMUIR", "TIREE"):
        r = next((r for r in rows if name in r["name"]), None)
        if r:
            pred = float(storm.fifty_year_gust(r["x"], r["y"], r["lift"]))
            print(f"{r['name']}: {r['n']} years, seen 50/10 {r['g50']:.1f}/{r['g10']:.1f}, default {pred:.1f}/{float(storm.gust(pred, 0.9)):.1f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
