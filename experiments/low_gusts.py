"""British lowland winter and annual gusts from NOAA ISD WMO SYNOP (90710 911ff) on MIDAS build stations only (experiments/low_gusts.yaml).

uv run python experiments/low_gusts.py --cache OUT.json --terrain TERR.json [--fetch] [--common-winters]
Strictly reads stations matched to part == 'build' in checks/data/midas_split.csv; test, sealed, Moor House, Cairn Gorm and Ireland stay shut."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
import time
import urllib.request
import zlib
from http.client import HTTPException
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import shapely as sh
from hill_pairs import fifty
from pyproj import Transformer

from wold.cut import HILL_REACH_M, LIFT_M
from wold.engine import storm
from wold.engine.params import VALUE
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

ROOT = Path(__file__).parents[1]
KNOT = 0.514444
Y10, Y50 = float(-np.log(-np.log(0.9))), float(-np.log(-np.log(0.98)))


def select_build_stations() -> list[dict]:
    """Match NOAA ISD UK stations (<3 km) strictly to part == 'build' in checks/data/midas_split.csv."""
    midas = list(csv.DictReader(open(ROOT / "checks/data/midas_split.csv")))
    tr = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    txt = urllib.request.urlopen("https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv", timeout=30).read().decode("utf-8", "replace")
    isd = [r for r in csv.DictReader(io.StringIO(txt)) if r["CTRY"] == "UK" and r["LAT"] and r["LON"]]

    cands, seen = [], set()
    for r in isd:
        lat, lon = float(r["LAT"]), float(r["LON"])
        if lon < -8.5 or (54.0 < lat < 55.4 and lon < -5.3):
            continue
        x, y = tr.transform(lon, lat)
        if not (0 <= x <= 600_000 and 0 <= y <= 1_200_000):
            continue
        best_d, best_m = min((math.hypot(x - float(m["x"]), y - float(m["y"])), m) for m in midas)
        y0, y1 = int(r["BEGIN"][:4]), int(r["END"][:4])
        if (
            best_d < 3000
            and best_m["part"] == "build"
            and "moor-house" not in best_m["file"]
            and "cairn-gorm" not in best_m["file"]
            and y0 <= 1995
            and y1 >= 2020
            and float(best_m["height_m"]) < 250
        ):
            if best_m["src_id"] in seen:
                continue
            seen.add(best_m["src_id"])
            cands.append({
                "src_id": best_m["src_id"], "name": best_m["name"], "county": best_m["county"],
                "isd_id": f"{r['USAF']}-{r['WBAN']}", "isd_name": r["STATION NAME"],
                "lat": lat, "lon": lon, "x": float(best_m["x"]), "y": float(best_m["y"]),
                "height_m": float(best_m["height_m"]), "match_m": round(best_d, 1),
            })
    return sorted(cands, key=lambda d: d["src_id"])


# FM-12 AAXX YYGGiw. iw 0/1 denotes m/s, 3/4 knots.
HEADER = re.compile(r"AAXX\s+\d{4}([0134])\s")
BARE = re.compile(r"(\d{5})\s+[\d/]{5}\s+[\d/]{3}(\d{2})(?=\s)")
HOURLY = re.compile(r"(?<!\S)90710\s+911(\d{2})(?:\s+00(\d{3}))?(?=\s|$)")
CACHE_VERSION = 4


def hourly_gust(line: str, mean: float) -> tuple[float, str] | None:
    """Return m/s and the wind indicator, or "matched" when inferred."""
    start = line.find("REMSYN")
    if start < 0 or line[41:46] != "FM-12":
        return None
    report = line[start + 9:].strip().rstrip(";=")
    header = HEADER.match(report)
    if header:
        unit = KNOT if header[1] in "34" else 1.0
    else:
        # Some archives keep the station and Nddff but strip YYGGiw.
        # For a separate sensitivity, require the coded mean to reproduce
        # ISD's independently normalised tenths of m/s in exactly one unit.
        bare = BARE.match(report)
        if not bare or bare[1] != line[4:9] or bare[2] == "99":
            return None
        units = [u for u in (KNOT, 1.0) if abs(int(bare[2]) * u - mean) <= 0.051]
        if len(units) != 1:
            return None
        unit = units[0]
    _, sep, section = report.partition(" 333 ")
    if not sep:
        return None
    section = re.split(r"(?<!\S)(?:444|555)\b|[;=]", section, maxsplit=1)[0]
    match = HOURLY.search(section)
    if not match:
        return None
    speed = int(match[1])
    if speed == 99 and match[2]:
        speed = int(match[2])
        if speed < 100:
            return None
    gust = speed * unit
    if not 0 < gust < 140 * KNOT or (gust > 35 and mean < 10):
        return None
    return gust, header[1] if header else "matched"


def read_year(isd_id: str, yr: int) -> str:
    name = f"{isd_id}-{yr}.gz"
    url = f"https://www.ncei.noaa.gov/pub/data/noaa/{yr}/{name}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                data = response.read()
            raw = gzip.decompress(data).decode("latin1")
            if not raw or raw[4:19] != isd_id.replace("-", "") + str(yr):
                raise ValueError("empty or wrong station-year")
            return raw
        except (OSError, EOFError, HTTPException, zlib.error, ValueError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code == 404:
                raise
            time.sleep(2**attempt)
    raise AssertionError


def _parse_isd_year(args):
    src_id, isd_id, yr = args
    raw = read_year(isd_id, yr)
    by_win = {}
    for line in raw.splitlines():
        dt = line[15:25]
        mo = int(dt[4:6])
        # Both halves belong to the year starting in October.
        win = yr - int(mo <= 9)
        if 4 <= mo <= 9:
            win = f"summer{win}"
        d = by_win.setdefault(win, {"hrs": set(), "nbufr": 0, "explicit": [], "matched": [], "measured": []})
        d["hrs"].add(dt)
        d["nbufr"] += int("BUFR" in line)
        if "911" not in line:
            continue
        w = int(line[65:69]) / 10.0 if line[65:69] != "9999" and line[69] in "01459" else math.nan
        result = hourly_gust(line, w)
        if result:
            v, indicator = result
            peak = [round(v, 2), w if math.isfinite(w) else -1, dt]
            d["matched" if indicator == "matched" else "explicit"].append(peak)
            if indicator in ("1", "4"):
                d["measured"].append(peak)
    for d in by_win.values():
        d["n_hrs"] = len(d.pop("hrs"))
        for key in ("explicit", "matched", "measured"):
            d["n_" + key] = len(d[key])
            d[key] = sorted(d[key], key=lambda t: -t[0])[:3]
    return src_id, by_win


def fetch_isd(out_path: Path, *, common=False) -> list[dict]:
    stations = select_build_stations()
    years = range(1999, 2014) if common else range(1993, 2026)
    tasks = [(s["src_id"], s["isd_id"], yr) for s in stations for yr in years]
    merged = {s["src_id"]: {} for s in stations}
    missing, failures = [], []
    with ThreadPoolExecutor(16) as ex:
        jobs = [(task, ex.submit(_parse_isd_year, task)) for task in tasks]
        for (_, station, year), job in jobs:
            try:
                src_id, comp = job.result()
            except HTTPError as exc:
                (missing if exc.code == 404 else failures).append(f"{station}/{year}: {exc}")
                continue
            except (OSError, EOFError, HTTPException, zlib.error, ValueError) as exc:
                failures.append(f"{station}/{year}: {exc}")
                continue
            for win, d in comp.items():
                cur = merged[src_id].setdefault(win, {"n_hrs": 0, "nbufr": 0, "n_explicit": 0, "n_matched": 0, "n_measured": 0, "explicit": [], "matched": [], "measured": []})
                for k in ("n_hrs", "nbufr", "n_explicit", "n_matched", "n_measured"):
                    cur[k] += d[k]
                for k in ("explicit", "matched", "measured"):
                    cur[k] = sorted(cur[k] + d[k], key=lambda t: -t[0])[:3]
    if failures:
        raise RuntimeError("Incomplete ISD fetch, no cache written:\n" + "\n".join(missing + failures))
    for s in stations:
        s["isd"] = {str(k): v for k, v in sorted(merged[s["src_id"]].items(), key=lambda item: str(item[0]))}
    out_path.write_text(json.dumps(dict(version=CACHE_VERSION, common=common, missing=missing, stations=stations), indent=1))
    return load_cache(out_path, common=common)


def load_cache(path: Path, *, common=False) -> list[dict]:
    cache = json.loads(path.read_text())
    if not isinstance(cache, dict) or cache.get("version") != CACHE_VERSION:
        raise ValueError("Unvalidated ISD cache, rerun with --fetch")
    if cache.get("common", False) and not common:
        raise ValueError("short ISD cache, rerun with --fetch or use --common-winters")
    for gap in cache["missing"]:
        print("Unavailable station-year", gap, file=sys.stderr)
    return cache["stations"]


LAND_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
LAND_SHA256 = "1ac90796408bc6ad6911d69448485d3c4dbf2190370080368a09976e1c9f7416"


def british_land():
    """Natural Earth 1:10m land, clipped well outside the 100 km reach of the coast rule."""
    with urllib.request.urlopen(LAND_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != LAND_SHA256:
        raise ValueError("unexpected Natural Earth land file")
    return project_land(data)


def project_land(data):
    land = sh.clip_by_rect(sh.from_geojson(data), -13, 47, 6, 63)
    tr = Transformer.from_crs(4326, 27700, always_xy=True)
    return sh.union_all(sh.get_parts(sh.transform(land, tr.transform, interleaved=False)))


def coast_distances(land, x, y):
    """Nearest coast and first sea along each storm bearing, in km."""
    site = sh.Point(x, y)
    if not land.covers(site):
        # A small island or headland can fall outside the generalised outline.
        if site.distance(land) > 1000 * storm.COAST_KM[0]:
            raise ValueError(f"station outside mapped land at {x}, {y}")
        return 0.0, None
    coast = land.boundary
    angles = np.radians(storm.STORM_WINDS)
    reach = storm.COAST_KM[-1]
    distances = []
    for angle in angles:
        end = (x + reach * 1000 * np.sin(angle), y + reach * 1000 * np.cos(angle))
        hits = sh.LineString([(x, y), end]).intersection(coast)
        distances.append(reach if hits.is_empty else site.distance(hits) / 1000)
    return site.distance(coast) / 1000, distances


def build_terrain(stations: list[dict], out_path: Path) -> dict:
    raw = Raw.default(download=False)
    land = british_land()
    out = {}
    for s in stations:
        x, y, h = s["x"], s["y"], s["height_m"]
        a, b = math.floor(x / LIFT_M) * LIFT_M, math.floor(y / LIFT_M) * LIFT_M
        pad = HILL_REACH_M + 2 * LIFT_M
        z = np.nan_to_num(os_terrain50(raw, Grid("EPSG:27700", LIFT_M, a - pad, b - pad, a + pad + LIFT_M, b + pad + LIFT_M)))
        up, m = storm.lift(z, LIFT_M), z.shape[0] // 2
        _, lift_near, z_near = min((abs(z[r, c] - h), float(up[r, c]), float(z[r, c])) for r in range(m - 1, m + 2) for c in range(m - 1, m + 2))
        nearest, fetch = coast_distances(land, x, y)
        out[s["src_id"]] = {"lift_near": round(lift_near, 4), "z_near": round(z_near, 1),
                            "nearest_km": nearest, "storm_km": fetch}
    out_path.write_text(json.dumps(out, indent=1))
    return out


def qc_911(peaks: list) -> float:
    """Quality-control an un-QC'd raw SYNOP 911ff half-year record using internal gust/mean and top-2 checks only."""
    valid = [t for t in peaks if t[0] <= 58.0 and not (t[1] >= 0 and t[0] > 35.0 and t[0] > 2.5 * max(t[1], 0.1))]
    if not valid:
        return np.nan
    if len(valid) >= 2 and valid[0][0] > 40.0 and valid[0][0] - valid[1][0] > 12.0:
        return float(valid[1][0])
    return float(valid[0][0])


def storm_coast(x, y, lift, distances):
    """Average the six exposure multipliers after applying the nonlinear coast rule."""
    if distances is None:
        return float(storm.fifty_year_gust(x, y, lift, coast_km=0))
    if len(distances) != len(storm.STORM_WINDS):
        raise ValueError("need one distance per storm bearing")
    return float(np.mean(storm.fifty_year_gust(x, y, lift, coast_km=distances)))


def winter_pairs(peaks, default, candidate, seed):
    """Resample whole periods together across stations, refitting both return levels."""
    n = peaks.shape[1]
    draws = np.random.default_rng(seed).integers(n, size=(1000, n))
    ordered = np.sort(peaks[:, draws], axis=-1)
    # Vectorised hill_pairs.fifty, one L-moment fit per station and draw.
    mean = ordered.mean(axis=-1)
    scale = (2 * (ordered * np.arange(n)).sum(axis=-1) / (n * (n - 1)) - mean) / np.log(2)
    g50 = mean + scale * (3.902 - 0.5772)
    g10 = g50 + scale * (Y10 - Y50)

    def scores(pred):
        ratio = pred[:, None] / g50
        ten = storm.gust(pred, 0.9)[:, None] / g10
        both = (np.abs(ratio - 1) <= 0.10) & (np.abs(ten - 1) <= 0.10)
        return np.sqrt(np.mean(np.log(ratio)**2, axis=0)), both.sum(axis=0)

    rms, count = scores(candidate)
    base_rms, base_count = scores(default)
    return np.quantile([rms - base_rms, count - base_count], [0.05, 0.5, 0.95], axis=1).T


def period_peak(records, year, keys, *, annual):
    """Require the same coverage and peak checks in each half of an October year."""
    halves = [str(year)]
    if annual:
        halves.append(f"summer{year}")
    peaks = []
    for half in halves:
        d = records.get(half)
        if not d or d["n_hrs"] < 3500 or d["nbufr"] > 300 or sum(d["n_" + k] for k in keys) < 150:
            return np.nan
        top = sorted((peak for k in keys for peak in d[k]), key=lambda t: -t[0])[:3]
        peak = qc_911(top)
        if not np.isfinite(peak):
            return np.nan
        peaks.append(peak)
    return max(peaks)


def score_period(stations: list[dict], terr: dict, y0: int, y1: int, min_periods: int = 14, *, panel: str = "explicit", annual=False) -> None:
    rows = []
    periods = []
    summer_wins = 0
    keys = ("explicit", "matched") if panel == "combined" else (panel,)
    for s in stations:
        t = terr[s["src_id"]]
        vals = {}
        for w in range(y0, y1 + 1):
            peak = period_peak(s["isd"], w, keys, annual=annual)
            if np.isfinite(peak):
                vals[w] = peak
        if len(vals) < min_periods:
            continue
        periods.extend(vals)
        if annual:
            summer_wins += sum(v > period_peak(s["isd"], w, keys, annual=False) for w, v in vals.items())
        arr = np.array([vals[w] for w in sorted(vals)])
        g50, sp = fifty(arr)
        g10 = g50 * (1 + sp * (Y10 - Y50))
        rows.append({
            "name": s["name"], "n": len(vals), "x": s["x"], "y": s["y"], "z": s["height_m"],
            "lift": t["lift_near"], "d_sea": t["nearest_km"], "fetch": t["storm_km"], "g10": float(g10), "g50": float(g50), "sp": float(sp),
            "reg": int(s["y"] // 200_000), "years": sorted(vals), "peaks": arr,
        })

    print("October to September" if annual else "October to March", panel)
    if len(rows) < 2:
        print(f"{y0}-{y1}: only {len(rows)} qualifying stations at >= {min_periods} periods")
        return
    print(f"{len(periods)} station-periods, first {min(periods)}, last {max(periods)} (October starting year)")
    if annual:
        print(f"April to September beat winter in {summer_wins} of {len(periods)} station-years")
    o50 = np.array([r["g50"] for r in rows])
    o10 = np.array([r["g10"] for r in rows])
    const50 = float(np.exp(np.mean(np.log(o50))))
    shake = VALUE["gust_shake"]

    def shelter_gust(r, low: float, shear_neg: float) -> float:
        gain = 2.0 * r["lift"] if r["lift"] >= 0 else shear_neg * r["lift"]
        on_h = (np.clip(gain, low, VALUE["hill_most"]) + 1 + shake) / (1 + shake)
        return float(VALUE["gust_factor"] * VALUE["gust_rise"] * storm.region(r["x"], r["y"]) * on_h)

    rules = [
        ("baseline: constant",       lambda r: const50),
        ("old: altitude 0.001/m",    lambda r: float(storm.fifty_year_gust_by_altitude(r["x"], r["y"], r["z"]))),
        ("default (rise=1.04)",      lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"]))),
        ("opt-in coast (BS 6399-2)", lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], coast_km=r["d_sea"]))),
        ("storm bearings",            lambda r: storm_coast(r["x"], r["y"], r["lift"], r["fetch"])),
        ("coast + rise=0.98",        lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], rise=0.98, coast_km=r["d_sea"]))),
        ("shelter (low=-0.10, s=1)", lambda r: shelter_gust(r, -0.10, 1.0)),
        ("shelter",                   lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], shelter=0.15))),
        ("coast + shelter",           lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], coast_km=r["d_sea"], shelter=0.15))),
        ("higher rise=1.16 (B114)",  lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], rise=1.16))),
    ]

    b50 = np.array([float(storm.fifty_year_gust(r["x"], r["y"], r["lift"])) for r in rows])
    be50 = np.log(b50 / o50) ** 2
    b10 = storm.gust(b50, 0.9)
    be10 = np.log(b10 / o10) ** 2
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(rows), (2000, len(rows)))
    regs = sorted({r["reg"] for r in rows})
    cst = np.array([r["d_sea"] <= 5 for r in rows])
    inl = np.array([r["d_sea"] > 20 for r in rows])

    print(f"\n=== British build lowland stations ({y0}-{y1}, n={len(rows)}, median spread={np.median([r['sp'] for r in rows]):.4f}, IQR={np.quantile([r['sp'] for r in rows], [0.25, 0.75]).round(4)}) ===")
    mapped = np.array([r["fetch"] is not None for r in rows])
    for label, fn in rules:
        p50 = np.array([fn(r) for r in rows])
        p10 = storm.gust(p50, 0.9)
        l50, l10 = np.log(p50 / o50), np.log(p10 / o10)
        e50, e10 = l50**2, l10**2
        d50 = float(np.sqrt(e50.mean()) - np.sqrt(be50.mean()))
        d10 = float(np.sqrt(e10.mean()) - np.sqrt(be10.mean()))
        boot = np.sqrt(e50[boot_idx].mean(1)) - np.sqrt(be50[boot_idx].mean(1))
        lo, hi = np.quantile(boot, [0.05, 0.95])
        lro = [float(np.sqrt(e50[np.array([r["reg"] != rg for r in rows])].mean()) - np.sqrt(be50[np.array([r["reg"] != rg for r in rows])].mean())) for rg in regs]
        w50 = int((np.abs(p50 / o50 - 1) <= 0.10).sum())
        w10 = int((np.abs(p10 / o10 - 1) <= 0.10).sum())
        both = (np.abs(p50 / o50 - 1) <= 0.10) & (np.abs(p10 / o10 - 1) <= 0.10)
        print(f"  {label:26s}: rms50={np.sqrt(e50.mean()):.3f} (d={d50:+.4f}, CI[{lo:+.4f},{hi:+.4f}], LRO[{min(lro):+.4f},{max(lro):+.4f}]) mean_log={l50.mean():+.3f} mean_relative={(p50/o50-1).mean():+.1%} med={np.median(p50/o50-1):+.1%} <=10%={w50:2d}/{len(rows)} | rms10={np.sqrt(e10.mean()):.3f} (d={d10:+.4f}) <=10%={w10:2d}/{len(rows)} both={both.sum()} | coast_log={l50[cst].mean():+.3f} inland_log={l50[inl].mean():+.3f}")

        print(f"    Worst absolute relative error 50/10: {np.max(np.abs(p50/o50-1)):.1%} {np.max(np.abs(p10/o10-1)):.1%}")
        if label in ("storm bearings", "shelter", "coast + shelter"):
            for r, change50, change10 in zip(rows, np.abs(l50) - np.sqrt(be50), np.abs(l10) - np.sqrt(be10), strict=True):
                print(f"    {r['name']} change in absolute log error 50/10: {change50:+.4f} {change10:+.4f}")
            if all(r["years"] == rows[0]["years"] for r in rows):
                peaks = np.stack([r["peaks"] for r in rows])
                for seed in (42, 43, 44):
                    rms, count = winter_pairs(peaks, b50, p50, seed)
                    print(f"    Shared period bootstrap {seed} delta RMS50 {rms.round(4)}, delta both {count}")
            if mapped.any():
                print(f"    On mapped land ({mapped.sum()} stations): "
                      f"delta RMS50={np.sqrt(e50[mapped].mean()) - np.sqrt(be50[mapped].mean()):+.4f}, "
                      f"delta RMS10={np.sqrt(e10[mapped].mean()) - np.sqrt(be10[mapped].mean()):+.4f}")

    for target in ("LARKHILL", "ESKDALEMUIR", "TIREE"):
        r = next((x for x in rows if target in x["name"]), None)
        if r:
            d50 = float(storm.fifty_year_gust(r["x"], r["y"], r["lift"]))
            d10 = float(storm.gust(d50, 0.9))
            c50 = float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], coast_km=r["d_sea"]))
            c10 = float(storm.gust(c50, 0.9))
            print(f"    {r['name']:14s} (n={r['n']:2d}, dSea={r['d_sea']:2.0f}km): obs50={r['g50']:.1f} def={d50:.1f}({d50/r['g50']-1:+.1%}) cst={c50:.1f}({c50/r['g50']-1:+.1%}) | obs10={r['g10']:.1f} def={d10:.1f}({d10/r['g10']-1:+.1%}) cst={c10:.1f}({c10/r['g10']-1:+.1%})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--common-winters", action="store_true", help="only periods starting in 1999 through 2012")
    a = ap.parse_args()
    stations = fetch_isd(a.cache, common=a.common_winters) if a.fetch or not a.cache.exists() else load_cache(a.cache, common=a.common_winters)
    terr = build_terrain(stations, a.terrain) if a.fetch or not a.terrain.exists() else json.loads(a.terrain.read_text())
    if any("storm_km" not in terr[s["src_id"]] for s in stations):
        raise ValueError("old terrain cache, rebuild with a new --terrain path")
    periods = [(1999, 2012)] if a.common_winters else [(1993, 2024), (2003, 2024)]
    for panel in ("explicit", "measured", "combined"):
        for start, end in periods:
            for annual in (False, True):
                score_period(stations, terr, start, end, panel=panel, annual=annual)


if __name__ == "__main__":
    main()
