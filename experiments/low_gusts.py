"""British lowland winter gusts from NOAA ISD WMO SYNOP (90710 911ff) on MIDAS build stations only (experiments/low_gusts.yaml).

uv run python experiments/low_gusts.py --cache OUT.json --terrain TERR.json [--fetch]
Strictly reads stations matched to part == 'build' in checks/data/midas_split.csv; test, sealed, Moor House, Cairn Gorm and Ireland stay shut."""

import argparse
import csv
import gzip
import io
import json
import math
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from hill_pairs import fifty
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from wold.cut import HILL_REACH_M, LIFT_M
from wold.engine import storm
from wold.engine.params import VALUE
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import TERRAIN50, os_square, os_terrain50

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


def _parse_isd_year(args: tuple[str, str, int]) -> tuple[str, int, dict]:
    src_id, isd_id, yr = args
    url = f"https://www.ncei.noaa.gov/pub/data/noaa/{yr}/{isd_id}-{yr}.gz"
    try:
        raw = gzip.decompress(urllib.request.urlopen(url, timeout=25).read()).decode("latin1", "replace")
    except Exception:
        return src_id, yr, {}
    by_win = {}
    for line in raw.splitlines():
        if len(line) < 70:
            continue
        dt = line[15:25]
        mo = int(dt[4:6])
        if mo not in (10, 11, 12, 1, 2, 3):
            continue
        win = int(dt[:4]) - (1 if mo <= 3 else 0)
        d = by_win.setdefault(win, {"hrs": set(), "n911": 0, "n910": 0, "noc1": 0, "nbufr": 0, "g911": [], "g910": [], "goc1": [], "wmax": 0.0})
        d["hrs"].add(dt)
        if "BUFR" in line:
            d["nbufr"] += 1
        w = int(line[65:69]) / 10.0 if (line[65:69] != "9999" and line[69] in "01459") else np.nan
        if np.isfinite(w) and w < 80:
            d["wmax"] = max(d["wmax"], w)
        m = re.search(r"OC1(\d{4})([01459])", line)
        if m and m.group(1) != "9999":
            v = int(m.group(1)) / 10.0
            if 0 < v < 80 and not (np.isfinite(w) and v > 35 and w < 10):
                d["noc1"] += 1
                d["goc1"].append((v, w if np.isfinite(w) else -1.0, dt))
        idx = line.find(" 333 ")
        if idx != -1:
            sec3 = line[idx:]
            s5 = sec3.find(" 555 ")
            if s5 != -1:
                sec3 = sec3[:s5]
            for tag, key, nkey in (("911", "g911", "n911"), ("910", "g910", "n910")):
                for gm in re.finditer(rf" {tag}(\d{{2}})(?: 00(\d{{3}}))?", sec3):
                    val = int(gm.group(2)) if gm.group(1) == "99" and gm.group(2) else int(gm.group(1))
                    if 0 < val < 140:
                        v = val * KNOT
                        if not (np.isfinite(w) and v > 35 and w < 10):
                            d[nkey] += 1
                            d[key].append((v, w if np.isfinite(w) else -1.0, dt))
    compact = {}
    for win, d in by_win.items():
        top = lambda arr: [[round(v, 2), round(w, 2), dt] for v, w, dt in sorted(arr, key=lambda t: -t[0])[:3]]  # noqa: E731
        compact[win] = {"n_hrs": len(d["hrs"]), "n911": d["n911"], "n910": d["n910"], "noc1": d["noc1"], "nbufr": d["nbufr"],
                        "wmax": round(d["wmax"], 2), "top911": top(d["g911"]), "top910": top(d["g910"]), "topoc1": top(d["goc1"])}
    return src_id, yr, compact


def fetch_isd(out_path: Path) -> list[dict]:
    stations = select_build_stations()
    tasks = [(s["src_id"], s["isd_id"], yr) for s in stations for yr in range(1992, 2026)]
    merged = {s["src_id"]: {} for s in stations}
    with ThreadPoolExecutor(24) as ex:
        for src_id, _, comp in ex.map(_parse_isd_year, tasks):
            for win, d in comp.items():
                cur = merged[src_id].setdefault(win, {"n_hrs": 0, "n911": 0, "n910": 0, "noc1": 0, "nbufr": 0, "wmax": 0.0, "top911": [], "top910": [], "topoc1": []})
                for k in ("n_hrs", "n911", "n910", "noc1", "nbufr"):
                    cur[k] += d[k]
                cur["wmax"] = max(cur["wmax"], d["wmax"])
                for k in ("top911", "top910", "topoc1"):
                    cur[k] = sorted(cur[k] + d[k], key=lambda t: -t[0])[:3]
    for s in stations:
        s["isd"] = {str(k): v for k, v in sorted(merged[s["src_id"]].items())}
    out_path.write_text(json.dumps(stations, indent=1))
    return stations


def build_terrain(stations: list[dict], out_path: Path) -> dict:
    raw = Raw.default(download=False)
    xmin, ymin, xmax, ymax = -50_000, -50_000, 700_000, 1_300_000
    ny, nx = (ymax - ymin) // 1000, (xmax - xmin) // 1000
    land = np.zeros((ny, nx), dtype=bool)
    with zipfile.ZipFile(raw.get("os_terrain50", TERRAIN50)) as outer:
        for name in outer.namelist():
            if not name.endswith(".zip"):
                continue
            e, n = os_square(name.rsplit("/", 1)[-1][:4])
            if not (xmin <= e < xmax and ymin <= n < ymax):
                continue
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                asc = next((m for m in inner.namelist() if m.endswith(".asc")), None)
                if not asc:
                    continue
                txt = inner.read(asc).decode("ascii").splitlines()
                has_nd = txt[5].lower().startswith("nodata")
                arr = np.loadtxt(txt[6 if has_nd else 5 :], dtype=np.float32)
                valid = (arr != float(txt[5].split()[1])) & (arr > 0.0) if has_nd else arr > 0.0
                land[(ymax - (n + 10_000)) // 1000 : (ymax - n) // 1000, (e - xmin) // 1000 : (e + 10_000 - xmin) // 1000] = valid.reshape(10, 20, 10, 20).any(axis=(1, 3))
    d_sea = distance_transform_edt(land)
    out = {}
    for s in stations:
        x, y, h = s["x"], s["y"], s["height_m"]
        a, b = math.floor(x / LIFT_M) * LIFT_M, math.floor(y / LIFT_M) * LIFT_M
        pad = HILL_REACH_M + 2 * LIFT_M
        z = np.nan_to_num(os_terrain50(raw, Grid("EPSG:27700", LIFT_M, a - pad, b - pad, a + pad + LIFT_M, b + pad + LIFT_M)))
        up, m = storm.lift(z, LIFT_M), z.shape[0] // 2
        _, lift_near, z_near = min((abs(z[r, c] - h), float(up[r, c]), float(z[r, c])) for r in range(m - 1, m + 2) for c in range(m - 1, m + 2))
        out[s["src_id"]] = {"lift_near": round(lift_near, 4), "z_near": round(z_near, 1),
                            "d_sea_iso_km": round(float(d_sea[int((ymax - y) // 1000), int((x - xmin) // 1000)]), 1), "v_map": round(float(storm.region(x, y)), 3)}
    out_path.write_text(json.dumps(out, indent=1))
    return out


def qc_911(d: dict) -> float:
    """Quality-control an un-QC'd raw SYNOP 911ff winter record using internal gust/mean and top-2 checks only."""
    valid = [t for t in d["top911"] if t[0] <= 58.0 and not (t[1] >= 0 and t[0] > 35.0 and t[0] > 2.5 * max(t[1], 0.1))]
    if not valid:
        return np.nan
    if len(valid) >= 2 and valid[0][0] > 40.0 and valid[0][0] - valid[1][0] > 12.0:
        return float(valid[1][0])
    return float(valid[0][0])


def score_period(stations: list[dict], terr: dict, y0: int, y1: int, min_winters: int = 14) -> None:
    rows = []
    for s in stations:
        t = terr[s["src_id"]]
        vals = {}
        for wk, d in s["isd"].items():
            w = int(wk)
            if y0 <= w <= y1 and d["n_hrs"] >= 3500 and d["n911"] >= 150 and d["nbufr"] <= 300:
                g = qc_911(d)
                if np.isfinite(g):
                    vals[w] = g
        if len(vals) < min_winters:
            continue
        arr = np.array([vals[w] for w in sorted(vals)])
        g50, sp = fifty(arr)
        g10 = g50 * (1 + sp * (Y10 - Y50))
        rows.append({
            "name": s["name"], "n": len(vals), "x": s["x"], "y": s["y"], "z": s["height_m"],
            "lift": t["lift_near"], "d_sea": t["d_sea_iso_km"], "g10": float(g10), "g50": float(g50), "sp": float(sp),
            "reg": int(s["y"] // 200_000),
        })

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
        ("coast + rise=0.98",        lambda r: float(storm.fifty_year_gust(r["x"], r["y"], r["lift"], rise=0.98, coast_km=r["d_sea"]))),
        ("shelter (low=-0.10, s=1)", lambda r: shelter_gust(r, -0.10, 1.0)),
        ("shelter (low=-0.15, s=2)", lambda r: shelter_gust(r, -0.15, 2.0)),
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
        w50 = int((np.abs(p50 / o50 - 1) < 0.10).sum())
        w10 = int((np.abs(p10 / o10 - 1) < 0.10).sum())
        print(f"  {label:26s}: rms50={np.sqrt(e50.mean()):.3f} (d={d50:+.4f}, CI[{lo:+.4f},{hi:+.4f}], LRO[{min(lro):+.4f},{max(lro):+.4f}]) mean={l50.mean():+.3f} med={np.median(p50/o50-1):+.1%} <=10%={w50:2d}/{len(rows)} | rms10={np.sqrt(e10.mean()):.3f} (d={d10:+.4f}) <=10%={w10:2d}/{len(rows)} | cst={l50[cst].mean():+.3f} inl={l50[inl].mean():+.3f}")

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
    a = ap.parse_args()
    stations = fetch_isd(a.cache) if a.fetch or not a.cache.exists() else json.loads(a.cache.read_text())
    terr = build_terrain(stations, a.terrain) if a.fetch or not a.terrain.exists() else json.loads(a.terrain.read_text())
    score_period(stations, terr, 1993, 2024)
    score_period(stations, terr, 2003, 2024)


if __name__ == "__main__":
    main()
