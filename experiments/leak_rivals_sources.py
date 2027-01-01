"""Yearly growth of bog moss, and of shrubs and sedges, against yearly warmth; water under moss (leak_rivals.yaml, seventh round). Rows of Britain and Ireland, and of the Netherlands, where a bog is shut to wold, are dropped before any value is used.

uv run python experiments/leak_rivals_sources.py MOSS.csv NPP.db WARMTH.tif     Bengtsson 2020 (Zenodo 4001413), Rodal 2025 (Figshare 29085488), WorldClim 2.1 yearly mean at 10 minutes"""

import csv
import sqlite3
import sys

import numpy as np
import rasterio

TABLE = (("Alberta 1", 54.68, -113.47, 98, 155), ("Alberta 2", 54.68, -113.47, 151, 212), ("Manitoba 1", 49.88, -95.9, 267, 17), ("Manitoba 2", 49.88, -95.9, 308, 55))  # Thormann and Bayley 1997, table II: herbs and shrubs, moss
SHUT = ((49.5, 61, -11, 2), (50.7, 53.7, 3.3, 7.3))  # Britain and Ireland; the Netherlands: south, north, west, east


def shut(lat, lon):
    return any(a < lat < b and c < lon < d for a, b, c, d in SHUT)


def warmth(path, lat, lon):
    with rasterio.open(path) as r:
        v = np.array([x[0] for x in r.sample(list(zip(lon, lat, strict=True)))], float)
    return np.where(v < -100, np.nan, v)


def told(name, t, y):
    on = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t, y, rng = t[on], y[on], np.random.default_rng(1)

    def at5(i):
        b = np.polyfit(t[i], y[i], 1)
        return 100 * b[0] / np.polyval(b, 5)

    many = [j for j in (rng.integers(len(t), size=len(t)) for _ in range(2000)) if len(set(j)) > 3]
    line = np.polyfit(t, y, 1)
    print(f"{name}: {len(t)} sites, {line[1]:.0f} + {line[0]:.1f} T, {at5(np.arange(len(t))):+.1f} % a degree at 5", np.quantile([at5(j) for j in many], (0.05, 0.95)).round(1), f"r2 {np.corrcoef(t, y)[0, 1] ** 2:.2f}, middle {np.median(y):.0f} g")


def moss(path, tif):
    rows = [q for q in csv.DictReader(open(path, encoding="latin1")) if q["Patch_coord_lat"] not in ("", "NA") and not shut(float(q["Patch_coord_lat"]), float(q["Patch_coord_lon"]))]
    get = lambda k: np.array([float(q[k]) if q[k] not in ("", "NA", "NaN") else np.nan for q in rows])  # noqa: E731
    site, kind = (np.array([q[k] for q in rows]) for k in ("Site", "Species"))
    site = np.char.add(np.char.add(np.array([q["Region"] for q in rows]), "|"), site)
    grown = np.nanmean([get("Prod13"), get("Prod14")], 0)
    water = np.nanmean([get(f"HWT_{a}_season_{b}") for a in ("begin", "end") for b in (2013, 2014)], 0)
    t = warmth(tif, get("Patch_coord_lat"), get("Patch_coord_lon"))
    for name, on in (("moss, both kinds", kind != ""), ("S. magellanicum", kind == "S.magellanicum"), ("S. fuscum", kind == "S.fuscum")):
        at, g, w = (np.array([np.nanmedian(v[on & (site == s)]) for s in np.unique(site[on])]) for v in (t, grown, water))
        told(name, at, g)
        print("   water under the moss, cm, growing season, 5, 25, 50, 75, 95 %:", np.nanquantile(w, (0.05, 0.25, 0.5, 0.75, 0.95)).round(0), f"{np.isfinite(w).sum()} sites")


def others(path, tif):
    lon = "longitude * (case when upper(east_west) = 'W' then -1 else 1 end)"
    box = " ".join(f"and not (latitude between {a} and {b} and {lon} between {c} and {d})" for a, b, c, d in SHUT)
    q = f"select site_ID, latitude, {lon}, ANPP_herbs_shrubs, n.non_vascular from site_information join NPP_estimates n using (site_ID) where lower(biome) like '%peat%' {box} and ANPP_herbs_shrubs > 0 and n.non_vascular > 0"
    rows = [*sqlite3.connect(f"file:{path}?mode=ro", uri=True).execute(q), *TABLE]
    t = warmth(tif, [r[1] for r in rows], [r[2] for r in rows])
    place = np.array([f"{r[1]:.1f} {r[2]:.1f}" for r in rows])
    mid = lambda v: np.array([np.median(np.asarray(v, float)[place == p]) for p in np.unique(place)])  # noqa: E731
    told("shrubs and sedges, above ground", mid(t), mid([r[3] for r in rows]))
    told("moss at the same places", mid(t), mid([r[4] for r in rows]))


if __name__ == "__main__":
    moss(sys.argv[1], sys.argv[3])
    others(sys.argv[2], sys.argv[3])
