"""What mapped peat wold misses, by kind of ground and depth, and what three rules would find (peat_missed.yaml). Build squares only, less the Fylde.

uv run python experiments/peat_missed.py STORE     (WOLD_RAW_PATH set; half a minute)"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import bgs625k
from wold.store import fetch, load_manifest

DATA = Path(__file__).parents[1] / "checks/data"
BRITAIN = (0, 0, 660_000, 1_230_000)
FYLDE = np.s_[1230 - 455 : 1230 - 420, 325:355]
KINDS = ["patch", "dry country", "wet lowland", "hill in reach", "other hill"]
COUNTRIES = ["England", "Scotland", "Wales"]
THIN_M, DRAWS = 0.4, 1000


def countries(raw: Raw) -> np.ndarray:
    g = gpd.read_file(f"zip://{raw.find('naturalearth/ne_10m_admin_0_map_units.zip')}").to_crs(27700)
    of = Grid("EPSG:27700", 1000, *BRITAIN)
    out = np.zeros(of.shape, "u1")
    for k, name in enumerate(COUNTRIES, 1):
        out[rasterize(g[g["NAME"] == name].buffer(5000).geometry, of.shape, transform=of.transform) > 0] = k  # its coast is coarse
    for k, name in enumerate(COUNTRIES, 1):
        out[rasterize(g[g["NAME"] == name].geometry, of.shape, transform=of.transform) > 0] = k
    return out


def geology_share(raw: Raw) -> np.ndarray:
    """Share of each square that the 1:625,000 geology has as peat, on the 200 m pixels that a cut reads."""
    s = bgs625k(raw, Grid("EPSG:27700", 200, *BRITAIN))["superficial_class"]
    return (s == PEAT).reshape(1230, 5, 660, 5).mean((1, 3))


def scottish_soils(raw: Raw) -> dict[str, np.ndarray]:
    """Shares of each square's soil in the 1:250,000 soil map of Scotland that are peat, and mineral soil under a peaty top. NaN off the map."""
    p, of = raw.find("hutton/soils250k_v1_4.zip"), Grid("EPSG:27700", 200, *BRITAIN)
    g = gpd.read_file(f"/vsizip/{p.resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp", columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_")])
    is_peat, is_peaty = (lambda i: g[f"MSG13_{i}"].fillna("").str.endswith("peats")), (lambda i: g[f"MSSG13_{i}"].fillna("").str.startswith("Peaty"))
    out = {}
    for name, test in (("peat", is_peat), ("peaty top", is_peaty)):
        v = sum(g[f"PCENT{i}"].astype(float).fillna(0) * test(i) for i in range(1, 9)) / 100
        fine = rasterize(zip(g.geometry, v, strict=True), of.shape, fill=np.nan, transform=of.transform, dtype="float32")
        blocks = fine.reshape(1230, 5, 660, 5).swapaxes(1, 2).reshape(1230, 660, 25)
        n = np.isfinite(blocks).sum(-1)
        out[name] = np.where(n > 12, np.nansum(blocks, -1) / np.maximum(n, 1), np.nan)
    return out


def main(store: str) -> None:
    global PEAT
    raw, m = Raw.default(download=False), load_manifest(store, "open")
    PEAT = m["fields"]["superficial_class"]["enum"].index("peat")
    f = fetch(BRITAIN, "open", store).fields
    d = np.load(DATA / "peat_map.npz")
    spare, slope, high = f["pr"].sum(-1) - f["pet"].sum(-1), f["slope"], f["elevation"]
    on = (d["part"] == 1) & np.isfinite(spare) & np.isfinite(slope)
    on[FYLDE] = False
    peat, named = (d["percent"] >= 50) & on, (np.nan_to_num(f["superficial_class"]) == PEAT) & on
    share, land = geology_share(raw), countries(raw)
    reach = (spare > 1000) & (slope < 12)
    kind = np.select([share >= 0.1, spare <= 0, high < 200, reach], [0, 1, 2, 3], 4)
    missed = peat & ~named
    print(f"{on.sum()} squares, {peat.sum()} mapped peat, {named.sum()} named, found {(peat & named).sum() / peat.sum():.3f}, right {(peat & named).sum() / named.sum():.3f}; missed {missed.sum()}; no country {(on & (land == 0)).sum()}")
    print("\nmissed squares by kind and country, and % of all missed; peat share of a missed square; squares of the kind that are mapped peat")
    for k, name in enumerate(KINDS):
        a = missed & (kind == k)
        print(f"{name:14s}" + "".join(f"{(a & (land == c)).sum():8d}" for c in (1, 2, 3)) + f"{a.sum():8d}{a.sum() / missed.sum():7.1%}{d['percent'][a].mean():7.0f} %{peat[on & (kind == k) & ~named].mean():8.1%}")
    print(f"{'all':14s}" + "".join(f"{(missed & (land == c)).sum():8d}" for c in (1, 2, 3)) + f"{missed.sum():8d}   found " + ", ".join(f"{COUNTRIES[c - 1]} {(peat & named & (land == c)).sum() / (peat & (land == c)).sum():.0%} of {(peat & (land == c)).sum()}" for c in (1, 2, 3)))

    q = np.load(DATA / "peat_depth.npz")
    r, c = 1229 - (q["y"] // 1000).astype(int), (q["x"] // 1000).astype(int)
    for title, use in (("probes on missed squares", missed[r, c]), ("probes on squares found", (peat & named)[r, c]), ("all probes open in both splits", on[r, c]), ("all probes of the probes' build part, map not looked at", np.ones(len(r), bool))):
        use = use & (q["part"] == 1) & np.isfinite(q["depth"])
        print(f"\n{title}: {use.sum()} on {len(set(zip(r[use], c[use], strict=True)))} squares")
        for k, name in [*enumerate(KINDS), (-1, "all")]:
            at = use & ((kind[r, c] == k) | (k < 0))
            if at.sum():
                z, key = q["depth"][at], r[at] * 1000 + c[at]
                _, which, n = np.unique(key, return_inverse=True, return_counts=True)
                w = 1 / n[which]
                o = np.argsort(z)
                print(f"  {name:14s}{at.sum():5d} probes{len(n):4d} squares  middle {z[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)]:.2f} m; none {np.average(z < 0.1, weights=w):.0%}, 0.1 to 0.4 m {np.average((z >= 0.1) & (z < THIN_M), weights=w):.0%}, 0.4 to 1 {np.average((z >= THIN_M) & (z < 1), weights=w):.0%}, over {np.average(z >= 1, weights=w):.0%}")

    soil = scottish_soils(raw)
    known = (land == 2) & np.isfinite(soil["peat"])
    print("\nScotland by its soil map, which the peat map was partly drawn from: mean share of the square that is peat, and peaty top on mineral soil; squares half peat or more")
    for title, group in (("missed", missed), ("found", peat & named), ("not mapped peat", on & ~peat)):
        for k, name in [*enumerate(KINDS), (-1, "all")]:
            a = group & known & ((kind == k) | (k < 0))
            if a.sum() > 20:
                print(f"  {title:16s}{name:14s}{a.sum():6d}   peat {soil['peat'][a].mean():4.0%}  peaty top {soil['peaty top'][a].mean():4.0%}   half peat {(soil['peat'][a] >= 0.5).mean():4.0%}   half either {((soil['peat'] + soil['peaty top'])[a] >= 0.5).mean():4.0%}")
    rows, cols = np.nonzero(on)
    block = np.unique((rows // 50) * 100 + cols // 50, return_inverse=True)[1]
    rng = np.random.default_rng(0)
    draws = rng.multinomial(block.max() + 1, np.full(block.max() + 1, 1 / (block.max() + 1)), DRAWS)
    big = max(range(5), key=lambda k: (missed & (kind == k)).sum())
    print(f"\nrules, beside the geology; the largest piece is {KINDS[big]}")
    rules = {"hill": reach, "patch": share >= 0.25, "both": reach | (share >= 0.25), "Scottish soil map, not a fair score": np.nan_to_num(soil["peat"]) >= 0.5}
    for name, rule in rules.items():
        add = rule & on & ~named
        good, all_ = (np.bincount(block, v[on], block.max() + 1) for v in (add & peat, add))
        low = np.quantile(draws @ good / (draws @ all_), 0.05)
        now = add | named
        print(f"{name:6s} adds {add.sum():6d}, right {(add & peat).sum() / add.sum():.1%} (one in twenty under {low:.1%}); " + ", ".join(f"{COUNTRIES[k - 1]} {(add & peat & (land == k)).sum() / max((add & (land == k)).sum(), 1):.0%} of {(add & (land == k)).sum()}" for k in (1, 2, 3))
              + f"; of the largest piece {(add & missed & (kind == big)).sum() / (missed & (kind == big)).sum():.0%}; all told finds {(now & peat).sum() / peat.sum():.1%}, right {(now & peat).sum() / now.sum():.1%}, land {now.sum() / on.sum():.1%} for {peat.sum() / on.sum():.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
