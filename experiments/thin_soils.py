"""Soil depth by BGS's class of parent material against the building pits' depth to rock (thin_soils.yaml).

uv run python experiments/thin_soils.py STORE LANDIS_FOLDER [DROCK|DSKL]      WOLD_RAW_PATH set; seconds"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from pits_gley import table

from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.ground import BEDROCK, SPMM, SPMM_URL, SUPERFICIAL, _centres
from wold.store import fetch

SAID = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
MOST, THIN, LEAST = 1.0, 0.5, 30  # m counted; m that is thin; pits for a kind of rock to be told
OUT = ("alluvium", "peat", "marine_estuarine", "lacustrine")


def classes() -> np.ndarray:
    """D, m, on the national map; nan where the ground has no class."""
    raw, grid = Raw.default(download=False), Grid("EPSG:27700", 1000.0, *BRITAIN)
    g = gpd.read_file(f"/vsizip/{raw.fetch_url('bgs_spmm', SPMM, SPMM_URL).resolve()}/SoilParentMateriall_V1_portal1km.shp", bbox=grid.bounds, columns=["SOIL_DEPTH"])
    g["d"] = g["SOIL_DEPTH"].map(SAID["D"]).astype(float)
    return _centres(g, grid, ["d"])[0]


def rank(score, yes):
    order = np.argsort(np.argsort(score, kind="stable"), kind="stable") + 1.0
    for v in np.unique(score):  # ties share their middle rank
        order[score == v] = order[score == v].mean()
    return (order[yes].sum() - yes.sum() * (yes.sum() + 1) / 2) / max(yes.sum() * (~yes).sum(), 1)


def main(store, folder, bottom="DROCK"):
    f, d = fetch(BRITAIN, "open", store).fields, classes()
    folder = Path(folder)
    where = {q["NSI_ID"]: q for q in table(folder / "NSIsite.build.jsonl")}
    rows = [(int(s["EASTING"]), int(s["NORTHING"]), float(q[bottom]), float(q["DHOR_CALC"])) for q in table(folder / "NSIfeatures.build.jsonl")
            if (s := where.get(q["NSI_ID"])) and s["EASTING"] and q[bottom] is not None and q["DHOR_CALC"] is not None and str(s["MADEGROUND"] or "").strip().upper() not in ("Y", "YES")]  # fmt: skip
    e, n, rock, end = np.array(rows).T
    r, c = (1229 - n // 1000).astype(int), (e // 1000).astype(int)
    drift, bed = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("superficial_class", "bedrock_class"))
    now = f["soil_depth"][r, c]
    on = np.isfinite(now) & np.isfinite(d[r, c]) & ~np.isin(np.array(SUPERFICIAL)[drift], OUT) & ((rock < 999) | (end > 0))
    print(f"{len(rows):,} building pits, {on.sum():,} judged, {bottom} met in {(rock[on] < 999).mean():.0%}")
    rock, end, now, drift, bed, r, c = (v[on] for v in (rock, end, now, drift, bed, r, c))
    new, met = now * d[r, c] / 1.5, rock < 999
    seen = np.minimum(np.where(met, rock, end) / 100, MOST)
    miss = {k: np.where(met, np.abs(np.minimum(v, MOST) - seen), np.maximum(seen - np.minimum(v, MOST), 0)) for k, v in (("now", now), ("new", new))}
    block, rng = r // 100 * 100 + c // 100, np.random.default_rng(0)
    of = [np.flatnonzero(block == b) for b in np.unique(block)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(1000)]
    bare, rocks = drift == 0, np.array(BEDROCK)[bed]
    kinds = {"all": np.ones(len(met), bool), "no drift": bare, "drift": ~bare, "no drift, neither chalk nor limestone": bare & ~np.isin(rocks, ("chalk", "limestone"))} | {f"no drift, {k}": bare & (rocks == k) for k in BEDROCK} | {f"class {k}": d[r, c] == v for k, v in SAID["D"].items()}
    for k, w in kinds.items():
        if w.sum() >= LEAST:
            falls = np.mean([(miss["now"] - miss["new"])[j][w[j]].mean() > 0 for j in draws if w[j].any()])
            print(f"{k}: {w.sum()} pits, met {met[w].mean():.0%}, middle where met {np.median(rock[w & met]) / 100 if (w & met).any() else np.nan:.2f} m, rule's middle {np.median(now[w]):.2f} now, {np.median(new[w]):.2f} new; miss {miss['now'][w].mean():.3f} now, {miss['new'][w].mean():.3f} new, falls in {falls:.0%} of draws")
    thin = met & (rock <= 100 * THIN)
    a, b = rank(-now, thin), rank(-new, thin)
    print(f"within {THIN} m in {thin.mean():.0%}: rank {a:.3f} now, {b:.3f} new, higher in {np.mean([rank(-new[j], thin[j]) > rank(-now[j], thin[j]) for j in draws[:200]]):.0%} of draws")
    print(f"one depth for all, the best of 0.3 to 1.0 m: miss {min(np.where(met, np.abs(v - seen), np.maximum(seen - v, 0)).mean() for v in np.arange(0.3, 1.01, 0.05)):.3f}")
    land = f["land_fraction"] >= 0.5 if "land_fraction" in f else np.isfinite(f["soil_depth"])
    g = np.where(np.isfinite(d) & (np.nan_to_num(f["superficial_class"]) != SUPERFICIAL.index("peat")), f["soil_depth"] * d / 1.5, f["soil_depth"])
    print(f"Britain's land with under {THIN} m: {np.nanmean(f['soil_depth'][land] < THIN):.1%} now, {np.nanmean(g[land] < THIN):.1%} new")


if __name__ == "__main__":
    main(*sys.argv[1:])
