"""Which squares would be tight at measured flows, by rock unit and drift (tight_ground.yaml). Never opens a map of peat.

uv run python experiments/tight_ground.py BLIND.npz BEDROCK.geojson     wold-engine's blind squares, BGS 625k bedrock; under a minute"""

import re
import sys

import geopandas as gpd
import numpy as np

WET_M = 10.0  # prior: metres of drift that carry water
# m2 a day, medians from ~/orchestrator/tree-lib/reports/library/ground-flow-1.md. First match on "unit | rock" wins; what matches none keeps wold's own.
ROCK = [
    ("Permo-Triassic sandstone", r"^(TRIASSIC|PERMIAN|PERMO).*\| SANDSTONE", 206.0),  # Allen et al. 1997
    ("Mercia Mudstone", r"^TRIASSIC.*\| MUDSTONE", 17.5),  # Jones et al. 2000
    ("Millstone Grit", r"^MILLSTONE GRIT", 26.0),  # the same
    ("Old Red, Scotland", r"^(ARBUTHNOTT|STRATHMORE|STRATHEDEN|INVERCLYDE|MIDDLE OLD RED|UPPER OLD RED|RESTON|LANARK)", 61.0),  # Graham et al. 2009
    ("Old Red, Wales and borders", r"^(OLD RED|LOWER OLD RED|PRIDOLI|LOWER DEVONIAN|RED BAY|UPPER DEVONIAN)", 14.3),  # Jones et al. 2000
    ("Torridonian", r"^(TORRIDON|STOER|SLEAT)", 16.0),  # three tests, OR/15/028
    ("older hard rock", r"(\| WACKE|^(HAWICK|GALA|LLANDOVERY|ASHGILL|WENLOCK|LUDLOW|CARADOC|TREMADOC|ARENIG|LLANVIRN|CAMBRIAN))", 18.7),  # 13 records, Jones et al. 2000
]
CLASS = {"felsic_igneous": 4.4, "mafic_igneous": 4.4, "volcaniclastic": 4.4, "gneiss_migmatite": 0.2, "metamorphic_psammite_quartzite": 0.2, "metamorphic_pelite_schist": 1.4}
DRIFT = {"till": 0.027, "glaciofluvial_sand_gravel": 2.5, "raised_beach_marine_terrace": 1.7, "blown_sand": 8.6}  # m a day, MacDonald et al. 2012


def main(blind: str, bedrock: str) -> None:
    z = np.load(blind)
    need, now = z["needed_m2_day"], z["given_m2_day"]
    drift, rock = z["superficial_names"][z["superficial_class"]], z["bedrock_names"][z["bedrock_class"]]
    g = gpd.read_file(bedrock, columns=["lex_d", "rcs_d"]).to_crs("EPSG:27700")
    at = gpd.GeoDataFrame({"i": np.arange(len(need))}, geometry=gpd.points_from_xy(z["col"] * 1000 + 500, 1_230_000 - z["row"] * 1000 - 500), crs=g.crs)
    j = gpd.sjoin(at, g, how="left", predicate="within").drop_duplicates("i").sort_values("i")
    unit = [f"{a} | {b}" for a, b in zip(j["lex_d"].fillna(""), j["rcs_d"].fillna(""), strict=True)]
    kind = np.array([next((n for n, r, _ in ROCK if re.search(r, u)), c) for u, c in zip(unit, rock, strict=True)])
    flow = {n: v for n, _, v in ROCK} | CLASS
    bare = np.array([20.0 if c in ("sandstone", "conglomerate_breccia", "unconsolidated_tertiary") else 100.0 if c in ("chalk", "limestone") else 5.0 for c in rock])
    below = np.array([flow.get(k, b) for k, b in zip(kind, bare, strict=True)])
    clay = np.array([u.startswith("THAMES GROUP") for u in unit])
    below = np.where(clay, 5.0, below)
    kind = np.where(clay, "London Clay and kin", kind)
    k = np.array([DRIFT.get(d, np.nan) for d in drift])
    spare = z["spare_mm"] / 365.25 / 1000
    none = drift == "none_mapped"
    cover = np.where(none, below, np.where(np.isfinite(k), k * WET_M, now))
    # Drift that lets the spare rain down hands it to the rock, so both carry it.
    both = np.where(none | ~np.isfinite(k), cover, np.where(k > spare, k * WET_M + below, k * WET_M))
    arms = {"now": now, "measured, cover alone": cover, "measured, cover and rock below": both}
    print("share tight".ljust(34), "    n", *[f"{a:>32}" for a in arms])
    rows = [("all squares", np.ones(len(need), bool))] + [(d, drift == d) for d in DRIFT] + [(f"bare {n}", none & (kind == n)) for n in np.unique(kind)]
    for n, m in rows:
        if m.sum() >= 15:
            print(f"{n:34}{m.sum():6d}", *[f"{100 * np.mean(t[m] < need[m]):32.0f}" for t in arms.values()])


main(*sys.argv[1:])
