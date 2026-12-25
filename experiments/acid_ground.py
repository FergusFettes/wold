"""Measured topsoil pH of unfarmed ground against wold's score by rock and its chemistry (acid_ground.yaml).

uv run python experiments/acid_ground.py STORE LANDIS_FOLDER     (building half; a minute)"""

import sys
from pathlib import Path

import numpy as np
from acidity import CARBONATE, COVERS, drainage, largest
from pits_gley import ahead, table

from wold.engine.chemistry import Chemistry
from wold.engine.params import CHEM
from wold.engine.site import read_cells
from wold.history.guard import BRITAIN
from wold.store import fetch, load_manifest

WILD = ("deciduous", "coniferous", "scrub", "lowland heath", "upland heath", "rough grazing", "upland grass", "bog")
FIELDS = ("arable", "ley grassland", "permanent grassland", "horticultural crops", "orchard")
LIMITS, YEARS, FEW = (4.0, 4.5, 5.0, 5.5), 5000, 8


def kinds(cover, rock) -> np.ndarray:
    """Kinds of ground, by cover and, where there is none, by rock."""
    cover, rock = np.asarray(cover).astype(str), np.asarray(rock).astype(str)
    out = np.where(cover == "none_mapped", rock, cover).astype("U40")
    for name, parts in {"sand": ("glaciofluvial_sand_gravel", "blown_sand", "river_terrace", "unconsolidated_tertiary"), "granite and gneiss": ("felsic_igneous", "gneiss_migmatite", "metamorphic_psammite_quartzite"),
                        "sandstone": ("sandstone", "conglomerate_breccia"), "clay rocks": ("mudstone_shale", "siltstone_heterolithic", "coal_bearing", "evaporite_bearing"), "schist": ("metamorphic_pelite_schist",),
                        "chalk and limestone": ("chalk", "limestone")}.items():
        out[np.isin(out, parts)] = name
    return out


def fit(ph, kind, rain):
    """A number for each kind, drawn to the mean of all, and a slope on the log of spare rain; as a function of kind and rain."""
    x, level, slope = np.log(np.maximum(rain, 50)), {}, 0.0
    mid, mean = x.mean(), ph.mean()
    for _ in range(20):
        left = ph - slope * (x - mid)
        level = {n: (left[kind == n].sum() + FEW * mean) / ((kind == n).sum() + FEW) for n in np.unique(kind)}
        off = ph - np.array([level[n] for n in kind])
        slope = (off * (x - mid)).sum() / ((x - mid) ** 2).sum()
    return (lambda k, r: np.array([level.get(n, mean) for n in k]) + slope * (np.log(np.maximum(r, 50)) - mid)), level, slope


def main(store: str, folder: str) -> None:
    folder = Path(folder)
    f, m = fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    names = {k: np.array(m["fields"][k]["enum"]) for k in ("bedrock_class", "superficial_class")}
    named = {k: np.where(np.isfinite(f[k]), v[np.nan_to_num(f[k]).astype(int)], "") for k, v in names.items()}
    kind = kinds(named["superficial_class"], named["bedrock_class"])
    site = {r["NSI_ID"]: r for r in table(folder / "NSIsite.build.jsonl")}
    rows = [(r, site[r["NSI_ID"]]) for r in table(folder / "NSItopsoil1.build.jsonl") if r["NSI_ID"] in site and r["PH"]]
    at = np.array([(1229 - int(s["NORTHING"] // 1000), int(s["EASTING"] // 1000)) for _, s in rows])
    ok = np.isfinite(f["base_status"][at[:, 0], at[:, 1]]) & np.isfinite(f["pr"][at[:, 0], at[:, 1]]).all(1) & (np.nansum(f["site_fraction[class]"][at[:, 0], at[:, 1]][:, 1:], 1) > 0.2)
    ok &= np.array([str(s["SUBGROUP"]).split(".")[0] != "10" for _, s in rows])
    at, rows = at[ok], [r for r, k in zip(rows, ok, strict=True) if k]
    r, c = at.T
    ph, use = np.array([float(a["PH"]) for a, _ in rows]), np.array([s["LANDUSE"] for _, s in rows])
    wild, field = np.isin(use, WILD), np.isin(use, FIELDS)
    k, base = kind[r, c], f["base_status"][r, c]
    spare = (f["pr"] - f["pet"]).sum(-1)[r, c]
    score = CHEM["ph_at_0"][0] + (CHEM["ph_at_1"][0] - CHEM["ph_at_0"][0]) * base

    i = np.flatnonzero(wild)
    p, g = read_cells(store, BRITAIN, r[i], c[i])
    drain = drainage(p, g)[0]
    p, big = largest(p)
    lime = np.array([CARBONATE.get(b, CARBONATE.get(a, 0.0)) for a, b in zip(g["rock"], g["cover"], strict=True)]) / 100
    chem = Chemistry(p, list(g["rock"]), list(g["cover"]), g["tas"].mean(-1), np.array([COVERS["pedunculate oak"]]), np.repeat(lime[:, None], 2, 1))
    for _ in range(YEARS):
        chem.year(g["pr"].sum(-1)[None] / 1000, drain[None])
    made = np.full(len(ph), np.nan)
    made[i] = chem.measured()[0, np.arange(len(i)), big, 0]

    print(f"{len(ph)} pits not on peat: {wild.sum()} unfarmed, {field.sum()} fields. Unfarmed pH {np.percentile(ph[wild], [10, 25, 50, 75, 90]).round(1)}, fields {np.percentile(ph[field], [10, 25, 50, 75, 90]).round(1)}")
    for name, v in {"score": score, "chemistry": made}.items():
        q = wild & np.isfinite(v)
        acid = ph[q] < 4.5
        print(f"{name}: middle miss {np.median(np.abs(v - ph)[q]):.2f} pH, bias {np.median((v - ph)[q]):+.2f}; one number for all misses {np.median(np.abs(ph[q] - np.median(ph[q]))):.2f}. Rank of pits under 4.5: {ahead(-v[q], acid):.2f}, by spare rain {ahead(spare[q], acid):.2f}, by height {ahead(f['elevation'][r, c][q], acid):.2f}")
    new, block = np.full(len(ph), np.nan), r // 100 * 100 + c // 100
    for b in np.unique(block[wild]):
        q = wild & (block != b)
        new[wild & (block == b)] = fit(ph[q], k[q], spare[q])[0](k[wild & (block == b)], spare[wild & (block == b)])
    how, level, slope = fit(ph[wild], k[wild], spare[wild])
    acid, gap = ph[wild] < 4.5, (new - ph)[wild]
    rng, of = np.random.default_rng(0), [np.flatnonzero(block[wild] == b) for b in np.unique(block[wild])]
    again = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(300)]
    print(f"\nby kind and rain, each 100 km square foretold from the others: middle miss {np.median(np.abs(gap)):.2f}, bias {np.median(gap):+.2f}, rank {ahead(-new[wild], acid):.3f} "
          f"{np.quantile([ahead(-new[wild][j], acid[j]) for j in again], [0.05, 0.95]).round(2)}, rain alone {ahead(spare[wild], acid):.3f}; slope {slope:+.2f} pH for each e-fold of rain")
    print("  level at the middle rain, and bias: " + "; ".join(f"{n} {v:.2f} {np.median(gap[k[wild] == n]):+.2f} ({(k[wild] == n).sum()})" for n, v in level.items()))
    land0 = np.nan_to_num(f["land_fraction"]) * np.isfinite(f["base_status"])
    on = np.nonzero(land0 > 0)
    whole = how(kind[on], (f["pr"] - f["pet"]).sum(-1)[on])
    print("  Britain under " + ", ".join(f"{x} {(land0[on] * ((whole < x) | (kind[on] == 'peat'))).sum() / land0.sum():.2f}" for x in LIMITS))
    print("\nby use, middle pH, quarters, share under " + ", ".join(map(str, LIMITS)) + "; the score less it")
    for u in WILD:
        q = use == u
        print(f"  {u:14s} {q.sum():3d} pits: {np.median(ph[q]):.1f} ({np.percentile(ph[q], 25):.1f} to {np.percentile(ph[q], 75):.1f}), " + ", ".join(f"{(ph[q] < x).mean():.2f}" for x in LIMITS) + f"; {np.median((score - ph)[q]):+.2f}")
    q = use == "deciduous"
    for n in np.unique(k[q]):
        if (q & (k == n)).sum() >= FEW:
            print(f"    deciduous on {n}: {(q & (k == n)).sum()} pits, {np.median(ph[q & (k == n)]):.1f}, score {np.median(score[q & (k == n)]):.1f}, under 5.0 {(ph[q & (k == n)] < 5).mean():.2f}")
    print("\nkind of ground: unfarmed pits, middle pH, quarters; score, chemistry; pH in fields; share of unfarmed (all) pits under " + ", ".join(map(str, LIMITS)))
    land = np.nan_to_num(f["land_fraction"]) * np.isfinite(f["base_status"])
    for n in sorted(np.unique(k), key=lambda n: -land[kind == n].sum()):
        q, a = wild & (k == n), k == n
        if q.sum() >= FEW:
            print(f"  {n:22s} {land[kind == n].sum() / land.sum():5.1%} of Britain, {q.sum():3d} pits: {np.median(ph[q]):.1f} ({np.percentile(ph[q], 25):.1f} to {np.percentile(ph[q], 75):.1f}); {np.median(score[q]):.1f}, {np.nanmedian(made[q]):.1f}; {np.median(ph[field & a]) if (field & a).any() else np.nan:.1f}; "
                  + ", ".join(f"{(ph[q] < x).mean():.2f} ({(ph[a] < x).mean():.2f})" for x in LIMITS))
    print("\nshare of Britain's land under each limit, peat (its pH taken as under them all) and the rest: most, by unfarmed pits; least, by all pits; by the score")
    peat = kind == "peat"
    for x in LIMITS:
        most, least, both = 0.0, 0.0, 0.0
        for n in np.unique(kind[land > 0]):
            w, q, a = land[kind == n].sum() / land.sum(), wild & (k == n), k == n
            if n == "peat":
                both += w
                continue
            most += w * ((ph[q] < x).sum() + FEW * (ph[wild] < x).mean()) / (q.sum() + FEW)
            least += w * ((ph[a] < x).sum() + FEW * (ph < x).mean()) / (a.sum() + FEW)
        called = CHEM["ph_at_0"][0] + (CHEM["ph_at_1"][0] - CHEM["ph_at_0"][0]) * np.nan_to_num(f["base_status"])
        print(f"  pH {x}: {both + most:.2f}, {both + least:.2f}, {(land * ((called < x) | peat)).sum() / land.sum():.2f}; peat alone {both:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
