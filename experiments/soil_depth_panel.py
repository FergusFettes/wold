"""Compare slope-only and BGS SPMM mapped soil depth on build borings, NSI build pits, WoSIS build profiles, and 141 build basins.

OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run python experiments/soil_depth_panel.py STORE LANDIS_FOLDER LEAK_FLOWS RIVER_LINES [DRAWS]
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from pits_gley import table
from pyproj import Transformer
from storage_panel import PROFILE, ground, run
from storage_panel import sample as basins
from thin_borings import bottoms
from thin_soils import OUT, rank

from wold.engine.params import DEEP, THIN, THIN_ROCKS, VALUE
from wold.engine.site import _places
from wold.engine.storage import available_water
from wold.store import fetch, load_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
from c4_1_depth_class import SHALLOW_M, soil_class  # noqa: E402

DRAWS_BOOT = 1000
BRITAIN_ROWS, BRITAIN_COLUMNS = 1230, 660


def compact(store, keys, *, evaporation="warmth"):
    """Copy selected cells out of each fetched strip so memory stays small."""
    return [(s, key, m, {k: np.copy(v) for k, v in fields.items()})
            for s, key, m, fields in ground(store, keys, evaporation=evaporation)]


def national_share(store):
    """Share of Britain's land scaled by thin=True vs depth_rule='mapped'."""
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    m = load_manifest(store, "open")
    dc = np.array(m["fields"]["depth_class"]["enum"])[np.nan_to_num(f["depth_class"]).astype(int)]
    cov = np.array(m["fields"]["superficial_class"]["enum"])[np.nan_to_num(f["superficial_class"]).astype(int)]
    rock = np.array(m["fields"]["bedrock_class"]["enum"])[np.nan_to_num(f["bedrock_class"]).astype(int)]
    land = f["land_fraction"] >= 0.5
    shallower = np.isin(dc, [k for k, v in THIN.items() if v < 1.5])
    mineral = cov != "peat"
    bare_cl = (cov == "none_mapped") & np.isin(rock, THIN_ROCKS)
    print(f"Britain land cells: {int(land.sum()):,}; scaled by chalk/limestone: {(land & bare_cl & shallower).mean() / land.mean():.3%}; scaled by mapped: {(land & mineral & shallower).mean() / land.mean():.3%}")
    return f, m


def auger_depth(f, m, folder: Path):
    """Score slope, chalk_limestone and mapped soil depth on build LandIS auger borings."""
    dc_enum = np.array(m["fields"]["depth_class"]["enum"])
    cov_enum = np.array(m["fields"]["superficial_class"]["enum"])
    rock_enum = np.array(m["fields"]["bedrock_class"]["enum"])
    dc = dc_enum[np.nan_to_num(f["depth_class"]).astype(int)]
    cov = cov_enum[np.nan_to_num(f["superficial_class"]).astype(int)]
    rock = rock_enum[np.nan_to_num(f["bedrock_class"]).astype(int)]
    low = bottoms(folder / "AUGERprofile.build.jsonl")
    rows = []
    for q in table(folder / "AUGERsite.build.jsonl"):
        if not q["EASTING"] or low.get(q["AUGERID"], 0) <= 0:
            continue
        c, r = int(q["EASTING"]) // 1000, 1229 - int(q["NORTHING"]) // 1000
        if not (0 <= c < BRITAIN_COLUMNS and 0 <= r < BRITAIN_ROWS):
            continue
        sg = str(q.get("SUBGROUP") or "").strip().split(".")[0]
        if sg in ("", "10") or cov[r, c] in OUT:
            continue
        now = float(f["soil_depth"][r, c])
        if not np.isfinite(now) or dc[r, c] == "unknown":
            continue
        rows.append((r, c, min(low[q["AUGERID"]] / 100.0, 1.0), sg == "3", now, dc[r, c], cov[r, c] == "none_mapped", rock[r, c]))
    r, c = (np.array([x[i] for x in rows]) for i in (0, 1))
    seen, grp3, now = (np.array([x[i] for x in rows]) for i in (2, 3, 4))
    d_cls, is_bare, r_cls = (np.array([x[i] for x in rows]) for i in (5, 6, 7))
    scale = np.array([THIN.get(k, 1.5) / 1.5 for k in d_cls])
    preds = {
        "slope": now,
        "chalk_limestone": np.where(is_bare & np.isin(r_cls, THIN_ROCKS), now * scale, now),
        "mapped": now * scale,
    }
    _, small, many = np.unique(r // 20 * 1000 + c // 20, return_inverse=True, return_counts=True)
    w = 1.0 / many[small]
    block = np.unique(r // 100 * 100 + c // 100, return_inverse=True)[1]
    rng, blocks = np.random.default_rng(0), int(block.max()) + 1
    draws = [np.bincount(rng.integers(blocks, size=blocks), minlength=blocks)[block] * w for _ in range(DRAWS_BOOT)]
    print(f"\n=== AUGER BUILD DEPTH ({len(rows):,} borings, {len(many)} 20km sq, {blocks} 100km blocks) ===")
    subsets = {
        "all": np.ones(len(rows), bool),
        "bare_chalk": is_bare & (r_cls == "chalk"),
        "bare_limestone": is_bare & (r_cls == "limestone"),
        "other_bare": is_bare & ~np.isin(r_cls, THIN_ROCKS),
        "bare_coal": is_bare & (r_cls == "coal_bearing"),
        "on_drift": ~is_bare,
    }
    m0 = np.abs(np.minimum(now, 1.0) - seen)
    for sk, sm in subsets.items():
        one = min((np.abs(v - seen[sm]) * w[sm]).sum() / w[sm].sum() for v in np.arange(0.3, 1.01, 0.05))
        line = [f"{sk} (n={int(sm.sum())}, one={one:.3f})"]
        for name, pred in preds.items():
            miss = np.abs(np.minimum(pred, 1.0) - seen)
            val = (miss[sm] * w[sm]).sum() / w[sm].sum()
            if name == "slope":
                line.append(f"slope={val:.3f}")
            else:
                fall = np.array([((m0 - miss)[sm] * a[sm]).sum() / a[sm].sum() for a in draws if a[sm].sum() > 0])
                line.append(f"{name}={val:.3f} (win {(fall > 0).mean():.1%})")
        print("  " + " | ".join(line))
    # Weighted lithomorphic (major group 3) rank AUC
    for subname, mask in (("all_mineral", np.ones(len(rows), bool)), ("bare", is_bare)):
        idx = np.flatnonzero(mask)
        ranks = []
        for a in draws[:200]:
            if a[idx].sum() == 0:
                continue
            pick = idx[rng.choice(len(idx), 4000, p=a[idx] / a[idx].sum())]
            ranks.append([rank(-preds[k][pick], grp3[pick]) for k in ("slope", "chalk_limestone", "mapped")])
        ranks = np.array(ranks)
        print(f"  group3 rank ({subname}): slope={ranks[:, 0].mean():.3f}, chalk_limestone={ranks[:, 1].mean():.3f}, mapped={ranks[:, 2].mean():.3f}, mapped>slope={(ranks[:, 2] > ranks[:, 0]).mean():.1%}")


def nsi_available_water(store, f, m, folder: Path):
    """Compare rooted AWC against NSI build AP_WHEAT (1.2 m) and AP_POTATOS (0.7 m)."""
    dry = [not c["treeless"] for c in m["classes"]]
    cov_enum = m["fields"]["superficial_class"]["enum"]
    sites = {q["NSI_ID"]: q for q in table(folder / "NSIsite.build.jsonl")}
    pts = []
    for q in table(folder / "NSIfeatures.build.jsonl"):
        s = sites.get(q["NSI_ID"])
        if not s or not s["EASTING"] or str(s["MADEGROUND"] or "").strip().upper() in ("Y", "YES"):
            continue
        r, c = 1229 - int(s["NORTHING"]) // 1000, int(s["EASTING"]) // 1000
        if not (0 <= r < BRITAIN_ROWS and 0 <= c < BRITAIN_COLUMNS):
            continue
        if cov_enum[int(np.nan_to_num(f["superficial_class"][r, c]))] == "peat":
            continue
        if f["site_fraction[class]"][r, c, dry].sum() <= 0:
            continue
        w, p_ = q.get("AP_WHEAT"), q.get("AP_POTATOS")
        if w is not None and 0 < w < 900 and p_ is not None and 0 < p_ < 900:
            pts.append((r, c, float(w), float(p_)))
    uniq = sorted({r * BRITAIN_COLUMNS + c for r, c, _, _ in pts})
    rows = [(store, str(k), m, {name: f[name][k // BRITAIN_COLUMNS, k % BRITAIN_COLUMNS] for name in f}) for k in uniq]
    lut = {k: i for i, k in enumerate(uniq)}
    p_slope, _ = _places(rows, "named", "mapped", "slope")
    p_mapped, _ = _places(rows, "named", "mapped", "mapped")
    idx = np.array([lut[r * BRITAIN_COLUMNS + c] for r, c, _, _ in pts])
    apw, app = np.array([x[2] for x in pts]), np.array([x[3] for x in pts])
    block = np.array([r // 20 * 100 + c // 20 for r, c, _, _ in pts])
    uniq_b = np.unique(block)
    of = [np.flatnonzero(block == b) for b in uniq_b]
    rng = np.random.default_rng(0)
    bdraws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS_BOOT)]

    def cell_awc(p, cap_m, struct):
        d = np.minimum(p.soil_depth, cap_m)
        if struct is None:
            cap = VALUE["awc_mm_m"] * d
        else:
            cap = np.zeros_like(d)
            for tex in np.unique(p.texture):
                use = p.texture == tex
                cap[use] = sum(available_water(tex, d[use], struct))
        return (cap * p.area).sum(-1)

    print(f"\n=== NSI BUILD PITS AWC (n={len(pts)}, {len(uniq_b)} 20km sq) ===")
    for label, obs, cap_m in (("AP_WHEAT (1.2 m)", apw, 1.2), ("AP_POTATOS (0.7 m)", app, 0.7)):
        const_mae = np.mean(np.abs(obs - np.median(obs)))
        print(f"  {label}: median={np.median(obs):.1f} mm, constant-median MAE={const_mae:.1f} mm")
        vals = {}
        for dname, pl in (("slope", p_slope), ("mapped", p_mapped)):
            for struct in (None, PROFILE.awc_structure):
                pred = cell_awc(pl, cap_m, struct)[idx]
                vals[(dname, struct)] = np.abs(pred - obs)
                mae = float(np.mean(vals[(dname, struct)]))
                med_ae = float(np.median(vals[(dname, struct)]))
                bias = float(np.mean(pred - obs))
                corr = float(np.corrcoef(pred, obs)[0, 1])
                extra = ""
                if dname == "mapped":
                    diff = vals[("slope", struct)] - vals[("mapped", struct)]
                    win = np.mean([diff[j].mean() > 0 for j in bdraws])
                    extra = f" | dMAE={-diff.mean():+.1f} (better in {win:.1%} of 20km draws)"
                print(f"    {dname:6s} {str(struct):8s}: MAE={mae:5.1f} MedAE={med_ae:5.1f} bias={bias:+6.1f} r={corr:+.3f}{extra}")


def wosis_build_41(store, f, m):
    """Check 4.1 depth classes on public CC-BY WoSIS build profiles only."""
    data = Path(__file__).resolve().parents[1] / "checks/data"
    part = {r["site_id"]: r["part"] for r in csv.DictReader(open(data / "wosis_gb_split.csv"))}
    rows_raw = [r for r in csv.DictReader(open(data / "wosis_gb_profiles.csv")) if part.get(r["site_id"]) == "build"]
    to_gb = Transformer.from_crs(4326, 27700, always_xy=True)
    dry = [not c["treeless"] for c in m["classes"]]
    pts, seen = [], []
    for rrow in rows_raw:
        sc = soil_class(rrow)
        if sc is None:
            continue
        x, y = to_gb.transform(float(rrow["longitude"]), float(rrow["latitude"]))
        r, c = 1229 - int(y // 1000), int(x // 1000)
        if 0 <= r < BRITAIN_ROWS and 0 <= c < BRITAIN_COLUMNS and f["site_fraction[class]"][r, c, dry].sum() > 0:
            pts.append((r, c))
            seen.append(sc)
    seen = np.array(seen)
    rows = [(store, f"{r}_{c}", m, {k: f[k][r, c] for k in f}) for r, c in pts]
    print(f"\n=== WOSIS PUBLIC BUILD 4.1 (n={len(seen)}) ===")
    for rule in ("slope", "mapped"):
        pl, gf = _places(rows, "named", "mapped", rule)
        depth = (pl.soil_depth * pl.area).sum(-1)
        pred = np.where(gf["cover"] == "peat", "peat", np.where(depth < SHALLOW_M, "shallow", "deep"))
        rec = {k: float((pred[seen == k] == k).mean()) for k in ("shallow", "gleyed", "peat", "deep")}
        cnt = {k: int((seen == k).sum()) for k in ("shallow", "gleyed", "peat", "deep")}
        print(f"  {rule:6s}: right={(pred == seen).mean():.3f} | shallow={rec['shallow']:.3f} ({cnt['shallow']}) gleyed={rec['gleyed']:.3f} ({cnt['gleyed']}) peat={rec['peat']:.3f} ({cnt['peat']}) deep={rec['deep']:.3f} ({cnt['deep']})")


def with_chalk_deep(p, gf):
    """Add chalk's deep rock store on bare chalk slopes, matching MapGround(..., deep=True)."""
    bare_chalk = (gf["cover"] == "none_mapped") & (gf["rock"] == "chalk")
    free_mm, store_mm = DEEP["chalk"]
    slopes = ~np.isin(p.habitats, ("water", "riverbank", "floodplain"))
    return replace(p, deep=np.where(bare_chalk[:, None] & slopes[None, :], store_mm, 0.0),
                   deep_free=np.where(bare_chalk[:, None] & slopes[None, :], free_mm, 0.0))


def basins_factorial(store, folder: Path, lines: str, draws: int):
    """2x2 depth_rule x awc_structure factorial (+ mapped with bare-chalk deep store) on 141 build basins."""
    names, seen, sampled = zip(*basins(folder, draws, rivers=lines), strict=True)
    sampled, seen = np.array(sampled), np.array(seen)
    rows = compact(store, np.unique(sampled), evaporation="warmth")
    lookup = np.full(BRITAIN_ROWS * BRITAIN_COLUMNS, -1)
    lookup[[int(row[1]) for row in rows]] = np.arange(len(rows))
    idx = lookup[sampled]
    keep = ((idx >= 0).mean(-1) >= 0.9).all(-1)
    idx, seen = idx[keep], seen[keep, None]
    region = np.array([int(key) // 1000 for key in names])[keep]
    p_slope, gf = _places(rows, "named", "mapped", "slope")
    p_mapped, _ = _places(rows, "named", "mapped", "mapped")
    p_mapped_chalk = with_chalk_deep(p_mapped, gf)
    p_slope_chalk = with_chalk_deep(p_slope, gf)
    non_river = ~np.isin(p_slope.habitats, ("water", "riverbank", "floodplain"))
    scaled = (p_mapped.soil_depth[:, non_river] < p_slope.soil_depth[:, non_river] - 1e-9).any(1)
    print(f"\n=== 141 BUILD BASINS ({len(seen)} retained, {len(rows)} cells, {draws} draws/basin, 3 seeds, warmth PET) ===")
    print(f"  Mean slope depth: slope={p_slope.soil_depth[:, non_river].mean():.3f} m, mapped={p_mapped.soil_depth[:, non_river].mean():.3f} m, cells scaled={scaled.mean():.3f}")
    print(f"  Observed summer median={np.median(seen):.2f} mm, constant-median MAE={np.median(np.abs(seen - np.median(seen))):.2f} mm")

    arms = [
        ("slope_unif", p_slope, None),
        ("slope_mod", p_slope, PROFILE.awc_structure),
        ("mapped_unif", p_mapped, None),
        ("mapped_mod", p_mapped, PROFILE.awc_structure),
        ("slope_chalk_mod", p_slope_chalk, PROFILE.awc_structure),
        ("mapped_chalk_mod", p_mapped_chalk, PROFILE.awc_structure),
    ]
    for cover in ("grass", "forest"):
        print(f"\n  --- {cover} ---")
        got = {}
        for label, pl, struct in arms:
            res = run(pl, gf, struct, cover)
            assert np.isfinite(res).all()
            means = np.nanmean(np.where(idx[..., None] >= 0, res[idx], np.nan), axis=2)
            stats = np.dstack((means, np.abs(means[:, :, 1] - seen)))
            got[label] = stats
            med = np.median(stats, axis=0)
            print(f"    {label:18s} medians [ann, sum, norm_i, dry_i, sum_AE]: seed0={med[0].round(4)} seed1={med[1].round(4)} seed2={med[2].round(4)}")
        pairs = [
            ("mapped_unif - slope_unif", "mapped_unif", "slope_unif"),
            ("mapped_mod - slope_mod", "mapped_mod", "slope_mod"),
            ("mapped_mod - slope_unif", "mapped_mod", "slope_unif"),
            ("mapped_chalk_mod - slope_chalk_mod", "mapped_chalk_mod", "slope_chalk_mod"),
            ("mapped_chalk_mod - slope_unif", "mapped_chalk_mod", "slope_unif"),
        ]
        for title, a, b in pairs:
            diff = got[a] - got[b]
            med = np.median(diff, axis=0)
            smaller = (got[a][..., -1] < got[b][..., -1]).sum(0)
            omitted = np.array([np.median(diff[region != reg], axis=0) for reg in np.unique(region)])
            dry_min, dry_max = 100 * omitted[:, :, 3].min(), 100 * omitted[:, :, 3].max()
            print(f"    DELTA {title:34s}: ann={med[:, 0].round(3)} sum={med[:, 1].round(3)} sumAE={med[:, 4].round(3)} norm_pts={(100*med[:, 2]).round(3)} dry_pts={(100*med[:, 3]).round(3)} (LRO {dry_min:+.3f}..{dry_max:+.3f}) smaller_err={smaller.tolist()}")


def main(store: str, landis: str, flows: str, lines: str, draws: str = "32"):
    t0 = time.perf_counter()
    f, m = national_share(store)
    auger_depth(f, m, Path(landis))
    nsi_available_water(store, f, m, Path(landis))
    wosis_build_41(store, f, m)
    basins_factorial(store, Path(flows), lines, int(draws))
    print(f"\nDone in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    main(*sys.argv[1:])
