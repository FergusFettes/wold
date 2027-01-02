"""Score opt-in likely_gleyed (from store part_slope) across Britain's open store, build soil pits, build auger borings (major groups 7-8), and public CC-BY WoSIS build 4.1.

OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run python experiments/gley_panel.py STORE LANDIS_FOLDER
"""

from __future__ import annotations

import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from perched import ground, kept
from pits_gley import NEAR_CM, table
from pyproj import Transformer
from scipy.stats import rankdata

from wold.engine import gley, held, site
from wold.exchange import MapGround
from wold.store import fetch, load_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
from c4_1_depth_class import SHALLOW_M, soil_class  # noqa: E402

BRITAIN_ROWS, BRITAIN_COLUMNS = 1230, 660
DRAWS_BOOT = 1000
SHARED_BOXES = {
    "lakes": (327_000, 507_000, 337_000, 517_000),
    "humber": (480_000, 418_000, 490_000, 428_000),
    "breckland": (582_000, 278_000, 592_000, 288_000),
    "rannoch": (253_000, 749_000, 263_000, 759_000),
}


def auc(scores: np.ndarray, yes: np.ndarray) -> float:
    n1 = int(yes.sum())
    n0 = len(yes) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[yes].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def heavy_not_lime(f: dict, m: dict, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    tex_enum = np.array(m["fields"]["texture_first"]["enum"])
    cov_enum = np.array(m["fields"]["superficial_class"]["enum"])
    rock_enum = np.array(m["fields"]["bedrock_class"]["enum"])
    tx = tex_enum[np.nan_to_num(f["texture_first"][r, c]).astype(int)]
    cv = cov_enum[np.nan_to_num(f["superficial_class"][r, c]).astype(int)]
    rk = rock_enum[np.nan_to_num(f["bedrock_class"][r, c]).astype(int)]
    return np.isin(tx, ("clay", "clay_loam")) & ~((cv == "none_mapped") & np.isin(rk, ("chalk", "limestone")))


def national_footprint(store: Path):
    t0 = time.perf_counter()
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    m = load_manifest(store, "open")
    t1 = time.perf_counter()
    ranks_ps = gley.GleyRanks.from_fields(f)
    share_ps = gley.store_gleyed(ranks_ps, f)
    dt_ranks = time.perf_counter() - t1

    ranks_sl = gley.GleyRanks.of(f["drift_unit"], f["rock_unit"], f["pr"], f["pet"], f["slope"][..., None], f["land_fraction"])
    share_sl = gley.likely_gleyed(ranks_sl, f["drift_unit"], f["rock_unit"], f["pr"], f["pet"], f["slope"][..., None])
    h = held.held_up(f["drift_unit"], f["rock_unit"], f["pr"], f["pet"])

    land = np.nan_to_num(f["land_fraction"]) >= 0.5
    ps_all_nan = ~np.isfinite(f["part_slope"]).any(-1)
    mineral = gley._mineral(f["drift_unit"], h) & land
    north = (BRITAIN_ROWS - 1 - np.arange(BRITAIN_ROWS))[:, None] + 0 * np.arange(BRITAIN_COLUMNS)
    print(f"=== NATIONAL FOOTPRINT (load {t1 - t0:.2f}s, ranks+share {dt_ranks:.2f}s) ===")
    print(f"  land cells: {int(land.sum()):,}; mineral cells: {int(mineral.sum()):,}; part_slope all-NaN fallback on land: {int((land & ps_all_nan).sum()):,} ({(land & ps_all_nan).sum() / land.sum():.2%})")
    print(f"  open store gleyed_share status: {m['fields'].get('gleyed_share', {}).get('status', 'absent')}")
    print(f"  mineral mean share: Britain={np.nanmean(share_ps[mineral]):.4f}, south(<580km)={np.nanmean(share_ps[mineral & (north < 580)]):.4f}, north(>=580km)={np.nanmean(share_ps[mineral & (north >= 580)]):.4f}")
    print(f"  mineral share >0: {(share_ps[mineral] > 0).mean():.4f}; >=0.5: {(share_ps[mineral] >= 0.5).mean():.4f}; ==1.0: {np.isclose(share_ps[mineral], 1.0).mean():.4f}")
    print(f"  cell-slope mineral mean: Britain={np.nanmean(share_sl[mineral]):.4f}, south={np.nanmean(share_sl[mineral & (north < 580)]):.4f}, north={np.nanmean(share_sl[mineral & (north >= 580)]):.4f}")

    # Verify MapGround(..., gley_rule="likely") across the four shared 10 km boxes
    print("\n=== SHARED 10 KM BOXES (MapGround gleyed anchorage field) ===")
    with tempfile.TemporaryDirectory() as tmp:
        ranks_path = Path(tmp) / "ranks.npz"
        ranks_ps.save(ranks_path)
        for name, box in SHARED_BOXES.items():
            g_off = MapGround(store, box, evaporation="warmth")
            g_on = MapGround(store, box, evaporation="warmth", gley_rule="likely", gley_ranks=ranks_path)
            if name == "lakes":
                g_auto = MapGround(store, box, evaporation="warmth", gley_rule="likely")
                np.testing.assert_array_equal(g_auto.slow["gleyed"], g_on.slow["gleyed"])
            gl = g_on.slow["gleyed"][g_on.at]
            dry = np.array([not c.treeless for c in g_on.classes])
            land_w = g_on.share[g_on.at] * dry
            land_w = land_w / np.maximum(land_w.sum(-1, keepdims=True), 1e-9)
            mean_gl = float((gl * land_w).sum(-1).mean())
            print(f"  {name:10s}: off_has_gleyed={'gleyed' in g_off.slow}, on_has_gleyed={'gleyed' in g_on.slow}, land_cells={len(g_on.at[0]):3d}, mean_gleyed={mean_gl:.3f}, share>=0.5={(g_on.gley >= 0.5).mean():.3f}")
    return f, m, ranks_ps, share_ps, share_sl, h


def score_pits(store: Path, f: dict, m: dict, ranks_ps: gley.GleyRanks, share_ps: np.ndarray, share_sl: np.ndarray, h: np.ndarray, landis: Path):
    at, rows = ground(kept(landis), f)
    r, c = at[:, 0], at[:, 1]
    yes = np.array([x["DGLEY"] for x in rows], float) <= NEAR_CM
    ok = np.isfinite(share_ps[r, c])
    r, c, yes = r[ok], c[ok], yes[ok]
    rows_ok = [row for row, k in zip(rows, ok, strict=True) if k]
    blocks = np.array([int(x["EAST_NSI"] // 20000) * 1000 + int(x["NORTH_NSI"] // 20000) for x in rows_ok])
    uniq_b = np.unique(blocks)
    of = [np.flatnonzero(blocks == b) for b in uniq_b]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([of[i] for i in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS_BOOT)]

    # Verify engine.site.read_cells(..., gley_rule="likely") matches store_gleyed exactly
    p_check, _ = site.read_cells(store, [0, 0, 660_000, 1_230_000], r[:25], c[:25], evaporation="warmth", gley_rule="likely", gley_ranks=ranks_ps)
    np.testing.assert_allclose(p_check.gleyed, share_ps[r[:25], c[:25]])

    heavy = heavy_not_lime(f, m, r, c)
    s_ps, s_sl, s_h = share_ps[r, c], share_sl[r, c], h[r, c]
    y_f = yes.astype(float)
    base_rate = float(y_f.mean())
    brier_const = float(np.mean((y_f - base_rate) ** 2))
    const_acc = max(base_rate, 1.0 - base_rate)
    print(f"\n=== BUILD SOIL PITS (n={len(yes)}, excluded_peat_or_unknown={int((~ok).sum())}, {len(uniq_b)} 20km sq, gleyed={base_rate:.3f}, const_acc={const_acc:.3f}, const_brier={brier_const:.4f}) ===")
    rules = [
        ("heavy_not_lime", heavy.astype(float), heavy),
        ("held_up>=0.5", s_h, s_h >= 0.5),
        ("cell_slope>=0.5", s_sl, s_sl >= 0.5),
        ("part_slope>=0.5", s_ps, s_ps >= 0.5),
        ("part_slope>=0.4", s_ps, s_ps >= 0.4),
    ]
    boot_auc = {}
    for name, sc, pred in rules:
        a = auc(sc, yes)
        ba = np.array([auc(sc[idx], yes[idx]) for idx in draws])
        boot_auc[name] = ba
        lo, hi = np.quantile(ba, [0.05, 0.95])
        rec, spec = float(pred[yes].mean()), float((~pred[~yes]).mean())
        bal, acc = (rec + spec) / 2, float((pred == yes).mean())
        brier = float(np.mean((y_f - sc) ** 2))
        print(f"  {name:18s}: AUC={a:.3f} [{lo:.3f}, {hi:.3f}] rec={rec:.3f} spec={spec:.3f} bal={bal:.3f} acc={acc:.3f} called={pred.mean():.3f} brier={brier:.4f}")
    for rival in ("heavy_not_lime", "held_up>=0.5", "cell_slope>=0.5"):
        win = float((boot_auc["part_slope>=0.5"] > boot_auc[rival]).mean())
        print(f"  part_slope AUC beats {rival}: {win:.1%} of 20km draws")
    print("  calibration (part_slope share -> n, observed gleyed):")
    for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        q = np.isclose(s_ps, v)
        print(f"    share={v:.1f}: n={int(q.sum()):4d}, obs={y_f[q].mean():.3f}")


def score_auger(f: dict, m: dict, share_ps: np.ndarray, share_sl: np.ndarray, h: np.ndarray, landis: Path):
    cov_enum = m["fields"]["superficial_class"]["enum"]
    classes = [c["name"] for c in m["classes"]]
    fp_share = np.nan_to_num(f["site_fraction[class]"][..., classes.index("floodplain")]) + np.nan_to_num(f["site_fraction[class]"][..., classes.index("riverbank")])

    rows = []
    for q in table(landis / "AUGERsite.build.jsonl"):
        if not q.get("EASTING") or not q.get("NORTHING"):
            continue
        sg = str(q.get("SUBGROUP") or "").strip().split(".")[0]
        if sg not in ("1", "2", "3", "4", "5", "6", "7", "8"):
            continue
        c, r = int(q["EASTING"]) // 1000, BRITAIN_ROWS - 1 - int(q["NORTHING"]) // 1000
        if not (0 <= r < BRITAIN_ROWS and 0 <= c < BRITAIN_COLUMNS):
            continue
        if cov_enum[int(np.nan_to_num(f["superficial_class"][r, c]))] == "peat":
            continue
        if not np.isfinite(share_ps[r, c]):
            continue
        rows.append((r, c, int(sg)))
    r = np.array([x[0] for x in rows])
    c = np.array([x[1] for x in rows])
    sg = np.array([x[2] for x in rows])
    gley_y = np.isin(sg, (7, 8))
    swg, gwg = sg == 7, sg == 8
    _, sq_inv, sq_cnt = np.unique(r // 20 * 1000 + c // 20, return_inverse=True, return_counts=True)
    w = 1.0 / sq_cnt[sq_inv]
    block = np.unique(r // 100 * 100 + c // 100, return_inverse=True)[1]
    n_blocks = int(block.max()) + 1
    rng = np.random.default_rng(0)
    bdraws = [np.bincount(rng.integers(n_blocks, size=n_blocks), minlength=n_blocks)[block] * w for _ in range(DRAWS_BOOT)]

    heavy = heavy_not_lime(f, m, r, c)
    s_ps, s_sl, s_h = share_ps[r, c], share_sl[r, c], h[r, c]
    y_f = gley_y.astype(float)
    w_norm = w / w.sum()
    base_rate = float(np.sum(w_norm * y_f))
    brier_const = float(np.sum(w_norm * (y_f - base_rate) ** 2))
    print(f"\n=== BUILD AUGER BORINGS (n={len(rows):,}, {len(sq_cnt)} 20km sq, {n_blocks} 100km blocks; grp7={int(swg.sum()):,}, grp8={int(gwg.sum()):,}; wt_gley={base_rate:.3f}, const_acc={max(base_rate, 1 - base_rate):.3f}, const_brier={brier_const:.4f}) ===")

    def wt_metrics(sc, pred, ww):
        rec = float(np.sum(ww[gley_y] * pred[gley_y]) / np.sum(ww[gley_y]))
        spec = float(np.sum(ww[~gley_y] * (~pred[~gley_y])) / np.sum(ww[~gley_y]))
        rec7 = float(np.sum(ww[swg] * pred[swg]) / np.sum(ww[swg]))
        rec8 = float(np.sum(ww[gwg] * pred[gwg]) / np.sum(ww[gwg]))
        acc = float(np.sum(ww * (pred == gley_y)) / np.sum(ww))
        brier = float(np.sum(ww * (y_f - sc) ** 2) / np.sum(ww))
        return rec, rec7, rec8, spec, (rec + spec) / 2, acc, brier

    rules = [
        ("heavy_not_lime", heavy.astype(float), heavy),
        ("held_up>=0.5", s_h, s_h >= 0.5),
        ("cell_slope>=0.5", s_sl, s_sl >= 0.5),
        ("part_slope>=0.5", s_ps, s_ps >= 0.5),
        ("part_slope>=0.4", s_ps, s_ps >= 0.4),
    ]
    boot_bal, boot_brier = {}, {}
    for name, sc, pred in rules:
        rec, rec7, rec8, spec, bal, acc, brier = wt_metrics(sc, pred, w)
        raw_a = auc(sc, gley_y)
        # Weighted AUC by 200 stratified samples of 4,000 borings weighted by 20 km squares
        w_aucs = []
        for bw in bdraws[:200]:
            p = bw / bw.sum()
            pick = rng.choice(len(rows), 4000, p=p)
            w_aucs.append(auc(sc[pick], gley_y[pick]))
        lo_a, hi_a = np.quantile(w_aucs, [0.05, 0.95])
        bb = np.array([
            0.5 * (np.sum(bw[gley_y] * pred[gley_y]) / np.sum(bw[gley_y]) + np.sum(bw[~gley_y] * (~pred[~gley_y])) / np.sum(bw[~gley_y]))
            for bw in bdraws
        ])
        br = np.array([np.sum(bw * (y_f - sc) ** 2) / np.sum(bw) for bw in bdraws])
        boot_bal[name], boot_brier[name] = bb, br
        print(f"  {name:18s}: wtAUC={np.mean(w_aucs):.3f} [{lo_a:.3f}, {hi_a:.3f}] rawAUC={raw_a:.3f} | wt rec={rec:.3f} (g7={rec7:.3f} g8={rec8:.3f}) spec={spec:.3f} bal={bal:.3f} acc={acc:.3f} brier={brier:.4f}")
    for rival in ("heavy_not_lime", "held_up>=0.5", "cell_slope>=0.5"):
        print(f"  part_slope>=0.5 beats {rival}: bal={(boot_bal['part_slope>=0.5'] > boot_bal[rival]).mean():.1%}, brier={(boot_brier['part_slope>=0.5'] < boot_brier[rival]).mean():.1%} of 100km draws")
    print("  calibration (part_slope share -> n, wt_gley, wt_g7, wt_g8):")
    for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        q = np.isclose(s_ps, v)
        wt_q = w[q] / w[q].sum()
        print(f"    share={v:.1f}: n={int(q.sum()):5d}, wt_gley={np.sum(wt_q * y_f[q]):.3f} (g7={np.sum(wt_q * swg[q]):.3f}, g8={np.sum(wt_q * gwg[q]):.3f})")
    print("  by floodplain+riverbank share (n, raw g7, raw g8, part_slope mean, cell_slope mean):")
    fp_a = fp_share[r, c]
    for lo, hi in ((0.0, 0.05), (0.05, 0.25), (0.25, 0.50), (0.50, 1.01)):
        q = (fp_a >= lo) & (fp_a < hi)
        print(f"    [{lo:.2f},{hi:.2f}): n={int(q.sum()):5d}, g7={swg[q].mean():.3f}, g8={gwg[q].mean():.3f}, sum={gley_y[q].mean():.3f}, part_slope={s_ps[q].mean():.3f}, cell_slope={s_sl[q].mean():.3f}")


def score_wosis_41(store: Path, f: dict, m: dict, ranks_ps: gley.GleyRanks):
    data = Path(__file__).resolve().parents[1] / "checks/data"
    part = {row["site_id"]: row["part"] for row in csv.DictReader(open(data / "wosis_gb_split.csv"))}
    rows_raw = [row for row in csv.DictReader(open(data / "wosis_gb_profiles.csv")) if part.get(row["site_id"]) == "build"]
    to_gb = Transformer.from_crs(4326, 27700, always_xy=True)
    dry = [not c["treeless"] for c in m["classes"]]
    pts, seen = [], []
    for rrow in rows_raw:
        sc = soil_class(rrow)
        if sc is None:
            continue
        x, y = to_gb.transform(float(rrow["longitude"]), float(rrow["latitude"]))
        r, c = BRITAIN_ROWS - 1 - int(y // 1000), int(x // 1000)
        if 0 <= r < BRITAIN_ROWS and 0 <= c < BRITAIN_COLUMNS and f["site_fraction[class]"][r, c, dry].sum() > 0:
            pts.append((r, c))
            seen.append(sc)
    seen = np.array(seen)
    wr, wc = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    heavy = heavy_not_lime(f, m, wr, wc)
    cnt = {k: int((seen == k).sum()) for k in ("shallow", "gleyed", "peat", "deep")}
    const_deep = float((seen == "deep").mean())
    print(f"\n=== WOSIS PUBLIC BUILD 4.1 (n={len(seen)}, counts={cnt}, const_deep={const_deep:.3f}) ===")
    for drule in ("slope", "mapped"):
        p_none, gf = site.read_cells(store, [0, 0, 660_000, 1_230_000], wr, wc, evaporation="warmth", depth_rule=drule, gley_rule="none")
        p_like, _ = site.read_cells(store, [0, 0, 660_000, 1_230_000], wr, wc, evaporation="warmth", depth_rule=drule, gley_rule="likely", gley_ranks=ranks_ps)
        depth = (p_none.soil_depth * p_none.area).sum(-1)
        is_peat = gf["cover"] == "peat"
        for label, is_gley in (
            ("none", np.zeros(len(seen), bool)),
            ("likely>=0.5", np.nan_to_num(p_like.gleyed) >= 0.5),
            ("likely>=0.4", np.nan_to_num(p_like.gleyed) >= 0.4),
            ("heavy_not_lime", heavy),
        ):
            pred = np.where(is_peat, "peat", np.where(depth < SHALLOW_M, "shallow", np.where(is_gley, "gleyed", "deep")))
            rec = {k: float((pred[seen == k] == k).mean()) for k in ("shallow", "gleyed", "peat", "deep")}
            worst_n10 = min(rec[k] for k in ("gleyed", "deep"))
            print(f"  depth={drule:6s} gley={label:14s}: right={(pred == seen).mean():.3f} worst(n>=10)={worst_n10:.3f} | sh={rec['shallow']:.3f} gl={rec['gleyed']:.3f} pt={rec['peat']:.3f} dp={rec['deep']:.3f}")


def main(store: str, landis: str):
    t0 = time.perf_counter()
    sp, lp = Path(store), Path(landis)
    f, m, ranks_ps, share_ps, share_sl, h = national_footprint(sp)
    score_pits(sp, f, m, ranks_ps, share_ps, share_sl, h, lp)
    score_auger(f, m, share_ps, share_sl, h, lp)
    score_wosis_41(sp, f, m, ranks_ps)
    print(f"\nDone in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
