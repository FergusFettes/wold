"""Building. Reproducible check of river width (3.3, GAP 19), check 1.6 river level, and flood days (3.7) on Tier-1 dev-panel data.

uv run python experiments/river_width_floods.py LINES STORE [FLOWS_DIR]

LINES: 50 m national river network (britain-recorded-3f8ee24f.npz).
STORE: national 1 km store with static and habitat layers (gb-v1/natural).
FLOWS_DIR: optional folder of EA Hydrology daily flows (for sampling-noise floor on build/spent gauges only).
Zero sealed or shut data are read."""

from __future__ import annotations

import csv
import datetime as dt
import sys
from pathlib import Path

import numba as nb
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
sys.path.insert(0, str(ROOT / "experiments"))

from flood_winters import basin  # noqa: E402
from floods_bank import YEARS  # noqa: E402
from ground_data import RIVER_KM2, evened  # noqa: E402
from rivers_data import factor, in_month, survey  # noqa: E402

from wold import habitat, rivers  # noqa: E402
from wold.sources.ground import BEDROCK, SUPERFICIAL, bare_chalk  # noqa: E402
from wold.store import fetch, load_manifest  # noqa: E402

DATA = ROOT / "checks/data"
SEEDS = (1, 2, 3)


class LocalData:
    def file(self, name: str) -> Path:
        return DATA / name


@nb.njit(cache=True)
def gather(down: np.ndarray, local: np.ndarray) -> np.ndarray:
    out = local.copy()
    for i in range(down.size):
        if down[i] >= 0:
            out[down[i]] += out[i]
    return out


def l1_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return minimize(lambda p: np.sum(np.sqrt((y - X @ p) ** 2 + 1e-4)), b).x


def boot_share(blocks: np.ndarray, ok_cand: np.ndarray, ok_base: np.ndarray) -> tuple[float, float, int, int]:
    groups = np.unique(blocks)
    by_g = [(ok_cand[blocks == g], ok_base[blocks == g]) for g in groups]
    better = sum(c.mean() > b.mean() for c, b in by_g)
    lo, hi = np.inf, -np.inf
    for seed in SEEDS:
        draws = np.random.default_rng(seed).integers(0, len(groups), size=(2000, len(groups)))
        ds = np.array([np.concatenate([by_g[i][0] for i in d]).mean() - np.concatenate([by_g[i][1] for i in d]).mean() for d in draws])
        q = np.quantile(ds, [0.05, 0.95])
        lo, hi = min(lo, float(q[0])), max(hi, float(q[1]))
    return lo, hi, int(better), int(len(groups))


def boot_ratio(region: np.ndarray, err_cand: np.ndarray, err_base: np.ndarray, stat: str = "median") -> tuple[float, float, int, int]:
    groups = np.unique(region)
    by_g = [(err_cand[region == g], err_base[region == g]) for g in groups]
    fn = np.median if stat == "median" else np.mean
    better = sum(fn(c) < fn(b) for c, b in by_g)
    lo, hi = np.inf, -np.inf
    for seed in SEEDS:
        draws = np.random.default_rng(seed).integers(0, len(groups), size=(2000, len(groups)))
        rs = np.array([fn(np.concatenate([by_g[i][0] for i in d])) / max(fn(np.concatenate([by_g[i][1] for i in d])), 1e-9) for d in draws])
        q = np.quantile(rs, [0.05, 0.95])
        lo, hi = min(lo, float(q[0])), max(hi, float(q[1]))
    return lo, hi, int(better), int(len(groups))


def width_section(net: rivers.Network, sf: dict, bounds: list[float], bed: np.ndarray, sup: np.ndarray, bchalk: np.ndarray) -> None:
    print("=== Part 1: River width (3.3), bankfull width (GAP 19), and Check 1.6 ===")
    d = LocalData()
    sb, atb, _ = survey(d, net, "build")
    st, att, _ = survey(d, net, "test")

    fb_q, fb_m, fb_s = in_month(net, atb, sb["month"])
    ft_q, ft_m, ft_s = in_month(net, att, st["month"])
    fb_a, ft_a = net.area_km2[atb], net.area_km2[att]
    blk_b = (sb["x"] // 50_000).astype(int) * 100 + (sb["y"] // 50_000).astype(int)
    blk_t = (st["x"] // 50_000).astype(int) * 100 + (st["y"] // 50_000).astype(int)
    fold = (sb["x"] // 50_000 + 7 * (sb["y"] // 50_000)).astype(int) % 5

    # 1a. Bankfull width: habitat default ("hey"), rivers.width(5*mean), and new rivers.bankfull_width ("rhs")
    Xb, Xt = np.c_[np.ones(len(fb_m)), np.log(fb_m)], np.c_[np.ones(len(ft_m)), np.log(ft_m)]
    yb_bf = np.log(sb["bankfull_m"])
    cv_bf = np.zeros(len(yb_bf))
    for k in range(5):
        t = fold == k
        cv_bf[t] = Xb[t] @ l1_fit(Xb[~t], yb_bf[~t])
    bf_cv_b = np.exp(cv_bf)
    bf_rhs_b = habitat.channel_width(fb_m * rivers.YEAR_S / 1e3, rule="rhs")
    bf_rhs_t = habitat.channel_width(ft_m * rivers.YEAR_S / 1e3, rule="rhs")
    bf_hey_b = habitat.channel_width(fb_m * rivers.YEAR_S / 1e3, rule="hey")
    bf_hey_t = habitat.channel_width(ft_m * rivers.YEAR_S / 1e3, rule="hey")
    bf_5x_b = rivers.width(5 * fb_m, fb_m)
    bf_5x_t = rivers.width(5 * ft_m, ft_m)

    for label, pb, pt, rb, rt in (
        ("rhs(CV/test) vs hey", bf_cv_b, bf_rhs_t, bf_hey_b, bf_hey_t),
        ("rhs(CV/test) vs 5x ", bf_cv_b, bf_rhs_t, bf_5x_b, bf_5x_t),
    ):
        ok_cb, ok_rb = (factor(pb, sb["bankfull_m"]) <= 1.5).astype(float), (factor(rb, sb["bankfull_m"]) <= 1.5).astype(float)
        ok_ct, ok_rt = (factor(pt, st["bankfull_m"]) <= 1.5).astype(float), (factor(rt, st["bankfull_m"]) <= 1.5).astype(float)
        lob, hib, betb, totb = boot_share(blk_b, ok_cb, ok_rb)
        lot, hit, bett, tott = boot_share(blk_t, ok_ct, ok_rt)
        print(f"  Bankfull {label}: build {ok_cb.mean():.3f} vs {ok_rb.mean():.3f} (delta {ok_cb.mean()-ok_rb.mean():+.3f}, 90% [{lob:+.3f},{hib:+.3f}], {betb}/{totb} blocks) | "
              f"spent {ok_ct.mean():.3f} vs {ok_rt.mean():.3f} (delta {ok_ct.mean()-ok_rt.mean():+.3f}, 90% [{lot:+.3f},{hit:+.3f}], {bett}/{tott} blocks)")

    for pname, qm, sl, area, seen_bf, wh, wr in (
        ("build", fb_m, fb_s, fb_a, sb["bankfull_m"], bf_hey_b, bf_rhs_b),
        ("spent", ft_m, ft_s, ft_a, st["bankfull_m"], bf_hey_t, bf_rhs_t),
    ):
        for lbl, m in (("all", np.ones(len(qm), bool)), ("<10km2", area < 10), ("slope>=0.02", sl >= 0.02), (">=50km2", area >= 50)):
            print(f"    {pname} {lbl:11s} (n={m.sum():3d}): hey {(factor(wh[m], seen_bf[m])<=1.5).mean():.3f} (med {np.median(wh[m]/seen_bf[m]):.2f}) -> "
                  f"rhs {(factor(wr[m], seen_bf[m])<=1.5).mean():.3f} (med {np.median(wr[m]/seen_bf[m]):.2f})")

    # 1b. Bank height at GAP 19 upland sites in places.csv (no observations read)
    pts_path = ROOT / "experiments/places.csv"
    if pts_path.exists():
        print("  GAP 19 upland streams in places.csv (model bank height, no observations read):")
        for r in csv.DictReader(pts_path.open()):
            if r["name"] not in ("upland", "pennine_moor", "dry_riverbank", "pinewood_glen"):
                continue
            x0, y0 = float(r["x"]) // 1000 * 1000, float(r["y"]) // 1000 * 1000
            on = (net.x >= x0) & (net.x < x0 + 1000) & (net.y >= y0) & (net.y < y0 + 1000)
            at = np.flatnonzero(on)[net.mean[on].argmax()]
            qm = float(net.mean[at])
            wo = float(habitat.channel_width(qm * rivers.YEAR_S / 1e3, rule="hey"))
            wn = float(habitat.channel_width(qm * rivers.YEAR_S / 1e3, rule="rhs"))
            print(f"    {r['name']:14s}: Qm={qm:6.3f} m3/s | hey W={wo:5.2f}m H={habitat.bank_top(wo):.2f}m -> rhs W={wn:5.2f}m H={habitat.bank_top(wn):.2f}m")

    # 1c. Check 1.6 river level vs lidar (build and spent test ground_*.npz)
    row, col = np.divmod(net.cell, net.shape[1])
    print("  Check 1.6 impact (river bed level vs lidar, evened bed and 50 m lidar):")
    for part in ("build", "test"):
        gd = np.load(DATA / f"ground_{part}.npz")
        ev_h, ev_r, l50_h, l50_r = [], [], [], []
        for i, (x, y) in enumerate(zip(gd["x"].astype(int), gd["y"].astype(int), strict=True)):
            r0, c0 = (1_230_000 - y - 1000) // 50, x // 50
            on = np.flatnonzero((row >= r0) & (row < r0 + 20) & (col >= c0) & (col < c0 + 20) & (net.area_km2 >= RIVER_KM2))
            if not len(on):
                continue
            r_, c_ = row[on] - r0, col[on] - c0
            qm = net.mean[on]
            wh = habitat.channel_width(qm * rivers.YEAR_S / 1e3, rule="hey")
            wr = habitat.channel_width(qm * rivers.YEAR_S / 1e3, rule="rhs")
            bh = habitat.bank_top(wh) * np.maximum(1 - wh / 50, 0)
            br = habitat.bank_top(wr) * np.maximum(1 - wr / 50, 0)
            seen = ndimage.minimum_filter(gd["low"][i].astype(float), size=3, mode="nearest")[r_, c_]
            ev = evened(net, on)
            px = gd["mean"][i][r_, c_].astype(float)
            ev_h.append(ev - bh - seen)
            ev_r.append(ev - br - seen)
            l50_h.append(px - bh - seen)
            l50_r.append(px - br - seen)
        eh, er, lh, lr = map(np.concatenate, (ev_h, ev_r, l50_h, l50_r))
        print(f"    {part:5s}: evened {np.nanmedian(np.abs(eh)):.3f}m (lean {np.nanmedian(eh):+.3f}) -> {np.nanmedian(np.abs(er)):.3f}m (lean {np.nanmedian(er):+.3f}) | "
              f"lidar_50m {np.nanmedian(np.abs(lh)):.3f}m -> {np.nanmedian(np.abs(lr)):.3f}m")

    # 1d. Water width (3.3): why 70% is beyond what the RHS survey can tell
    w_cur_b, w_cur_t = rivers.width(fb_q, fb_m), rivers.width(ft_q, ft_m)
    yb_w = np.log(sb["width_m"])
    cv_w0 = np.zeros(len(yb_w))
    for k in range(5):
        t = fold == k
        cv_w0[t] = Xb[t] @ l1_fit(Xb[~t], yb_w[~t])
    c_w0 = l1_fit(Xb, yb_w)
    w0_b, w0_t = np.exp(cv_w0), np.exp(Xt @ c_w0)
    ok_cb, ok_rb = (factor(w0_b, sb["width_m"]) <= 1.5).astype(float), (factor(w_cur_b, sb["width_m"]) <= 1.5).astype(float)
    ok_ct, ok_rt = (factor(w0_t, st["width_m"]) <= 1.5).astype(float), (factor(w_cur_t, st["width_m"]) <= 1.5).astype(float)
    lob, hib, betb, totb = boot_share(blk_b, ok_cb, ok_rb)
    lot, hit, bett, tott = boot_share(blk_t, ok_ct, ok_rt)
    print(f"  Water width (3.3): current {ok_rb.mean():.3f} build / {ok_rt.mean():.3f} spent | "
          f"mean-flow-only ({np.exp(c_w0[0]):.3f}*Qm^{c_w0[1]:.3f}): build CV {ok_cb.mean():.3f} (delta {ok_cb.mean()-ok_rb.mean():+.3f}, 90% [{lob:+.3f},{hib:+.3f}], {betb}/{totb}) / "
          f"spent {ok_ct.mean():.3f} (delta {ok_ct.mean()-ok_rt.mean():+.3f}, 90% [{lot:+.3f},{hit:+.3f}], {bett}/{tott})")
    for lbl, mb, mt in (("May-Sep", (sb["month"] >= 5) & (sb["month"] <= 9), (st["month"] >= 5) & (st["month"] <= 9)),
                        ("Oct-Apr", ~((sb["month"] >= 5) & (sb["month"] <= 9)), ~((st["month"] >= 5) & (st["month"] <= 9)))):
        print(f"    {lbl}: cur build={ok_rb[mb].mean():.3f} (med {np.median(w_cur_b[mb]/sb['width_m'][mb]):.2f}) -> p=0 {ok_cb[mb].mean():.3f} | "
              f"cur spent={ok_rt[mt].mean():.3f} (med {np.median(w_cur_t[mt]/st['width_m'][mt]):.2f}) -> p=0 {ok_ct[mt].mean():.3f}")

    # Own-bankfull oracle & same-reach spatial repeatability ceiling
    med_r = float(np.median(sb["width_m"] / sb["bankfull_m"]))
    print(f"  Own-bankfull oracle ({med_r:.2f}*bankfull_m): build {(factor(med_r*sb['bankfull_m'], sb['width_m'])<=1.5).mean():.3f}, "
          f"spent {(factor(med_r*st['bankfull_m'], st['width_m'])<=1.5).mean():.3f}")
    tree = cKDTree(np.c_[sb["x"], sb["y"]])
    for max_d in (500, 1000, 2000):
        dw, dbf = [], []
        for i, j in tree.query_pairs(max_d):
            if abs(np.log(fb_a[i] / fb_a[j])) > np.log(1.15):
                continue
            if max_d <= 1000 and net.reach[atb[i]] != net.reach[atb[j]]:
                continue
            dw.append(abs(np.log(sb["width_m"][i] / sb["width_m"][j])))
            dbf.append(abs(np.log(sb["bankfull_m"][i] / sb["bankfull_m"][j])))
        dw, dbf = np.array(dw), np.array(dbf)
        print(f"  Same-river build pairs <= {max_d:4d}m (n={len(dw):3d}): water<=1.5={(dw<=np.log(1.5)).mean():.3f} (rms_single={np.sqrt(np.mean(dw**2)/2):.3f}), "
              f"bankfull<=1.5={(dbf<=np.log(1.5)).mean():.3f} (rms_single={np.sqrt(np.mean(dbf**2)/2):.3f})")

    # 15-feature map upper bound (geology + climate + terrain + area + flow)
    km2 = net.area_km2.astype(float)
    above = np.zeros(len(net.cell))
    np.add.at(above, net.down[net.down >= 0], km2[net.down >= 0])
    own = np.maximum(km2 - above, 0.0)
    r1 = np.clip(((bounds[3] - net.y) // 1000).astype(int), 0, bed.shape[0] - 1)
    c1 = np.clip(((net.x - bounds[0]) // 1000).astype(int), 0, bed.shape[1] - 1)
    el = np.nan_to_num(sf["elevation"][r1, c1], nan=0.0)
    b_bc = gather(net.down, own * bchalk[r1, c1]) / km2
    b_ch = gather(net.down, own * (bed[r1, c1] == BEDROCK.index("chalk"))) / km2
    b_ls = gather(net.down, own * (bed[r1, c1] == BEDROCK.index("limestone"))) / km2
    b_cl = gather(net.down, own * np.isin(bed[r1, c1], [BEDROCK.index("mudstone_shale"), BEDROCK.index("siltstone_heterolithic")])) / km2
    b_hd = gather(net.down, own * np.isin(bed[r1, c1], [BEDROCK.index(k) for k in ("felsic_igneous", "mafic_igneous", "volcaniclastic", "metamorphic_psammite_quartzite", "metamorphic_pelite_schist", "gneiss_migmatite")])) / km2
    b_ti = gather(net.down, own * np.isin(sup[r1, c1], [SUPERFICIAL.index(k) for k in ("till", "glaciolacustrine", "lacustrine", "marine_estuarine", "other_diamicton")])) / km2
    b_pt = gather(net.down, own * (sup[r1, c1] == SUPERFICIAL.index("peat"))) / km2
    b_el = gather(net.down, own * el) / km2
    loc_al = np.isin(sup[r1, c1], [SUPERFICIAL.index(k) for k in ("alluvium", "river_terrace", "glaciofluvial_sand_gravel")]).astype(float)

    def full_X(s, at):
        fl, mn, sl = in_month(net, at, s["month"])
        rn = mn * rivers.YEAR_S / (net.area_km2[at] * 1e3)
        sw = np.log(net.flow[at].max(1) / np.maximum(net.flow[at].min(1), 1e-9))
        return np.column_stack([
            np.ones(len(at)), np.log(mn), np.log(fl / mn), np.log(np.maximum(sl, 1e-5)), np.log(rn),
            np.log(np.maximum(b_el[at], 10.0)), sw, b_bc[at], b_ch[at], b_hd[at], b_cl[at], b_ti[at],
            b_pt[at], b_ls[at], loc_al[at], np.log(mn) ** 2,
        ])

    X15_b, X15_t = full_X(sb, atb), full_X(st, att)
    cv15 = np.zeros(len(yb_w))
    for k in range(5):
        t = fold == k
        cv15[t] = X15_b[t] @ l1_fit(X15_b[~t], yb_w[~t])
    p15_t = X15_t @ l1_fit(X15_b, yb_w)
    print(f"  15-feature linear map upper bound (water width): build CV {(np.abs(yb_w-cv15)<=np.log(1.5)).mean():.3f}, spent {(np.abs(np.log(st['width_m'])-p15_t)<=np.log(1.5)).mean():.3f}")


def flood_section(net: rivers.Network, sf: dict, bounds: list[float], bchalk: np.ndarray, flows_dir: Path | None) -> None:
    print("\n=== Part 2: Flood days over the 1.5-year natural bank (3.7) ===")
    fd = {r["id"]: r for r in csv.DictReader((DATA / "flood_days.csv").open()) if r["part"] in ("build", "test")}
    fb = {r["id"]: r for r in csv.DictReader((DATA / "flood_basins.csv").open()) if r["part"] in ("build", "test")}
    fg = {r["id"]: r for r in csv.DictReader((DATA / "flood_gauges.csv").open()) if r["part"] in ("build", "test")}
    fp_map = np.nan_to_num(sf["site_fraction[class]"][..., 2], nan=0.0)

    rows = []
    for gid, r in fd.items():
        if gid not in fb or gid not in fg:
            continue
        b = fb[gid]
        months = np.array([float(b[f"m{k}"]) for k in range(1, 13)])
        swing = float(np.log(months.max() / max(months.min(), 1e-9)))
        km2 = float(b["km2"])
        runoff = float(b["mean_flow"]) * rivers.YEAR_S / (km2 * 1e3)
        rr, cc, w_km2 = basin(net, float(fg[gid]["easting"]), float(fg[gid]["northing"]), km2)
        rows.append(dict(
            id=gid, build=(r["part"] == "build"), area=int(gid) // 1000,
            days=float(r["days"]), longest=float(r["longest"]), wet_year=float(r["wet_year"]), winter=float(r["winter"]), years=int(r["years"]),
            runoff=runoff, swing=swing, csv_chalk=float(b["chalk"]),
            bc=float(np.average(bchalk[rr, cc], weights=w_km2)),
            fp=float(np.average(fp_map[rr, cc], weights=w_km2)),
        ))

    arr = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    build = np.array([r["build"] for r in rows], bool)
    region = np.array([r["area"] for r in rows], int)
    days, longest, wet_year, winter = (arr(k) for k in ("days", "longest", "wet_year", "winter"))
    bc, fp, runoff, swing, csv_ch = (arr(k) for k in ("bc", "fp", "runoff", "swing", "csv_chalk"))
    y = np.log(np.maximum(days, 0.03))
    yb, yt, rb, rt = y[build], y[~build], region[build], region[~build]
    usual = float(np.median(days[build]))
    eb_flat = np.empty(build.sum())
    for g in np.unique(rb):
        m = rb == g
        eb_flat[m] = np.abs(yb[m] - np.log(np.median(days[build][~m])))
    et_flat = np.abs(yt - np.log(usual))
    old_p = -0.002 + 1.473 * csv_ch + 0.276 * swing
    et_old = np.abs(yt - old_p[~build])
    off = lambda a, b: np.abs(np.log(np.maximum(a, 0.03) / np.maximum(b, 0.03)))  # noqa: E731

    print(f"  Gauges: build={build.sum()} ({len(np.unique(rb))} areas), spent={(~build).sum()} ({len(np.unique(rt))} areas)")
    for pname, m in (("build", build), ("spent", ~build)):
        print(f"  {pname} medians: bare_chalk>0.5={np.median(days[m & (bc>0.5)]):.2f} (n={(m & (bc>0.5)).sum()}), "
              f"covered_chalk={np.median(days[m & (csv_ch>0.5) & (bc<=0.5)]):.2f} (n={(m & (csv_ch>0.5) & (bc<=0.5)).sum()}), "
              f"non_chalk={np.median(days[m & (csv_ch<=0.5)]):.2f} (n={(m & (csv_ch<=0.5)).sum()})")
    print(f"  One-number baseline ({usual:.2f} d/yr): build CV {np.exp(np.median(eb_flat)):.3f} (log {np.median(eb_flat):.3f}) | "
          f"spent {np.exp(np.median(et_flat)):.3f} (log {np.median(et_flat):.3f}, in2 {(et_flat<np.log(2)).mean():.1%})")
    print(f"  Old rule (bedrock chalk+swing): spent {np.exp(np.median(et_old)):.3f} ({np.median(et_old)/np.median(et_flat):.2f}x, in2 {(et_old<np.log(2)).mean():.1%})")

    # Factorial table on build CV and spent test
    one = np.ones(len(y))
    Lrun = np.log(np.maximum(runoff, rivers.P["flood_days_runoff_floor"]))
    fp_cap = np.minimum(fp, rivers.P["flood_days_floodplain_cap"])
    cands = [
        ("bc", [one, bc]),
        ("runoff", [one, Lrun]),
        ("fp_cap", [one, fp_cap]),
        ("bc + runoff", [one, bc, Lrun]),
        ("bc + fp_cap", [one, bc, fp_cap]),
        ("runoff + fp_cap", [one, Lrun, fp_cap]),
        ("bc + runoff + fp_cap", [one, bc, Lrun, fp_cap]),
    ]
    print("  Factorial ablation (L1 on build, leave-area-out CV on build, 3-seed area bootstrap vs one-number):")
    for name, cols in cands:
        X = np.stack(cols, 1)
        Xb, Xt = X[build], X[~build]
        cv_p = np.zeros(len(yb))
        for g in np.unique(rb):
            m = rb == g
            cv_p[m] = Xb[m] @ l1_fit(Xb[~m], yb[~m])
        coef = l1_fit(Xb, yb)
        pt = Xt @ coef
        eb, et = np.abs(yb - cv_p), np.abs(yt - pt)
        lob, hib, betb, totb = boot_ratio(rb, eb, eb_flat, "median")
        lot, hit, bett, tott = boot_ratio(rt, et, et_flat, "median")
        _, _, betb_m, _ = boot_ratio(rb, eb, eb_flat, "mean")
        _, _, bett_m, _ = boot_ratio(rt, et, et_flat, "mean")
        print(f"    {name:22s} | CV {np.exp(np.median(eb)):.3f} ({np.median(eb)/np.median(eb_flat):.2f}x [{lob:.2f},{hib:.2f}] {betb:2d}/{totb}; mae {eb.mean()/eb_flat.mean():.2f}x {betb_m:2d}/{totb}) | "
              f"spent {np.exp(np.median(et)):.3f} ({np.median(et)/np.median(et_flat):.2f}x [{lot:.2f},{hit:.2f}] {bett:2d}/{tott}; mae {et.mean()/et_flat.mean():.2f}x {bett_m:2d}/{tott}; in2 {(et<np.log(2)).mean():.1%})")

    # Verify exact live rivers.flood_days() call on spent test
    live = rivers.flood_days(bc[~build], runoff[~build], fp[~build])
    live_def = rivers.flood_days(bc[~build], runoff[~build])
    et_live = off(live["days"], days[~build])
    et_def = off(live_def["days"], days[~build])
    bc_t = bc[~build] > 0.5
    cov_t = (csv_ch[~build] > 0.5) & (bc[~build] <= 0.5)
    nc_t = csv_ch[~build] <= 0.5
    print(f"  Live rivers.flood_days (with fp): spent {np.exp(np.median(et_live)):.3f} ({np.median(et_live)/np.median(et_flat):.2f}x), "
          f"in2={(et_live<np.log(2)).mean():.1%}, longest_in2={(off(live['longest'], longest[~build])<np.log(2)).mean():.1%}, "
          f"wet_year_in2={(off(live['wet_year'], wet_year[~build])<np.log(2)).mean():.1%}, winter_err={np.median(np.abs(live['winter']-winter[~build])):.3f}")
    print(f"    subsets (spent): bare_chalk>0.5={np.exp(np.median(et_live[bc_t])):.2f}x (flat {np.exp(np.median(et_flat[bc_t])):.2f}x, old {np.exp(np.median(et_old[bc_t])):.2f}x) | "
          f"covered_chalk={np.exp(np.median(et_live[cov_t])):.2f}x (old {np.exp(np.median(et_old[cov_t])):.2f}x) | "
          f"non_chalk={np.exp(np.median(et_live[nc_t])):.2f}x (flat {np.exp(np.median(et_flat[nc_t])):.2f}x)")
    print(f"  Live rivers.flood_days (default fp): spent {np.exp(np.median(et_def)):.3f} ({np.median(et_def)/np.median(et_flat):.2f}x), "
          f"in2={(et_def<np.log(2)).mean():.1%}, longest_in2={(off(live_def['longest'], longest[~build])<np.log(2)).mean():.1%}, "
          f"wet_year_in2={(off(live_def['wet_year'], wet_year[~build])<np.log(2)).mean():.1%}")

    # National Great Britain bounds check across all river pixels >= 10 km2
    km2_n = net.area_km2.astype(float)
    above = np.zeros(len(net.cell))
    np.add.at(above, net.down[net.down >= 0], km2_n[net.down >= 0])
    own = np.maximum(km2_n - above, 0.0)
    r1 = np.clip(((bounds[3] - net.y) // 1000).astype(int), 0, bchalk.shape[0] - 1)
    c1 = np.clip(((net.x - bounds[0]) // 1000).astype(int), 0, bchalk.shape[1] - 1)
    big = km2_n >= 10.0
    n_bc = (gather(net.down, own * bchalk[r1, c1]) / km2_n)[big]
    n_fp = (gather(net.down, own * fp_map[r1, c1]) / km2_n)[big]
    n_run = (net.mean * rivers.YEAR_S / (km2_n * 1e3))[big]
    dn = rivers.flood_days(n_bc, n_run, n_fp)["days"]
    qs = np.round(np.quantile(dn, [0.01, 0.1, 0.5, 0.9, 0.99]), 2)
    print(f"  National GB range (n={big.sum()} pixels >= 10 km2): min={dn.min():.2f}, [1%,10%,50%,90%,99%]={qs.tolist()}, max={dn.max():.1f} d/yr")

    # Finite-record sampling-noise floor (optional, if EA daily flows folder is provided)
    if flows_dir is not None and flows_dir.exists():
        rng = np.random.default_rng(0)
        boot_errs = []
        for r in rows:
            fp_csv = flows_dir / f"{r['id']}.csv"
            if not fp_csv.exists():
                continue
            frows = list(csv.reader(fp_csv.open()))
            yr = np.array([dt.date.fromisoformat(d).year + (dt.date.fromisoformat(d).month >= 10) for d, _ in frows])
            q = np.array([float(v) for _, v in frows])
            ys = [y_ for y_ in np.unique(yr) if (yr == y_).sum() >= 350]
            if len(ys) < 15:
                continue
            qs_y = [q[yr == y_] for y_ in ys]
            maxs = np.array([v.max() for v in qs_y])
            b0 = np.quantile(maxs, 1 - 1 / YEARS)
            d0 = np.mean([(v > b0).sum() for v in qs_y])
            idx = rng.integers(0, len(qs_y), size=(200, r["years"]))
            banks = np.quantile(maxs[idx], 1 - 1 / YEARS, axis=1)
            ds = np.array([np.mean([(qs_y[j] > banks[k]).sum() for j in idx[k]]) for k in range(200)])
            boot_errs.append(np.median(off(ds, d0)))
        be = np.array(boot_errs)
        print(f"  Sampling-noise floor ({len(be)} build/spent gauges, matched to exact record length): median log err={np.median(be):.3f} ({np.exp(np.median(be)):.3f}x)")


def main() -> None:
    lines, store = Path(sys.argv[1]), sys.argv[2]
    flows_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    net = rivers.Network.load(lines)
    m = load_manifest(store, "open")
    sf = fetch(m["bounds"], "open", store, groups=("static", "habitat")).fields
    bed = np.nan_to_num(sf["bedrock_class"]).astype(int)
    sup = np.nan_to_num(sf["superficial_class"]).astype(int)
    bchalk = bare_chalk({"bedrock_class": bed, "superficial_class": sup})
    width_section(net, sf, m["bounds"], bed, sup, bchalk)
    flood_section(net, sf, m["bounds"], bchalk, flows_dir)


if __name__ == "__main__":
    main()
