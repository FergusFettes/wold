"""Building. Bare-chalk bankfull ratio and upward-only open floodplain floor (bare_chalk_floor.yaml).

uv run python experiments/bare_chalk_floor.py FLOWS STORE LINES [CLIMATE_STORE] [CARRI_DIR] [--response]

--response: compare chalk response times with the shut and unrestricted floors.
FLOWS: folder of EA daily flows (river_leak.py), or - to skip the gauge comparison.
STORE: national 1 km store with static and habitat layers (gb-v1).
LINES: 50 m national river network (britain-recorded-*.npz).
CLIMATE_STORE: optional store (local or remote URL) holding climate fields; defaults to STORE.
CARRI_DIR: optional folder holding the OGL CARRI dataset (doi:10.5285/70109fe8-a415-4aeb-8184-d82f7c334fe2).
"""

from __future__ import annotations

import csv
import datetime as dt
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from flood_winters import basin
from floods_bank import YEARS
from open_floor import BANKFULL, permeable

from wold import rivers
from wold.engine import Engine, Record, Weather
from wold.engine.params import DAYS, TEXTURES
from wold.engine.site import read, read_cells
from wold.engine.stream import BARE_CHALK_BANKFULL, bankfull_ratio, chalk_floor, lag, under_plain
from wold.sources.ground import BEDROCK, SUPERFICIAL, bare_chalk
from wold.store import fetch, load_manifest

DATA = Path(__file__).resolve().parents[1] / "checks/data"
SETTLE = 5

# Spent floodplains (all dev-panel) and bench floodplains (no measurements).
SITES = [
    ("hunworth", 606357.0, 336026.0, (0.33, 0.06)),
    ("boxford", 442879.0, 172000.0, (0.18, 0.11)),
    ("wicken", 555500.0, 270500.0, (0.33, 0.12)),
    ("fp_chalk", 413670.0, 155000.0, (np.nan, np.nan)),
    ("fp_sand", 474955.0, 409795.0, (np.nan, np.nan)),
    ("fp_clay", 515405.0, 309305.0, (np.nan, np.nan)),
]
CARRI_BOXES = {
    "Tarland": ((340, 798, 354, 810), 158, (0.90, 0.70)),
    "Robberby": ((350, 525, 366, 550), 130, (0.30, 0.15)),
    "Invercauld": ((310, 786, 324, 796), 318, (0.77, 0.64)),
    "Carlisle": ((336, 552, 350, 562), 17, (0.78, 0.37)),
}


def measured_ratio(path: Path) -> float | None:
    if not path.exists():
        return None
    rows = list(csv.reader(path.open()))
    days = [dt.date.fromisoformat(d) for d, _ in rows]
    year = np.array([d.year + (d.month >= 10) for d in days])
    q = np.array([float(v) for _, v in rows])
    good = [q[year == y] for y in np.unique(year) if (year == y).sum() >= 350]
    if len(good) < 15 or np.concatenate(good).mean() <= 0:
        return None
    return float(np.quantile([v.max() for v in good], 1 - 1 / YEARS) / np.concatenate(good).mean())


def height_of(ratio: np.ndarray) -> np.ndarray:
    r = np.asarray(ratio, float)
    return under_plain(np.ones((1, r.size, 12)), np.ones(r.size), 0.0, r)[0, :, 0]


def area_boot(region: np.ndarray, delta: np.ndarray, seeds=(1, 2, 3)) -> tuple[float, float, int, int]:
    groups = np.unique(region)
    better = sum(delta[region == g].mean() < 0 for g in groups)
    lo, hi = np.inf, -np.inf
    sums = np.bincount(region, weights=delta)
    counts = np.bincount(region)
    for seed in seeds:
        draws = np.random.default_rng(seed).choice(groups, (2000, len(groups)))
        q = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [0.05, 0.95])
        lo, hi = min(lo, float(q[0])), max(hi, float(q[1]))
    return lo, hi, int(better), int(len(groups))


def gauge_section(flows_dir: Path, net: rivers.Network, bed: np.ndarray, sup: np.ndarray, bchalk: np.ndarray) -> None:
    fg = {r["id"]: r for r in csv.DictReader((DATA / "flood_gauges.csv").open()) if r["part"] in ("build", "test")}
    fb = {r["id"]: r for r in csv.DictReader((DATA / "flood_basins.csv").open()) if r["part"] in ("build", "test")}
    chalk_idx = BEDROCK.index("chalk")
    ls_idx = BEDROCK.index("limestone")
    ss_idx = [BEDROCK.index(k) for k in ("sandstone", "conglomerate_breccia", "unconsolidated_tertiary")]
    # Historical comparison for limestone and sandstone only. Bare chalk uses TIGHT_COVER including peat.
    tight = [SUPERFICIAL.index(k) for k in ("till", "glaciolacustrine", "lacustrine", "marine_estuarine", "other_diamicton")]
    sg_idx = [SUPERFICIAL.index(k) for k in ("glaciofluvial_sand_gravel", "river_terrace", "blown_sand", "raised_beach_marine_terrace")]

    rows = []
    for gid, r in fb.items():
        if gid not in fg:
            continue
        ratio = measured_ratio(flows_dir / f"{gid}.csv")
        if ratio is None:
            continue
        try:
            rr, cc, km2 = basin(net, float(fg[gid]["easting"]), float(fg[gid]["northing"]), float(r["km2"]))
        except ValueError:
            continue
        b, s = bed[rr, cc], sup[rr, cc]
        open_s = ~np.isin(s, tight)
        rows.append((
            r["part"] == "build",
            int(gid) // 1000,
            ratio,
            float(r["chalk"]),
            float(np.average(b == chalk_idx, weights=km2)),
            float(np.average(bchalk[rr, cc], weights=km2)),
            float(np.average((b == ls_idx) & open_s, weights=km2)),
            float(np.average(np.isin(b, ss_idx) & open_s, weights=km2)),
            float(np.average(np.isin(s, sg_idx), weights=km2)),
        ))
    A = np.array(rows, float)
    build = A[:, 0].astype(bool)
    region = A[:, 1].astype(int)
    seen, csv_ch, map_ch, bc, bls, bss, sg = A[:, 2:].T
    target = height_of(seen)

    print(f"=== Part 1: flood gauges (build={build.sum()}, spent={(~build).sum()}) ===")
    for pname, mask in (("build", build), ("spent", ~build)):
        print(f"  {pname} bare_chalk bands (n, median Q1.5/Qm):")
        for lo, hi in ((0.0, 0.05), (0.05, 0.30), (0.30, 0.60), (0.60, 1.01)):
            m_ = mask & (bc >= lo) & (bc < hi)
            if m_.any():
                print(f"    [{lo:.2f}, {hi:.2f}) n={m_.sum():3d} med={np.median(seen[m_]):5.2f} (IQR {np.percentile(seen[m_], 25):.2f}-{np.percentile(seen[m_], 75):.2f})")
    print("  build bare_chalk >= 0.40:", int((build & (bc >= 0.40)).sum()), "median", round(float(np.median(seen[build & (bc >= 0.40)])), 3))
    print("  build non-chalk (<5% chalk) bare permeable rock medians:")
    nc = build & (map_ch < 0.05)
    for nm, x in (("bare_limestone", bls), ("bare_sandstone", bss), ("sand_gravel", sg)):
        vals = [f"[{lo:.2f},{hi:.2f}):{np.median(seen[nc & (x >= lo) & (x < hi)]):.2f}({(nc & (x >= lo) & (x < hi)).sum()})" for lo, hi in ((0, 0.05), (0.05, 0.3), (0.3, 0.6), (0.6, 1.01)) if (nc & (x >= lo) & (x < hi)).any()]
        print(f"    {nm:16s} " + "  ".join(vals))

    const = np.empty(len(A))
    for g in np.unique(region[build]):
        const[build & (region == g)] = np.median(target[build & (region != g)])
    const[~build] = np.median(target[build])

    preds = {
        "bankfull 5": height_of(np.full(len(A), 5.0)),
        "constant median": const,
        "old chalk (7.7->3.2)": height_of(bankfull_ratio(csv_ch, BANKFULL)),
        "bare_chalk lin (7.7->1.95)": height_of(bankfull_ratio(bc, BARE_CHALK_BANKFULL)),
        "bare_chalk exp (7.7->1.95)": height_of(bankfull_ratio(bc, BARE_CHALK_BANKFULL, geometric=True)),
    }
    err_old = np.abs(preds["old chalk (7.7->3.2)"] - target)
    for name, pred in preds.items():
        err = np.abs(pred - target)
        print(f"\n  Rule: {name}")
        for pname, mask in (("build", build), ("spent", ~build)):
            d = err[mask] - err_old[mask]
            lo, hi, bet, tot = area_boot(region[mask], d)
            c6 = mask & (csv_ch > 0.6)
            b5 = mask & (bc > 0.5)
            cov = mask & (map_ch > 0.5) & (bc <= 0.5)
            cov_s = f" cov_ch={err[cov].mean():.4f}({cov.sum()})" if cov.any() else ""
            print(f"    {pname:5s}: MAE={err[mask].mean():.4f} delta_vs_old={d.mean():+.4f} (90% {lo:+.4f} to {hi:+.4f}, {bet}/{tot} areas) | ch>0.6={err[c6].mean():.4f}({c6.sum()}) bare>0.5={err[b5].mean():.4f}({b5.sum()}){cov_s}")


def carri_section(carri_dir: Path) -> None:
    meta = {r["Header"]: r for r in csv.DictReader((carri_dir / "supporting-documents/soil_river-_hydrology_uk_riparian_observatories_metadata.csv").open(encoding="utf-8-sig")) if r["Header"]}
    codes = {"T": "Tarland", "R": "Robberby", "I": "Invercauld", "CR": "Carlisle"}
    f = csv.reader((carri_dir / "data/soil_river-_hydrology_uk_riparian_observatories_data.csv").open(encoding="utf-8-sig"))
    h = [x.strip() for x in next(f)]
    use = [i for i, x in enumerate(h) if x.split("_")[0].rstrip("0123456789") in codes and ("WT" in x or "RiverSt" in x)]
    T, V = [], []
    for r in f:
        T.append(r[0])
        V.append([float(r[i]) if i < len(r) and re.fullmatch(r"-?\d+(\.\d+)?", r[i].strip()) else np.nan for i in use])
    V = np.array(V)
    M = np.array([int(re.match(r"(\d+)[/-](\d+)[/-](\d+)", t).group(2)) for t in T])
    S, W = np.isin(M, [5, 6, 7, 8, 9]), np.isin(M, [12, 1, 2])
    riv = {h[i].split("_")[0]: V[:, k] for k, i in enumerate(use) if "RiverSt" in h[i]}
    print("\n=== Part 2: CARRI spent floodplains, hourly soil water vs river stage (m, same RTK-GPS datum) ===")
    for code, name in codes.items():
        r_st = riv[code]
        ab_s, ab_w, rs, bs, riv_s = [], [], [], [], []
        for k, i in enumerate(use):
            if "WT" not in h[i] or h[i].split("_")[0].rstrip("0123456789") != code:
                continue
            g = float(meta[h[i]]["Height_at_soil_surface"])
            wt = V[:, k]
            ok = np.isfinite(wt) & np.isfinite(r_st)
            ab_s.append(float(np.nanmean((wt - r_st)[S])))
            ab_w.append(float(np.nanmean((wt - r_st)[W])))
            riv_s.append(float(np.nanmean((g - r_st)[S])))
            rs.append(float(np.corrcoef(wt[ok], r_st[ok])[0, 1]))
            bs.append(float(np.cov(wt[ok], r_st[ok])[0, 1] / np.var(r_st[ok])))
        print(f"  {name:11s}: river below ground S={min(riv_s):.2f}..{max(riv_s):.2f} m | WT above river S={min(ab_s):+.2f}..{max(ab_s):+.2f} (med {np.median(ab_s):+.2f}), W={min(ab_w):+.2f}..{max(ab_w):+.2f} (med {np.median(ab_w):+.2f}) | r={min(rs):.2f}..{max(rs):.2f}, slope={min(bs):.2f}..{max(bs):.2f}")


def _concat_places(parts: list) -> tuple:
    p0 = parts[0][0]
    names = [n for p_, _ in parts for n in p_.names]
    area = np.concatenate([p_.area for p_, _ in parts])
    soil_depth = np.concatenate([p_.soil_depth for p_, _ in parts])
    height = np.concatenate([p_.height for p_, _ in parts])
    wetness = np.concatenate([p_.wetness for p_, _ in parts])
    texture = np.concatenate([p_.texture for p_, _ in parts])
    bog = np.concatenate([p_.bog for p_, _ in parts])
    fen = np.concatenate([p_.fen for p_, _ in parts])
    sea = np.concatenate([p_.sea for p_, _ in parts]) if all(p_.sea is not None for p_, _ in parts) else None
    rock = [r for p_, _ in parts for r in (p_.rock or [])]
    p = replace(p0, names=names, area=area, soil_depth=soil_depth, height=height, wetness=wetness, texture=texture, bog=bog, fen=fen, sea=sea, rock=rock)
    g = {k: np.concatenate([g_[k] for _, g_ in parts]) for k in ("tas", "pr", "pet", "pet_hargreaves", "rock", "cover")}
    return p, g


def seasons(depth, years, site):
    """Annual means per square. A winter belongs to its December year."""
    first = 4 if site == "boxford" or site in CARRI_BOXES else 5
    summer = depth[..., first:9].mean(axis=-1)
    starts = np.flatnonzero(np.diff(years) == 1)
    winter = (depth[starts, ..., 11] + depth[starts + 1, ..., :2].sum(axis=-1)) / 3
    return summer, winter, years[starts]


def station_record(points):
    # Nearest build-well weather station in wells.npz (build rows only)
    wz = np.load(DATA / "wells.npz")
    wcsv = {r["id"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader((DATA / "wells.csv").open()) if r["part"] == "build"}
    st_xy = {}
    for wid, st in zip(wz["id"], wz["weather"], strict=True):
        if wid in wcsv and int(st) not in st_xy:
            st_xy[int(st)] = wcsv[wid]
    st_ids = [min(st_xy, key=lambda s: (st_xy[s][0] - x) ** 2 + (st_xy[s][1] - y) ** 2) for _, x, y in points]
    ys = wz["years"]
    return Record(ys, wz["year_tas"][:, st_ids, :], wz["year_pr"][:, st_ids, :], wz["year_pet"][:, st_ids, :])


def engine_section(store: str, climate_store: str, net: rivers.Network, sf: dict, bounds: list[float], bed: np.ndarray, bchalk: np.ndarray, *, response_only=False) -> None:
    row_n, col_n = np.divmod(net.cell, net.shape[1])
    per = round(1000 / rivers.RES)
    points = list(SITES)
    parts = [read([climate_store] * len(SITES), [(nm, x, y) for nm, x, y, _ in SITES])]
    carri_groups: dict[str, list[int]] = {}
    # Include ALL floodplain squares in each CARRI box at site elevation (as in silt_water.py), fetched one box per call
    for name, ((x0, y0, x1, y1), high, meas) in CARRI_BOXES.items():
        box_b = [x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0]
        r0, r1 = int((bounds[3] - y1 * 1000) // 1000), int((bounds[3] - y0 * 1000) // 1000)
        c0, c1 = int((x0 * 1000 - bounds[0]) // 1000), int((x1 * 1000 - bounds[0]) // 1000)
        el = sf["elevation"][r0:r1, c0:c1]
        fp = np.nan_to_num(sf["site_fraction[class]"][r0:r1, c0:c1, 2])
        rr, cc = np.nonzero((np.abs(el - high) <= 15) & (fp > 0.05))
        keep_r, keep_c, idxs = [], [], []
        for i_, j_ in zip(rr, cc, strict=True):
            x = (c0 + int(j_)) * 1000 + 500.0
            y = bounds[3] - (r0 + int(i_)) * 1000 - 500.0
            gr, gc = int((bounds[3] - y) // 1000), int((x - bounds[0]) // 1000)
            if np.any((row_n // per == gr) & (col_n // per == gc)):
                idxs.append(len(points))
                points.append((f"{name}_{i_}_{j_}", x, y, meas))
                keep_r.append(int(i_))
                keep_c.append(int(j_))
        parts.append(read_cells(climate_store, box_b, keep_r, keep_c))
        carri_groups[name] = idxs

    print(f"\n=== Part 3: Engine runs across {len(SITES)} named sites + {len(points) - len(SITES)} CARRI floodplain squares ===")
    print("  CARRI square counts:", {k: len(v) for k, v in carri_groups.items()})
    p, g = _concat_places(parts)
    h = p.habitats.index("floodplain")

    rec = station_record([q[:3] for q in points])
    ys = rec.years
    ny = len(ys)
    ann_wet = rec.pr.mean(2) / rec.pr.mean((0, 2))[None, :]

    # Precompute basin chalk, bare_chalk, river depth, monthly flow curve
    chalk_idx = BEDROCK.index("chalk")
    info = []
    for j, (name, x, y, _) in enumerate(points):
        r0, c0 = int((bounds[3] - y) // 1000), int((x - bounds[0]) // 1000)
        here = np.flatnonzero((row_n // per == r0) & (col_n // per == c0))
        at = here[net.mean[here].argmax()]
        rr, cc, km2 = basin(net, x, y)
        ch = float(np.average(bed[rr, cc] == chalk_idx, weights=km2))
        bc = float(np.average(bchalk[rr, cc], weights=km2))
        deep = float(rivers.depth(net.mean[at], net.mean[at], net.slope[at]))
        q_mon = net.flow[at] / max(float(net.mean[at]), 1e-9)
        perm = permeable(str(g["rock"][j]), str(g["cover"][j]))
        info.append(dict(ch=ch, bc=bc, deep=deep, q_mon=q_mon, perm=perm, half=500.0 * float(p.area[j, h])))

    limits = {f"tight_{rate}": rate for rate in (0, 0.2, 1, 5)}
    gaps = {f"gap_{share}": share for share in (0.01, 0.03, 0.1, 0.3)}
    response = {f"mean_{months}": months * DAYS for months in (0, 1, 3, 6)}
    for pet_name in ("pet", "pet_hargreaves"):
        for soil_level in ("simple", "fine"):
            print(f"\n--- PET={pet_name}, soil={soil_level} ({4 if soil_level == 'simple' else 20} steps/mo) ---")
            arms = [
                ("shut", False, None),
                ("two_way_old_chalk", False, lambda i: bankfull_ratio(i["ch"], BANKFULL)),
                ("two_way_bare_lin", False, lambda i: bankfull_ratio(i["bc"], BARE_CHALK_BANKFULL)),
                ("two_way_bare_exp", False, lambda i: bankfull_ratio(i["bc"], BARE_CHALK_BANKFULL, geometric=True)),
                ("chalk_springs", True, lambda i: bankfull_ratio(i["ch"], BANKFULL)),
                ("upward_old_chalk", True, lambda i: bankfull_ratio(i["ch"], BANKFULL)),
                ("upward_bare_lin", True, lambda i: bankfull_ratio(i["bc"], BARE_CHALK_BANKFULL)),
                ("upward_bare_exp", True, lambda i: bankfull_ratio(i["bc"], BARE_CHALK_BANKFULL, geometric=True)),
            ]
            arms.extend((name, True, lambda i: bankfull_ratio(i["ch"], BANKFULL)) for name in (*limits, *gaps))
            if response_only:
                arms = [a for a in arms if a[0] in ("shut", "chalk_springs")]
                arms.extend((name, True, lambda i: bankfull_ratio(i["ch"], BANKFULL)) for name in response)
            for arm_name, upward, bf_fn in arms:
                is_open = bf_fn is not None
                through = np.zeros(p.area.shape)
                head = np.full((ny, len(points), 12), np.inf)
                if is_open:
                    for j, inf in enumerate(info):
                        if inf["perm"] and p.area[j, h] > 0:
                            fl = ann_wet[:, j : j + 1] * inf["q_mon"][None, :]
                            delay = max(lag(inf["half"]), response.get(arm_name, 0))
                            head[:, j, :] = under_plain(fl[:, None, :], [inf["deep"]], delay, float(bf_fn(inf)), monthly_mean=arm_name in response)[:, 0, :]
                            through[j, h] = TEXTURES[str(p.texture[j, h])][2]
                if arm_name == "chalk_springs" or arm_name in response:
                    through = chalk_floor(p)
                elif arm_name in limits:
                    through = chalk_floor(p, cover=g["cover"], tight_mm=limits[arm_name])
                elif arm_name in gaps:
                    through = chalk_floor(p, cover=g["cover"], tight_mm=1, open_share=gaps[arm_name])
                e = Engine(replace(p, through=through if is_open else None), [soil_level], ["simple"], ["off"], cover="grass", bog=False, fen=True, held_floodplain=True, upward_floor=upward)
                w = Weather(g["tas"], g["pr"], g[pet_name], rec, np.arange(ny)[None], np.zeros(1, int), ["simple"])
                depths, wets = [], []
                for y in range(-SETTLE, ny):
                    jy = max(y, y % SETTLE)
                    c = w.year(jy) | ({"head": head[None, jy]} if is_open else {})
                    out = e.year(c)
                    if y >= 0:
                        depths.append(out["water_depth"][0, :, h])
                        wets.append(out["wetness"][0, :, h])
                assert float(np.abs(e.residual()).max()) < 1e-7
                d = np.array(depths)  # (ny, places, 12)
                wt = np.array(wets)   # (ny, places)

                # Summarize 6 spent floodplains (Hunworth, Boxford, + medians of 4 CARRI boxes), Wicken, and 3 bench floodplains
                errors = {}
                row_s = {}
                groups = {nm: [i] for i, (nm, *_) in enumerate(SITES)} | carri_groups
                targets = {nm: meas for nm, _, _, meas in SITES[:2]}
                targets.update({nm: box[2] for nm, box in CARRI_BOXES.items()})
                for nm, idxs in groups.items():
                    summer, winter, dec = seasons(d[:, idxs], ys, nm)
                    ms, mw, wet = (float(np.median(np.median(v, axis=0))) for v in (summer, winter, wt[:, idxs]))
                    row_s[nm] = (ms, mw, wet)
                    if nm in targets:
                        errors[nm] = np.abs(np.array([ms, mw]) - targets[nm]).mean()
                    if nm == "hunworth":
                        h09_oct = float(d[ys == 2009, idxs, 9].item())
                        h09_w = float(winter[dec == 2009].item())
                    if nm == "boxford":
                        b_s = summer[(ys >= 2012) & (ys <= 2014)].mean()
                        b_w = winter[(dec >= 2012) & (dec <= 2014)].mean()
                print("    site MAE", " ".join(f"{nm}={err:.5f}" for nm, err in errors.items()))
                print(
                    f"  {arm_name:20s} | MAE6={np.mean(list(errors.values())):.6f} | "
                    f"Hun S/W={row_s['hunworth'][0]:.2f}/{row_s['hunworth'][1]:.2f} Oct09={h09_oct:.2f} W09={h09_w:.2f} | "
                    f"Box S/W={row_s['boxford'][0]:.2f}/{row_s['boxford'][1]:.2f} Box12-14={b_s:.2f}/{b_w:.2f} | Wic={row_s['wicken'][0]:.2f}/{row_s['wicken'][1]:.2f} | "
                    f"Upav={row_s['fp_chalk'][0]:.2f}/{row_s['fp_chalk'][1]:.2f}(wet={row_s['fp_chalk'][2]:.2f}) | "
                    f"Tar={row_s['Tarland'][0]:.2f}/{row_s['Tarland'][1]:.2f} Rob={row_s['Robberby'][0]:.2f}/{row_s['Robberby'][1]:.2f} "
                    f"Inv={row_s['Invercauld'][0]:.2f}/{row_s['Invercauld'][1]:.2f} Carl={row_s['Carlisle'][0]:.2f}/{row_s['Carlisle'][1]:.2f}"
                )


def main() -> None:
    args = [arg for arg in sys.argv[1:] if arg != "--response"]
    flows_dir, store, lines = Path(args[0]), args[1], args[2]
    climate_store = args[3] if len(args) > 3 and args[3] != "-" else store
    carri_dir = Path(args[4]) if len(args) > 4 else None
    net = rivers.Network.load(lines)
    m = load_manifest(store, "open")
    sf = fetch(m["bounds"], "open", store, groups=("static", "habitat")).fields
    bed = np.nan_to_num(sf["bedrock_class"]).astype(int)
    sup = np.nan_to_num(sf["superficial_class"]).astype(int)
    bchalk = bare_chalk({"bedrock_class": bed, "superficial_class": sup})
    if sys.argv[1] != "-":
        gauge_section(flows_dir, net, bed, sup, bchalk)
    if carri_dir is not None and carri_dir.exists():
        carri_section(carri_dir)
    engine_section(store, climate_store, net, sf, m["bounds"], bed, bchalk, response_only="--response" in sys.argv)


if __name__ == "__main__":
    main()
