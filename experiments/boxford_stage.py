"""Building. Boxford river stages vs gravel heads (2012-02-01 to 2014-09-30, OGL v3) and seasonal
channel roughness in under_plain across six spent floodplains (boxford_stage.yaml).

uv run python experiments/boxford_stage.py HYDRAULICS_DIR GROUNDWATER_DIR STORE LINES [CLIMATE_STORE]

HYDRAULICS_DIR: unpacked UKCEH Boxford hydraulics package (doi:10.5285/4ed6f721-b23b-454e-b185-02ba54d551f0), or - to skip Part 1.
GROUNDWATER_DIR: unpacked UKCEH Boxford groundwater package (doi:10.5285/f4b8ca09-31a7-4f20-9fc1-eb35744e28d6), or - to skip Part 1.
STORE: national 1 km store with static and habitat layers (gb-v1).
LINES: 50 m national river network (britain-recorded-*.npz).
CLIMATE_STORE: optional store (local or remote URL) holding climate fields; defaults to STORE.

Contains data supplied by UK Centre for Ecology & Hydrology (© UK Centre for Ecology & Hydrology,
Open Government Licence v3). Only Boxford, 1 February 2012 through 30 September 2014, is read.
"""

from __future__ import annotations

import csv
import datetime as dt
import re
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from bare_chalk_floor import CARRI_BOXES, SETTLE, SITES, _concat_places, seasons, station_record
from flood_winters import basin
from open_floor import BANKFULL

from wold import rivers
from wold.engine import Engine, Weather
from wold.engine.params import DAYS
from wold.engine.site import read, read_cells
from wold.engine.stream import BARE_CHALK_BANKFULL, bankfull_ratio, chalk_floor, lag, under_plain
from wold.sources.ground import BEDROCK, bare_chalk
from wold.store import fetch, load_manifest

START, END = dt.date(2012, 2, 1), dt.date(2014, 9, 30)
WQS_BED_MAOD = 90.134  # Boxford_Hydraulics_Readme.docx
WEED_CUTS = (
    dt.date(2012, 5, 23),
    dt.date(2012, 11, 13),
    dt.date(2013, 5, 1),
    dt.date(2013, 7, 17),
    dt.date(2014, 5, 21),
    dt.date(2014, 7, 23),
)
# Published chalk-stream macrophyte growing season (Dawson 1978; Cotton et al. 2006):
# bare in winter (Nov-Mar), shoulder in Apr and Oct, peak in May-Sep.
WEED_SEASON = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0])


def _find_csv(root: Path, name: str) -> Path:
    found = list(root.rglob(name))
    if not found:
        raise FileNotFoundError(f"{name} not found under {root}")
    return found[0]


def _load_daily_pz(path: Path) -> dict[str, dict[dt.date, float]]:
    acc: dict[tuple[str, dt.date], list[float]] = defaultdict(lambda: [0.0, 0.0])
    with path.open(encoding="utf-8-sig") as fh:
        header = [x.strip().lower() for x in next(fh).split(",")]
        for line in fh:
            parts = line.rstrip("\n\r").split(",")
            d = dt.datetime.strptime(parts[0][:10], "%d/%m/%Y").date()
            if not (START <= d <= END):
                continue
            for col, raw in zip(header[1:], parts[1:]):
                if raw:
                    try:
                        val = float(raw)
                    except ValueError:
                        continue
                    if 88.0 < val < 93.0:
                        slot = acc[col, d]
                        slot[0] += val
                        slot[1] += 1.0
    out: dict[str, dict[dt.date, float]] = defaultdict(dict)
    for (col, d), (total, count) in acc.items():
        out[col][d] = total / count
    return out


def boxford_stage_section(hy_dir: Path, gw_dir: Path, net: rivers.Network, bed: np.ndarray, bchalk: np.ndarray, bounds: list[float]) -> None:
    pz = {}
    with _find_csv(gw_dir, "Piezometer_Datums_Ground_Levels.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pz[r["id"].strip().lower()] = dict(e=float(r["Easting"]), n=float(r["Northing"]), gnd=float(r["Ground level"]))
    G = _load_daily_pz(_find_csv(gw_dir, "Gravel_Piezometer_Logged_Heads.csv"))
    P = _load_daily_pz(_find_csv(gw_dir, "Peat_Piezometer_Logged_Heads.csv"))

    # Stage boards SB1..SB11 define the river centreline (chainage s in metres) and longitudinal profile.
    sb_coords: dict[int, tuple[float, float]] = {}
    sb_dates: dict[dt.date, dict[int, float]] = defaultdict(dict)
    with _find_csv(hy_dir, "River_Stage_Boards_Readings.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["Date"].strip():
                continue
            d = dt.datetime.strptime(r["Date"].strip(), "%d/%m/%Y").date()
            if not (START <= d <= END):
                continue
            for i in range(1, 12):
                ek, nk, sk = f"Easting SB{i}", f"Northing SB{i}", f"Stage at SB{i} mAOD"
                if r[ek].strip() and r[nk].strip() and i not in sb_coords:
                    sb_coords[i] = (float(r[ek]), float(r[nk]))
                try:
                    v = float(r[sk])
                    if 88.0 < v < 93.0:
                        sb_dates[d][i] = v
                except ValueError:
                    pass
    sbs = sorted(sb_coords)
    pts = np.array([sb_coords[i] for i in sbs])
    chain = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])

    def proj(e: float, n: float) -> tuple[float, float]:
        pt = np.array([e, n])
        best_d, best_s = 1e9, 0.0
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            ab = b - a
            t = float(np.clip(np.dot(pt - a, ab) / np.dot(ab, ab), 0.0, 1.0))
            dist = float(np.linalg.norm(pt - (a + t * ab)))
            if dist < best_d:
                best_d = dist
                best_s = float(chain[k] + t * np.linalg.norm(ab))
        return best_s, best_d

    # Continuous WQS stage, SW1..SW4 stages, and modelled Boxford river discharge.
    wqs_acc: dict[dt.date, list[float]] = defaultdict(list)
    with _find_csv(hy_dir, "River_Water_Quality_Station_Stage.csv").open(encoding="utf-8-sig") as f:
        next(f)
        for row in csv.reader(f):
            if len(row) < 4 or not row[0].strip():
                continue
            try:
                d = dt.datetime.strptime(row[0].strip()[:10], "%d/%m/%Y").date()
                v = float(row[3])
                if START <= d <= END and 88.0 < v < 93.0:
                    wqs_acc[d].append(v)
            except ValueError:
                pass
    wqs = {d: float(np.mean(v)) for d, v in wqs_acc.items()}

    sw_acc: dict[int, dict[dt.date, list[float]]] = defaultdict(lambda: defaultdict(list))
    sw_coords: dict[int, tuple[float, float]] = {}
    with _find_csv(hy_dir, "River_Stages.csv").open(encoding="utf-8-sig") as f:
        next(f)
        for row in csv.reader(f):
            for sw in range(1, 5):
                b = (sw - 1) * 4
                if b + 3 >= len(row) or not row[b].strip():
                    continue
                try:
                    d = dt.datetime.strptime(row[b].strip()[:10], "%d/%m/%Y").date()
                    v = float(row[b + 3])
                    if START <= d <= END and 88.0 < v < 93.0:
                        sw_acc[sw][d].append(v)
                        if sw not in sw_coords and row[b + 1].strip():
                            sw_coords[sw] = (float(row[b + 1]), float(row[b + 2]))
                except ValueError:
                    pass
    sw_day = {k: {d: float(np.mean(v)) for d, v in dd.items()} for k, dd in sw_acc.items()}
    sw_s = [proj(*sw_coords[k])[0] for k in (1, 2, 3, 4)]

    leat_acc: dict[dt.date, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    leat_coords: dict[int, tuple[float, float]] = {}
    with _find_csv(hy_dir, "Leat_Stage_Boards_Readings.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["Date"].strip():
                continue
            d = dt.datetime.strptime(r["Date"].strip(), "%d/%m/%Y").date()
            if not (START <= d <= END):
                continue
            for i in range(1, 7):
                ek, nk, sk = f"Easting SB{i}", f"Northing SB{i}", f"Stage at SB{i} mAOD"
                if r[ek].strip() and r[nk].strip() and i not in leat_coords:
                    leat_coords[i] = (float(r[ek]), float(r[nk]))
                try:
                    v = float(r[sk])
                    if 88.0 < v < 93.0:
                        leat_acc[d][i].append(v)
                except ValueError:
                    pass
    leat_dates = {d: {i: float(np.mean(vs)) for i, vs in bvals.items()} for d, bvals in leat_acc.items()}

    q_acc: dict[dt.date, list[float]] = defaultdict(list)
    with _find_csv(hy_dir, "Boxford_River_&_Leat_Modelled_Discharges.csv").open(encoding="utf-8-sig") as f:
        next(f)
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].strip():
                continue
            try:
                d = dt.datetime.strptime(row[0].strip()[:10], "%d/%m/%Y").date()
                v = float(row[1])
                if START <= d <= END and v > 0:
                    q_acc[d].append(v)
            except ValueError:
                pass
    q_day = {d: float(np.mean(v)) for d, v in q_acc.items()}

    adcp_q: list[float] = []
    with _find_csv(hy_dir, "River_ADCP_Stage_Discharge.csv").open(encoding="utf-8-sig") as f:
        rows_adcp = list(csv.reader(f))
        for row in rows_adcp[2:]:
            if len(row) < 3 or not row[0].strip():
                continue
            try:
                d = dt.datetime.strptime(row[0].strip()[:10], "%d/%m/%Y").date()
                v = float(row[2])
                if START <= d <= END and v > 0:
                    adcp_q.append(v)
            except ValueError:
                pass

    print("=== Part 1: Boxford river stage vs gravel & peat heads (2012-02-01 to 2014-09-30, mAOD) ===")
    common_wqs_sw1 = sorted(set(wqs) & set(sw_day[1]))
    d_wqs_sw1 = np.array([wqs[d] - sw_day[1][d] for d in common_wqs_sw1])
    sb_errs = []
    for d, bvals in sb_dates.items():
        if all(d in sw_day[k] for k in (1, 2, 3, 4)):
            ys = [sw_day[k][d] for k in (1, 2, 3, 4)]
            for i, val in bvals.items():
                si = chain[sbs.index(i)]
                if sw_s[0] <= si <= sw_s[-1]:
                    sb_errs.append(float(np.interp(si, sw_s, ys)) - val)
    sb_errs_arr = np.array(sb_errs)
    sb2_wqs = np.array([sb_dates[d][2] - wqs[d] for d in sb_dates if 2 in sb_dates[d] and d in wqs])
    print(f"  Datum checks: WQS-SW1={d_wqs_sw1.mean():+.4f}+-{d_wqs_sw1.std():.4f}m (n={len(d_wqs_sw1)}d) | SB2-WQS={sb2_wqs.mean():+.4f}+-{sb2_wqs.std():.4f}m (n={len(sb2_wqs)}) | SW1..4 vs SB2..10 MAE={np.abs(sb_errs_arr).mean():.4f}m (n={len(sb_errs_arr)})")
    leat_parts = []
    for i in sorted(leat_coords):
        sm, _ = proj(*leat_coords[i])
        diffs = []
        for d in sorted(set(leat_dates) & set(sb_dates)):
            if i not in leat_dates[d]:
                continue
            rvals = sb_dates[d]
            ks = sorted(rvals)
            xs = [chain[sbs.index(k)] for k in ks]
            if len(ks) >= 2 and xs[0] <= sm <= xs[-1]:
                diffs.append(leat_dates[d][i] - float(np.interp(sm, xs, [rvals[k] for k in ks])))
        leat_parts.append(f"SB{i} {np.mean(diffs):+.3f}m (n={len(diffs)})")
    print("  Leat vs interpolated river stage boards:", ", ".join(leat_parts))

    # Compare against wold's modelled Boxford under_plain
    row_n, col_n = np.divmod(net.cell, net.shape[1])
    per = round(1000 / rivers.RES)
    bx, by = SITES[1][1], SITES[1][2]
    r0, c0 = int((bounds[3] - by) // 1000), int((bx - bounds[0]) // 1000)
    here = np.flatnonzero((row_n // per == r0) & (col_n // per == c0))
    at = here[net.mean[here].argmax()]
    rr, cc, km2 = basin(net, bx, by)
    ch = float(np.average(bed[rr, cc] == BEDROCK.index("chalk"), weights=km2))
    bc = float(np.average(bchalk[rr, cc], weights=km2))
    qm = float(net.mean[at])
    deep = float(rivers.depth(qm, qm, net.slope[at]))
    q_mon = net.flow[at] / qm
    q_mod_mean = float(np.mean(list(q_day.values())))
    q_adcp_mean = float(np.mean(adcp_q))
    print(
        f"  wold Boxford river: Qm={qm:.3f} m3/s "
        f"(UKCEH modelled Q mean={q_mod_mean:.3f} m3/s, n={len(q_day)}d; "
        f"ADCP gauged Q mean={q_adcp_mean:.3f} m3/s, n={len(adcp_q)}), "
        f"deep={deep:.3f}m, ch={ch:.2f}, bc={bc:.2f}"
    )
    arms = (
        ("old_chalk bare", float(bankfull_ratio(ch, BANKFULL)), 1.0),
        ("bare_exp bare", float(bankfull_ratio(bc, BARE_CHALK_BANKFULL, geometric=True)), 1.0),
        ("old_chalk weed=2", float(bankfull_ratio(ch, BANKFULL)), 1.0 + ch * WEED_SEASON),
        ("bare_exp weed=2", float(bankfull_ratio(bc, BARE_CHALK_BANKFULL, geometric=True)), 1.0 + ch * WEED_SEASON),
    )
    # under_plain normalises by the supplied series mean. Use its zero-lag
    # rating directly so short, wet records cannot redefine mean flow.
    power = rivers.P["station_depth_exp"]
    matched = {}
    for lbl, r_bf, rough in arms:
        hd = under_plain(q_mon[None, None, :], [deep], 0.0, r_bf, roughness=rough)[0, 0]
        print(f"    1981-2010 climatology {lbl}: May-Sep={hd[4:9].mean():.3f}m, Dec-Feb={hd[[11,0,1]].mean():.3f}m")
        season = np.broadcast_to(rough, (12,))
        matched[lbl] = {
            d: deep * max(0., r_bf**power - (season[d.month - 1] * q / qm)**power)
            for d, q in q_day.items()
        }

    # Stage-discharge slope and summer stage residual above the winter rating curve across SW1..SW4.
    # Discharge input is the UKCEH modelled series (EA Shaw 39019 + bypass regressed to Boxford ADCP, R2=0.988).
    print("  Stilling-well winter (Dec-Feb) dh/d(ln Q_modelled) and summer (May-Sep) stage residual above winter curve:")
    sw_res = []
    for k in (1, 2, 3, 4):
        ds = sorted(set(q_day) & set(sw_day[k]))
        qv = np.array([q_day[d] for d in ds])
        hv = np.array([sw_day[k][d] for d in ds])
        wm = np.array([d.month in (12, 1, 2) for d in ds])
        sm = np.array([5 <= d.month <= 9 for d in ds])
        slope, inter = np.polyfit(np.log(qv[wm]), hv[wm], 1)
        r2 = float(np.corrcoef(np.log(qv[wm]), hv[wm])[0, 1] ** 2)
        res = float(np.mean(hv[sm] - (inter + slope * np.log(qv[sm]))))
        sw_res.append(res)
        print(f"    SW{k} (s={sw_s[k-1]:5.1f}m): winter dh/d(lnQ)={slope:.3f}m (R2={r2:.3f}, n={wm.sum()}) | S={hv[sm].mean():.3f} (Q={qv[sm].mean():.2f}) W={hv[wm].mean():.3f} (Q={qv[wm].mean():.2f}) W-S={hv[wm].mean()-hv[sm].mean():+.3f}m | S resid={res:+.3f}m")
        for lbl, depths in matched.items():
            if lbl.endswith(" bare"):
                winter = np.array([depths[d] for d in ds])[wm]
                model_slope = np.polyfit(np.log(qv[wm]), -winter, 1)[0]
                print(f"      {lbl}: slope={model_slope:.4f}, capped={np.count_nonzero(winter == 0)}")
    print(f"    Median SW1..SW4 summer stage residual above winter curve (possible backwater): {np.median(sw_res):+.3f}m (range {min(sw_res):+.3f}..{max(sw_res):+.3f}m)")

    cut_drops = []
    for c in WEED_CUTS:
        bef = [wqs[c - dt.timedelta(days=k)] for k in range(1, 4) if (c - dt.timedelta(days=k)) in wqs]
        aft = [wqs[c + dt.timedelta(days=k)] for k in range(1, 4) if (c + dt.timedelta(days=k)) in wqs]
        if bef and aft:
            cut_drops.append((c.isoformat(), float(np.mean(aft) - np.mean(bef))))
    print("  Weed-cut 3-day WQS stage drops:", [(d, round(v, 3)) for d, v in cut_drops], f"mean={np.mean([v for _, v in cut_drops]):+.3f}m")

    # Compare piezometers against adjacent river stage: (a) SW1..SW4 strictly inside, (b) SB dates, (c) full period via WQS + SB offset
    sb_off = np.array([np.mean([sb_dates[d][i] - wqs[d] for d in sb_dates if i in sb_dates[d] and d in wqs]) for i in sbs])
    for mode in ("SW1..SW4_inside", "SB_dates", "WQS_plus_SB_full"):
        gr_s_all, gr_w_all, gv_s_all, gv_w_all, dg_s_all, dg_w_all, dp_s_all, dp_w_all = ([] for _ in range(8))
        biases = {lbl: [] for lbl in matched}
        for pid in sorted(G, key=lambda x: (int(re.sub(r"\D", "", x)), x)):
            if pid not in pz:
                continue
            sm, _ = proj(pz[pid]["e"], pz[pid]["n"])
            gnd = pz[pid]["gnd"]
            p_id = pid[:-1] + "p"
            pgnd = pz[p_id]["gnd"] if p_id in pz else gnd
            if mode == "SW1..SW4_inside" and not (sw_s[0] <= sm <= sw_s[-1]):
                continue
            off = float(np.interp(sm, chain, sb_off))
            a, b, c_, d_, e_, f_, g_, h_ = ([] for _ in range(8))
            dates = sorted(G[pid]) if mode != "SB_dates" else sorted(set(G[pid]) & set(sb_dates))
            paired = []
            for day in dates:
                if day not in q_day:
                    continue
                if mode == "SW1..SW4_inside":
                    if not all(day in sw_day[k] for k in (1, 2, 3, 4)):
                        continue
                    riv = float(np.interp(sm, sw_s, [sw_day[k][day] for k in (1, 2, 3, 4)]))
                elif mode == "SB_dates":
                    bvals = sb_dates[day]
                    if len(bvals) < 8:
                        continue
                    ks = sorted(bvals)
                    xs = [chain[sbs.index(k)] for k in ks]
                    if not (xs[0] <= sm <= xs[-1]):
                        continue
                    riv = float(np.interp(sm, xs, [bvals[k] for k in ks]))
                else:
                    if day not in wqs:
                        continue
                    riv = wqs[day] + off
                if day.month in (12, 1, 2) or 5 <= day.month <= 9:
                    paired.append((day, gnd - riv))
                gh = G[pid][day]
                if 5 <= day.month <= 9:
                    a.append(gnd - riv)
                    c_.append(gh - riv)
                    e_.append(gnd - gh)
                    if day in P.get(p_id, {}):
                        g_.append(pgnd - P[p_id][day])
                elif day.month in (12, 1, 2):
                    b.append(gnd - riv)
                    d_.append(gh - riv)
                    f_.append(gnd - gh)
                    if day in P.get(p_id, {}):
                        h_.append(pgnd - P[p_id][day])
            min_s, min_w = (5, 3) if mode == "SB_dates" else (100, 50)
            if len(a) >= min_s and len(b) >= min_w:
                for lbl, depths in matched.items():
                    biases[lbl].append([
                        np.mean([depths[d] - obs for d, obs in paired if d.month in months])
                        for months in (range(5, 10), (12, 1, 2))
                    ])
                gr_s_all.append(float(np.mean(a)))
                gr_w_all.append(float(np.mean(b)))
                gv_s_all.append(float(np.mean(c_)))
                gv_w_all.append(float(np.mean(d_)))
                dg_s_all.append(float(np.mean(e_)))
                dg_w_all.append(float(np.mean(f_)))
                if g_:
                    dp_s_all.append(float(np.mean(g_)))
                if h_:
                    dp_w_all.append(float(np.mean(h_)))
        print(
            f"  {mode:18s} (n={len(gr_s_all):2d}): gnd-riv S/W={np.median(gr_s_all):+.3f}/{np.median(gr_w_all):+.3f}m | "
            f"G-riv S/W={np.median(gv_s_all):+.3f}/{np.median(gv_w_all):+.3f}m | "
            f"gnd-G S/W={np.median(dg_s_all):+.3f}/{np.median(dg_w_all):+.3f}m | "
            f"gnd-P S/W={np.median(dp_s_all):+.3f}/{np.median(dp_w_all):+.3f}m"
        )

        for lbl, values in biases.items():
            summer, winter = np.median(values, axis=0)
            print(f"    {lbl} stage deficit S/W={summer:+.5f}/{winter:+.5f}m")

    # Dry Feb-Jun 2012 drought check
    d12_gr, d12_gv, d12_dg = [], [], []
    for pid in sorted(G):
        if pid not in pz:
            continue
        sm, _ = proj(pz[pid]["e"], pz[pid]["n"])
        off = float(np.interp(sm, chain, sb_off))
        gnd = pz[pid]["gnd"]
        a, b, c_ = [], [], []
        for day, gh in G[pid].items():
            if day in wqs and dt.date(2012, 2, 1) <= day <= dt.date(2012, 6, 30):
                riv = wqs[day] + off
                a.append(gnd - riv)
                b.append(gh - riv)
                c_.append(gnd - gh)
        if len(a) >= 60:
            d12_gr.append(float(np.mean(a)))
            d12_gv.append(float(np.mean(b)))
            d12_dg.append(float(np.mean(c_)))
    print(f"  Dry Feb-Jun 2012   (n={len(d12_gr):2d}): gnd-riv={np.median(d12_gr):+.3f}m | G-riv={np.median(d12_gv):+.3f}m (IQR {np.percentile(d12_gv,25):+.3f}..{np.percentile(d12_gv,75):+.3f}) | gnd-G={np.median(d12_dg):+.3f}m")



def engine_section(store: str, climate_store: str, net: rivers.Network, sf: dict, bounds: list[float], bed: np.ndarray, bchalk: np.ndarray) -> None:
    row_n, col_n = np.divmod(net.cell, net.shape[1])
    per = round(1000 / rivers.RES)
    points = list(SITES)
    parts = [read([climate_store] * len(SITES), [(nm, x, y) for nm, x, y, _ in SITES])]
    carri_groups: dict[str, list[int]] = {}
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

    p, g = _concat_places(parts)
    h = p.habitats.index("floodplain")
    rec = station_record([q[:3] for q in points])
    ys = rec.years
    ny = len(ys)
    ann_wet = rec.pr.mean(2) / rec.pr.mean((0, 2))[None, :]
    chalk_idx = BEDROCK.index("chalk")
    through_chalk = chalk_floor(p)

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
        info.append(dict(ch=ch, bc=bc, deep=deep, q_mon=q_mon, half=500.0 * float(p.area[j, h])))

    # (name, upward, bankfull_kind, roughness_peak, scale_by, lag_months, monthly_mean)
    arms = [
        ("shut", True, None, 1.0, "ch", 0, False),
        ("chalk_springs", True, "old", 1.0, "ch", 0, False),
        ("chalk_mean3", True, "old", 1.0, "ch", 3, True),
        ("chalk_bare_exp", True, "bare", 1.0, "ch", 0, False),
        ("old_weed_1.5", True, "old", 1.5, "ch", 0, False),
        ("old_weed_2.0", True, "old", 2.0, "ch", 0, False),
        ("old_weed_3.0", True, "old", 3.0, "ch", 0, False),
        ("bare_weed_1.5", True, "bare", 1.5, "ch", 0, False),
        ("bare_weed_2.0", True, "bare", 2.0, "ch", 0, False),
        ("bare_weed_3.0", True, "bare", 3.0, "ch", 0, False),
        ("bare_bcweed_2.0", True, "bare", 2.0, "bc", 0, False),
        ("old_weed2_mean3", True, "old", 2.0, "ch", 3, True),
        ("bare_weed2_mean3", True, "bare", 2.0, "ch", 3, True),
        ("twoway_old_weed2", False, "old", 2.0, "ch", 0, False),
        ("twoway_bare_weed2", False, "bare", 2.0, "ch", 0, False),
    ]

    groups = {nm: [i] for i, (nm, *_) in enumerate(SITES)} | carri_groups
    targets = {nm: meas for nm, _, _, meas in SITES[:2]} | {nm: box[2] for nm, box in CARRI_BOXES.items()}

    print(f"\n=== Part 2: Engine comparison ({len(points)} squares, {len(arms)} arms x 4 settings) ===")
    for pet_name in ("pet", "pet_hargreaves"):
        for soil_level in ("simple", "fine"):
            print(f"\n--- PET={pet_name}, soil={soil_level} ({4 if soil_level == 'simple' else 20} steps/mo) ---")
            for arm_name, upward, bf_kind, peak, scale_by, lag_m, mmean in arms:
                is_open = bf_kind is not None
                head = np.full((ny, len(points), 12), np.inf)
                if is_open:
                    for j, inf in enumerate(info):
                        if through_chalk[j, h] > 0:
                            bf = bankfull_ratio(inf["ch"], BANKFULL) if bf_kind == "old" else bankfull_ratio(inf["bc"], BARE_CHALK_BANKFULL, geometric=True)
                            share = inf["ch"] if scale_by == "ch" else inf["bc"]
                            rough = 1.0 + share * (peak - 1.0) * WEED_SEASON
                            fl = ann_wet[:, j : j + 1] * inf["q_mon"][None, :]
                            delay = max(lag(inf["half"]), lag_m * DAYS)
                            head[:, j, :] = under_plain(fl[:, None, :], [inf["deep"]], delay, float(bf), monthly_mean=mmean, roughness=rough)[:, 0, :]
                e = Engine(replace(p, through=through_chalk if is_open else None), [soil_level], ["simple"], ["off"], cover="grass", bog=False, fen=True, held_floodplain=True, upward_floor=upward)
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
                d = np.array(depths)
                wt = np.array(wets)

                errors, row_s = {}, {}
                for nm, idxs in groups.items():
                    summer, winter, dec = seasons(d[:, idxs], ys, nm)
                    ms, mw, wet = (float(np.median(np.median(v, axis=0))) for v in (summer, winter, wt[:, idxs]))
                    row_s[nm] = (ms, mw, wet)
                    if nm in targets:
                        errors[nm] = float(np.abs(np.array([ms, mw]) - targets[nm]).mean())
                    if nm == "hunworth":
                        h09_oct = float(d[ys == 2009, idxs, 9].item())
                        h09_w = float(winter[dec == 2009].item())
                    if nm == "boxford":
                        b_s = float(summer[(ys >= 2012) & (ys <= 2014)].mean())
                        b_w = float(winter[(dec >= 2012) & (dec <= 2014)].mean())
                print(
                    f"  {arm_name:18s} | MAE6={np.mean(list(errors.values())):.6f} "
                    f"(Hun={errors['hunworth']:.4f} Box={errors['boxford']:.4f}) | "
                    f"Hun={row_s['hunworth'][0]:.2f}/{row_s['hunworth'][1]:.2f}(Oct09={h09_oct:.2f},W09={h09_w:.2f}) | "
                    f"Box={row_s['boxford'][0]:.2f}/{row_s['boxford'][1]:.2f}(12-14={b_s:.2f}/{b_w:.2f}) | "
                    f"Upav={row_s['fp_chalk'][0]:.2f}/{row_s['fp_chalk'][1]:.2f}(wet={row_s['fp_chalk'][2]:.2f})"
                )


def main() -> None:
    hy_s, gw_s, store, lines = sys.argv[1:5]
    climate_store = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else store
    net = rivers.Network.load(lines)
    m = load_manifest(store, "open")
    sf = fetch(m["bounds"], "open", store, groups=("static", "habitat")).fields
    bed = np.nan_to_num(sf["bedrock_class"]).astype(int)
    sup = np.nan_to_num(sf["superficial_class"]).astype(int)
    bchalk = bare_chalk({"bedrock_class": bed, "superficial_class": sup})
    if hy_s != "-" and gw_s != "-":
        boxford_stage_section(Path(hy_s), Path(gw_s), net, bed, bchalk, m["bounds"])
    engine_section(store, climate_store, net, sf, m["bounds"], bed, bchalk)


if __name__ == "__main__":
    main()
