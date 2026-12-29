"""Bog initiation timing, peat depth, and spatial map under asymptotic soil clogging (Maier & van Meerveld 2021)
and 5-part lateral paludification spread (Juselius-Rajamaki et al. 2023), using library settings in `wold.history.peat.bogs` (bog_starts.yaml).

uv run python experiments/bog_starts.py grow IN.npz STORE OUT.npz PROCESSES SEEDS ARM ... [squares=N]
    SEEDS as 0,1,2; ARM is CLOG:SPREAD:CLAY (e.g. exp:off:all, asymp:off:all, asymp:on:all, exp:off:notill, asymp:off:notill, asymp:on:notill)
uv run python experiments/bog_starts.py score IN.npz STORE WAYS.npz COUNTRIES.geojson OUT.npz [REF_HD.npz]

Reads ONLY building parts (`part == "build"` of peat_bases_split.csv for coordinates only, `part == 1` of peat_map.npz and peat_depth.npz).
No test or sealed data is read."""

import csv
from concurrent.futures import ProcessPoolExecutor
import gc
from pathlib import Path
import sys
import time

import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import tight_leak
from finer_peat import right
from pyproj import Transformer

from wold.engine import Places
from wold.engine.held import PERCH_DEPTH_M
from wold.engine.params import COVER_TEXTURE, ROCK_TEXTURE
from wold.history import nation, peat
from wold.history.guard import BRITAIN, LAID, before
from wold.sources.ground import BEDROCK, DRIFT_UNITS, SUPERFICIAL, flows
from wold.store import fetch

ROOT = Path(__file__).parents[1]
CLAYEY_ALL = ("till", "glaciolacustrine", "marine_estuarine", "lacustrine", "other_diamicton")
CLAYEY_NOTILL = ("glaciolacustrine", "marine_estuarine", "lacustrine")
SAND = dict(sand=92, loamy_sand=82, sandy_loam=58, loam=43, silt_loam=17, sandy_clay_loam=58, clay_loam=32, silty_clay_loam=10, sandy_clay=52, silty_clay=6, clay=22)

# Committed empirical CDF of the 14 build places from experiments/bog_mark_time.txt
EMP_AGES = np.array([11000, 10000, 9000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000])
EMP_CDF = np.array([0.00, 0.00, 0.00, 0.29, 0.36, 0.43, 0.64, 0.79, 0.93, 1.00, 1.00])
MIDDLE = peat.START - 50 - 100 * np.arange(peat.START // 100)
NONE_M = 0.01
SLOPE_BINS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 90))


def _parse(arm: str):
    clog, spread, clay = arm.split(":")
    assert clog in ("exp", "asymp") and spread in ("off", "on") and clay in ("all", "notill")
    return clog, spread == "on", clay


def around(at, x, y):
    grid = np.full((at[:, 0].max() + 3, at[:, 1].max() + 3), -1)
    grid[at[:, 0], at[:, 1]] = np.arange(len(at))
    row, col = 1229 - y.astype(int) // 1000, x.astype(int) // 1000
    return np.stack([grid[row + i, col + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 1)


def start_age(series):
    """Same start rule as experiments/bog_mark.py: middle year of first century >= BOG_M after last < NONE_M, if >= BOG_M today."""
    k = np.arange(len(series))[:, None]
    last = np.where(series < NONE_M, k, -1).max(0)
    first = ((series >= peat.BOG_M) & (k > last)).argmax(0)
    return np.where(series[-1] >= peat.BOG_M, MIDDLE[first].astype(float), np.nan)


def _one(args):
    path, s, way, drain, pslope, there, tight_m, hill_m, clayey_flag, fines, lat, arm, seed = args
    clog, spread_on, _ = _parse(arm)
    n, m = len(s), way.shape[1]
    with np.load(path) as z:
        p_all, at_fn = nation.take(z, s)

    w_f = np.where(there, way, 100.0).ravel()
    tan_f = np.where(there, drain * way, 0.0).ravel()
    tg_f = tight_m.ravel()
    pm_f = ((~tight_m) & hill_m).ravel()
    p_rep = Places(
        [str(i) for i in range(n * m)],
        ["lower_slope"],
        np.repeat(p_all.area, m, 0),
        np.repeat(p_all.soil_depth, m, 0),
        np.repeat(p_all.height, m, 0),
        np.repeat(p_all.wetness, m, 0),
        np.repeat(p_all.texture, m, 0),
        bog=np.zeros(n * m, bool),
        to_channel=w_f,
        slope=tan_f[:, None],
        tight=tg_f[:, None],
        perch=np.where(pm_f, PERCH_DEPTH_M, 0.0)[:, None],
        perch_leak=np.where(pm_f, 0.2, 0.0)[:, None],
    )
    clay_f = np.repeat(clayey_flag, m)

    spread_kw = {}
    if spread_on:
        slope_deg = np.degrees(np.arctan(np.where(there, pslope, 0.0)))
        rate = peat.creep_rate(slope_deg, fines[:, None], lat[:, None])
        step = np.full((n, m), peat.CREEP_FLOOR_M)
        dw = np.maximum(way[:, :-1] - way[:, 1:], peat.CREEP_FLOOR_M)
        step[:, 1:] = np.where(np.isfinite(dw), dw, peat.CREEP_FLOOR_M)
        eligible = there & (tight_m | hill_m)
        spread_kw = dict(spread_parts=m, spread_rate=rate.ravel(), spread_step=step.ravel(), spread_on=eligible.ravel())

    clogs = peat.CLOG_ASYMP_YR if clog == "asymp" else peat.CLOG_YR
    clog_ratio = peat.CLOG_RATIO if clog == "asymp" else 0.0
    bog, lost = peat.bogs(
        p_rep,
        lambda age: {k: np.repeat(v[1:2] if k == "pet" else v, m, axis=-2) for k, v in at_fn(age).items()},
        1,
        seed=seed,
        washes=peat.WASHED,
        warmest=peat.BLANKET_WARMEST,
        side_k=peat.HILL_K,
        clogs=clogs,
        clog_ratio=clog_ratio,
        clayey=clay_f,
        **spread_kw,
        **nation.month(20),
    )
    assert lost < 1e-6 and np.isfinite(bog).all()
    res = bog[:, 0].reshape(len(bog), n, m).astype("f4")
    res[:, ~there] = 0.0
    return res


def grow(path, store, out, processes, seeds, *arms):
    t0 = time.time()
    few = [int(a.split("=")[1]) for a in arms if a.startswith("squares=")]
    arms, seeds = [a for a in arms if "=" not in a], [int(v) for v in seeds.split(",")]

    with np.load(path) as z:
        at_all = z["at"]
        pr_all = z["k_pr"].sum(1).astype(float)
        sun_all = z["k_sun"].sum(1).astype(float)
        to_ch_all = z["p_to_channel"].astype(float)

    # 1. Build map squares (7,971 from peat_sample.PICKED, or subset if squares=N)
    q_pick = np.load(peat_sample.PICKED)
    s_map = q_pick["square"]
    if few:
        pick = np.sort(np.random.default_rng(1).permutation(len(s_map))[: few[0]])
        s_map = s_map[pick]
    # 2. Build basal-date 3x3 neighborhood squares (coordinates only, part == 'build')
    deal = [q for q in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv")) if q["part"] == "build"]
    base = around(at_all, np.array([float(q["x"]) for q in deal]), np.array([float(q["y"]) for q in deal]))
    s_base = np.unique(base[base >= 0])
    # 3. Build peat-depth probe squares (part == 1)
    pd_raw = np.load(ROOT / "checks/data/peat_depth.npz")
    on_p = (pd_raw["part"] == 1) & np.isfinite(pd_raw["depth"])
    grid = np.full((1230, 660), -1)
    grid[at_all[:, 0], at_all[:, 1]] = np.arange(len(at_all))
    s_probe = np.unique(grid[1229 - (pd_raw["y"][on_p] // 1000).astype(int), (pd_raw["x"][on_p] // 1000).astype(int)])
    s_probe = s_probe[s_probe >= 0]

    s_all = np.unique(np.r_[s_map, s_base, s_probe])
    r, c = at_all[s_all].T
    f = before(store)
    ft = tight_leak.ground(store)
    parts_f = fetch(BRITAIN, "open", store, groups=("parts",)).fields
    elev = fetch(BRITAIN, "open", store).fields["elevation"][r, c]
    way = parts_f["part_to_hollow"][r, c].astype(float)
    drain = parts_f["part_drain"][r, c].astype(float)
    pslope = parts_f["part_slope"][r, c].astype(float)
    there = np.isfinite(way) & np.isfinite(drain)

    rock_idx = np.nan_to_num(f["bedrock_class"][r, c]).astype(int)
    drift_idx = np.nan_to_num(f["superficial_class"][r, c]).astype(int)
    clay_map = {
        "all": np.isin(drift_idx, [SUPERFICIAL.index(k) for k in CLAYEY_ALL]),
        "notill": np.isin(drift_idx, [SUPERFICIAL.index(k) for k in CLAYEY_NOTILL]),
    }

    ru = np.nan_to_num(ft["rock_unit"][r, c]).astype(int)
    du = np.nan_to_num(ft["drift_unit"][r, c]).astype(int)
    du_c = np.where(np.isin(du, [DRIFT_UNITS.index(v) for v in LAID]), 0, du)
    own, below, down = flows(ru, du_c)
    fall = np.where(there, pslope, 0.0) / (2 * to_ch_all[s_all][:, None])
    spare_sun = (pr_all[s_all] - sun_all[s_all]) / 365.25
    tight_m = (1000 * (own[:, None] * fall + np.minimum(below[:, None] * fall, down[:, None])) < spare_sun[:, None]) & there
    hill_m = np.broadcast_to((np.nan_to_num(elev) >= peat_sample.HILL_M)[:, None], there.shape) & there

    # Exact skip of squares that have no floor anywhere OR never cool below BLANKET_WARMEST in any Holocene century
    with np.load(path) as z:
        _, at_fn = nation.take(z, s_all)
    ever_cool = np.zeros(len(s_all), bool)
    for age in range(peat.START, 0, -100):
        ever_cool |= at_fn(age)["tas"].max(-1) <= peat.BLANKET_WARMEST
    # Always simulate all base and probe squares too for complete verification
    active = ((tight_m | hill_m).any(1) & ever_cool) | np.isin(s_all, s_base) | np.isin(s_all, s_probe)
    act_i = np.flatnonzero(active)
    print(f"Total union squares: {len(s_all):,} (map {len(s_map):,}, base {len(s_base)}, probe {len(s_probe)}); active to simulate: {len(act_i):,}", flush=True)

    x_sq, y_sq = at_all[s_all, 1] * 1000 + 500.0, (1229 - at_all[s_all, 0]) * 1000 + 500.0
    lat_sq = Transformer.from_crs(27700, 4326, always_xy=True).transform(x_sq, y_sq)[1]
    fines_sq = np.array([100 - SAND[COVER_TEXTURE.get(SUPERFICIAL[d]) or ROCK_TEXTURE[BEDROCK[b]]] for d, b in zip(drift_idx, rock_idx, strict=True)], float)

    map_pos = np.searchsorted(s_all, s_map)
    base_pos = np.searchsorted(s_all, s_base)
    probe_pos = np.searchsorted(s_all, s_probe)
    at_map = at_all[s_map].copy()
    del f, ft, parts_f, elev, at_all, pr_all, sun_all, to_ch_all, own, below, down, fall, spare_sun, at_fn, pd_raw, grid
    gc.collect()

    m = way.shape[1]
    map_depth = np.zeros((len(seeds), len(arms), len(s_map), m), "f4")
    map_start = np.full((len(seeds), len(arms), len(s_map), m), -1, "i2")
    base_series = np.zeros((len(seeds), len(arms), peat.START // 100, len(s_base), m), "f4")
    probe_depth = np.zeros((len(seeds), len(arms), len(s_probe), m), "f4")

    bits = np.array_split(np.random.default_rng(0).permutation(act_i), max(1, len(act_i) // 60))
    with ProcessPoolExecutor(int(processes)) as pool:
        for a, seed in enumerate(seeds):
            ts = time.time()
            jobs = [(n_i, b) for n_i in range(len(arms)) for b in bits]
            arg_list = [
                (path, s_all[b], way[b], drain[b], pslope[b], there[b], tight_m[b], hill_m[b], clay_map[_parse(arms[n_i])[2]][b], fines_sq[b], lat_sq[b], arms[n_i], seed)
                for n_i, b in jobs
            ]
            # Accumulate per-arm buffers for this seed
            cur_end = np.zeros((len(arms), len(s_all), m), "f4")
            cur_st = np.full((len(arms), len(s_all), m), -1, "i2")
            base_lookup = np.full(len(s_all), -1)
            base_lookup[base_pos] = np.arange(len(s_base))
            for (n_i, b), res in zip(jobs, pool.map(_one, arg_list), strict=True):
                cur_end[n_i, b] = res[-1]
                st = start_age(res.reshape(len(res), -1)).reshape(len(b), m)
                cur_st[n_i, b] = np.where(np.isfinite(st), st, -1).astype("i2")
                bi = base_lookup[b]
                in_b = bi >= 0
                if in_b.any():
                    base_series[a, n_i][:, bi[in_b], :] = res[:, in_b, :]

            map_depth[a] = cur_end[:, map_pos]
            map_start[a] = cur_st[:, map_pos]
            probe_depth[a] = cur_end[:, probe_pos]

            np.savez_compressed(
                out,
                arms=np.array(arms),
                seeds=np.array(seeds[: a + 1]),
                s_map=s_map,
                at_map=at_map,
                s_base=s_base,
                s_probe=s_probe,
                map_depth=map_depth[: a + 1],
                map_start=map_start[: a + 1],
                base_series=base_series[: a + 1],
                probe_depth=probe_depth[: a + 1],
            )
            print(
                f"seed {seed} done in {time.time() - ts:.0f} s; % active map fifths >=0.1m:",
                {arm: round(100 * float((map_depth[a, n_i] >= peat.BOG_M).mean()), 2) for n_i, arm in enumerate(arms)},
                flush=True,
            )
    print(f"All {len(seeds)} seeds done in {time.time() - t0:.0f} s", flush=True)


def score(path, store, ways, countries, out, ref_hd=""):
    z = np.load(out)
    arms, seeds = z["arms"].tolist(), z["seeds"].tolist()
    with np.load(path) as v:
        at_all = v["at"]
        cool_all = v["k_tas"].max(1) <= peat.BLANKET_WARMEST

    # --- 1. TIMING ON 14 BUILD PLACES (27 BUILD BASES, COMMITTED EMPIRICAL CDF) ---
    deal = [q for q in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv")) if q["part"] == "build"]
    base = around(at_all, np.array([float(q["x"]) for q in deal]), np.array([float(q["y"]) for q in deal]))
    place = np.array([int(q["place"]) for q in deal])
    names = np.unique(place)
    s_base = z["s_base"]
    idx_b = np.searchsorted(s_base, np.maximum(base, 0))
    land = (base >= 0).sum(1)

    print("=== 1. TIMING ON 14 BUILD PLACES (27 BUILD BASES, MIDDLE FIFTH part=2) ===")
    print(f"{'arm':18s} {'sd':>2} {'n0':>2} {'sh9':>4} {'med':>5} {'gap':>4} {'W1':>5} {'dep':>5}  " + " ".join(f"{a//1000:3d}k" for a in EMP_AGES))
    print(f"{'EMPIRICAL BASES':18s} {'-':>2} {'0':>2} {'-':>4} {'5500':>5} {'0.00':>4} {'0':>5} {'0.65m':>5}  " + " ".join(f"{v:4.2f}" for v in EMP_CDF))
    for n_i, arm in enumerate(arms):
        for a, seed in enumerate(seeds):
            ser = z["base_series"][a, n_i, :, :, 2]  # middle fifth
            st = start_age(ser)
            nine = np.where(base >= 0, st[idx_b], np.nan)
            has = ~np.isnan(nine)
            run_b = np.array([np.median(v[k]) if k.any() else 0.0 for v, k in zip(nine, has, strict=True)])
            mine = np.array([run_b[place == p_id].mean() for p_id in names])
            no0 = int((np.array([has[place == p_id].any() for p_id in names]) == 0).sum())
            sh9 = float(np.mean([np.mean(has[place == p_id].sum(1) / land[place == p_id]) for p_id in names]))
            cdf = np.array([np.mean(mine >= ag) for ag in EMP_AGES])
            gap = float(np.abs(cdf - EMP_CDF).max())
            w1 = float(np.abs(cdf - EMP_CDF).sum() * 1000.0)
            on_b = z["base_series"][a, n_i, -1] >= peat.BOG_M
            dep_b = float(np.median(z["base_series"][a, n_i, -1][on_b])) if on_b.any() else 0.0
            print(f"{arm:18s} {seed:2d} {no0:2d} {sh9:4.2f} {np.median(mine):5.0f} {gap:4.2f} {w1:5.0f} {dep_b:4.2f}m  " + " ".join(f"{v:4.2f}" for v in cdf))

    # --- 2. BUILD PEAT DEPTH PROBES (part == 1, 647 probes) ---
    pd_raw = np.load(ROOT / "checks/data/peat_depth.npz")
    pm = np.load(pan_nation.PEAT)
    on_p = (pd_raw["part"] == 1) & np.isfinite(pd_raw["depth"])
    px, py, pdepth = pd_raw["x"][on_p], pd_raw["y"][on_p], pd_raw["depth"][on_p]
    pr_r, pr_c = 1229 - (py // 1000).astype(int), (px // 1000).astype(int)
    grid = np.full((1230, 660), -1)
    grid[at_all[:, 0], at_all[:, 1]] = np.arange(len(at_all))
    psq = grid[pr_r, pr_c]
    elev_all = fetch(BRITAIN, "open", store).fields["elevation"]
    p_elev = elev_all[pr_r, pr_c]
    p_mapped = pm["percent"][pr_r, pr_c] >= 50
    hill_mapped = (psq >= 0) & (p_elev >= 10) & p_mapped & (pdepth >= 0.1)
    s_probe = z["s_probe"]
    p_pos = np.searchsorted(s_probe, psq[hill_mapped])
    print(f"\n=== 2. BUILD PEAT DEPTH PROBES (mapped hills >=10m, depth>=0.1m, n={hill_mapped.sum()} probes) ===")
    print(f"  probed depth: median {np.median(pdepth[hill_mapped]):.2f} m, IQR {np.percentile(pdepth[hill_mapped], [25, 75]).round(2).tolist()}")
    for n_i, arm in enumerate(arms):
        meds, iqr25, iqr75 = [], [], []
        for a in range(len(seeds)):
            d5 = z["probe_depth"][a, n_i, p_pos]  # (n_probes, 5)
            # mean depth across boggy fifths (or middle fifth) for each probe square
            has_bog = d5 >= peat.BOG_M
            sq_med = np.array([np.median(row[ok]) if ok.any() else np.nan for row, ok in zip(d5, has_bog, strict=True)])
            ok_sq = np.isfinite(sq_med)
            meds.append(float(np.median(sq_med[ok_sq])))
            iqr25.append(float(np.percentile(sq_med[ok_sq], 25)))
            iqr75.append(float(np.percentile(sq_med[ok_sq], 75)))
        print(f"  {arm:18s}: median {[round(v, 2) for v in meds]} m, IQR [{np.mean(iqr25):.2f}, {np.mean(iqr75):.2f}] (boggy squares {ok_sq.sum()}/{len(ok_sq)})")

    # --- 3. NATIONAL BUILD PEAT MAP (7,971 squares, part == 1) ---
    g = pit_layer.Ground(path, store, ways, countries)
    if len(z["s_map"]) != len(g.at):
        print(f"\nSkipping full 7,971-square map score (file has {len(z['s_map'])} squares).")
        return
    assert (z["at_map"] == g.at).all()
    rm, cm = g.at.T
    assert (pm["part"][rm, cm] == 1).all()
    peaty, ok = (pm["percent"][rm, cm] >= 50).astype(float), ~peat_deep.shut(g.at)
    eng, wales = (w & ok for w in peat_deep.england(g.at, countries))
    d_epm = np.load(peat_deep.OUT)
    where = {tuple(w): n for n, w in enumerate(d_epm["at"])}
    row = np.array([where.get(tuple(w), -1) for w in g.at])
    deep = np.where(eng, (row >= 0) & (d_epm["share"][row, list(peat_deep.CUTS).index(peat_deep.DEEP)] >= 0.5), peaty).astype(float)
    parts = {
        "all": (np.ones(len(rm), bool), peaty, peat.BOG_M),
        "Scotland": (g.regions["Scotland"], peaty, peat.BOG_M),
        "E&W deep": (eng | wales, deep, peat_deep.DEEP),
        "England deep": (eng, deep, peat_deep.DEEP),
        "Wales deep": (wales, deep, peat_deep.DEEP),
    }
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(300)]
    cool = cool_all[z["s_map"]]
    cold = {k: np.where(cool, w, w - 1e5) for k, w in (("wet", g.wet), ("drained", g.drained))}
    lead = lambda b, t, i, by: float(np.subtract(*right(b[i], t[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    deg = np.degrees(np.arctan(g.tan))

    def bog_share(depth5, cut):
        on = (depth5 >= cut).astype(float)
        lies = np.where(g.tight[1], on, np.where(g.high, g.held * on, 0.0))
        return (lies * g.there).mean(1) * g.free

    # Reference arm 0 (`exp:off:all`) for paired deltas over the same 50 km block draws
    base_shares = {a: bog_share(z["map_depth"][a, 0], peat.BOG_M) for a in range(len(seeds))}

    print("\n=== 3. NATIONAL BUILD PEAT MAP (7,971 squares, part == 1, 17.2% mapped) ===")
    for n_i, arm in enumerate(arms):
        for a, seed in enumerate(seeds):
            b0 = bog_share(z["map_depth"][a, n_i], peat.BOG_M)
            b_deep = bog_share(z["map_depth"][a, n_i], peat_deep.DEEP)
            text = []
            for k, (on, t, cut) in parts.items():
                b, i = (b0 if cut == peat.BOG_M else b_deep), np.flatnonzero(on)
                line = f"{k} {100*b[i].mean():.1f}% ({b[i].sum():.0f}/{t[i].sum():.0f}) wet {lead(b, t, i, g.wet):+.1f} cdr {lead(b, t, i, cold['drained']):+.1f}"
                if k in ("all", "E&W deep"):
                    two = np.array([(lead(b, t, j, g.wet), lead(b, t, j, cold["drained"])) for w in draws for j in [w[on[w]]]])
                    line += " " + str(np.nanpercentile(two, [5, 95], axis=0).T.round(1).tolist())
                text.append(line)
            if n_i > 0:
                dw = [lead(b0, peaty, w, g.wet) - lead(base_shares[a], peaty, w, g.wet) for w in draws]
                dc = [lead(b0, peaty, w, cold["drained"]) - lead(base_shares[a], peaty, w, cold["drained"]) for w in draws]
                text.append(f"vs exp:off:all wet {np.nanpercentile(dw, [5, 95]).round(1).tolist()} cdr {np.nanpercentile(dc, [5, 95]).round(1).tolist()}")
            st = z["map_start"][a, n_i]
            ok_st = (st >= 0) & (z["map_depth"][a, n_i] >= peat.BOG_M)
            med_st = float(np.median(st[ok_st])) if ok_st.any() else 0.0
            f500 = 100 * float((st[ok_st] >= peat.START - 500).mean()) if ok_st.any() else 0.0
            print(f"seed {seed} {arm:16s} (start med {med_st:.0f}, <500y {f500:.0f}%): " + "; ".join(text), flush=True)
            if a == 0:
                bins = [f"{lo}-{hi}d:{100*b0[cool&(deg>=lo)&(deg<hi)].mean():.1f}%(m{100*peaty[cool&(deg>=lo)&(deg<hi)].mean():.1f}%)" for lo, hi in SLOPE_BINS]
                print("   cool slopes: " + ", ".join(bins), flush=True)


if __name__ == "__main__":
    {"grow": grow, "score": score}[sys.argv[1]](*sys.argv[2:])
