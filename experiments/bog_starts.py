"""Bog initiation timing, peat depth, and spatial map under asymptotic soil clogging (Maier & van Meerveld 2021)
and 5-part lateral paludification spread (Juselius-Rajamaki et al. 2023), using library settings in `wold.history.peat.bogs` (bog_starts.yaml).

uv run python experiments/bog_starts.py grow IN.npz STORE OUT.npz PROCESSES SEEDS ARM ... [squares=N|bases] [till=stored|coarsest|first]
    SEEDS as 0,1,2; ARM is CLOG:SPREAD:CLAY (e.g. asymp:once:all, asymp:timed:all, asymp:timed:notill:byplant, asymp:timed:till6nc:byplant, exp:off:all, asymp:off:all, asymp:on:all, exp:off:notill, asymp:off:notill, asymp:on:notill)
    bases restricts growth to build date neighbourhoods. Append :years4 for four weather years
    per century or :band1, :band2 or :band4 for a slower start near the summer limit (degrees C).
    Append :wet2 or :wet4 to vary the distance to cross with local wetness.
    Append :retreat0.5 or :retreat1 for half or full retreat in dry years, or :mretreat0.5 / :mretreat1
    for monthly dryness retreat. Append :byplant for plant-specific moss and vascular litter rot.
uv run python experiments/bog_starts.py score IN.npz STORE WAYS.npz COUNTRIES.geojson OUT.npz
uv run python experiments/bog_starts.py save IN.npz OUT.npz [CSV]
uv run python experiments/bog_starts.py till STORE COUNTRIES.geojson
uv run python experiments/bog_starts.py replay
uv run python experiments/bog_starts.py mark BUILD_ONLY.csv [PREDICTIONS.csv]

Reads ONLY building parts (`part == "build"` of peat_bases_split.csv for coordinates only, `part == 1` of peat_map.npz and peat_depth.npz).
No test or sealed data is read."""

import csv
from concurrent.futures import ProcessPoolExecutor
import gc
from pathlib import Path
import sys
import time

import bog_mark
from bog_mark import start as start_age
from peat_dates import around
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
from wold.sources.ground import BEDROCK, DRIFT_UNITS, SOIL_TEXTURE, SUPERFICIAL, flows, part_till
from wold.store import fetch
from wold.settings import PROFILES

ROOT = Path(__file__).parents[1]
CLAYEY_ALL = ("till", "glaciolacustrine", "marine_estuarine", "lacustrine", "other_diamicton")
CLAYEY_CTILL = ("clayey_till", "glaciolacustrine", "marine_estuarine", "lacustrine", "other_diamicton")
CLAYEY_NOTILL = ("glaciolacustrine", "marine_estuarine", "lacustrine")
TILL_ONLY = ("till", "other_diamicton")
RAW_K = {"": 0.0, "raw37": peat.PLANTS[1][1], "raw57": peat.SEDGE_K}
SAND = dict(sand=92, loamy_sand=82, sandy_loam=58, loam=43, silt_loam=17, sandy_clay_loam=58, clay_loam=32, silty_clay_loam=10, sandy_clay=52, silty_clay=6, clay=22)

# Committed empirical CDF of the 14 build places from experiments/bog_mark_time.txt
EMP_AGES = np.array([11000, 10000, 9000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000])
# Each printed fraction identifies exactly one count out of 14.
EMP_CDF = np.array([0, 0, 0, 4, 5, 6, 9, 11, 13, 14, 14]) / 14
SAVED = Path(__file__).with_suffix(".csv")
SLOPE_BINS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 90))


def till_counts(store, countries):
    """Count mapped till by country and texture, without reading peat observations."""
    f = fetch(BRITAIN, "open", store, groups=("static",)).fields
    till, clayey = (DRIFT_UNITS.index(k) for k in ("till", "clayey_till"))
    r, c = np.where(np.isin(f["drift_unit"], [till, clayey]))
    scots = pan_nation.scotland(countries, np.column_stack((r, c)))
    first, coarse = (f[k][r, c] for k in ("texture_first", "texture_coarsest"))
    raw = np.full(len(r), till)
    old, new = (part_till(raw, t) == clayey for t in (coarse, first))
    north = 1229 - r
    build = np.zeros_like(f["drift_unit"], dtype=bool)
    build[tuple(np.load(peat_sample.PICKED)["at"].T)] = True
    for name, on in {"Scotland": scots, "England and Wales": ~scots,
                     "Scotland 650-950 km north": scots & (north >= 650) & (north < 950),
                     "build Scotland": build[r, c] & scots, "build England and Wales": build[r, c] & ~scots}.items():
        print(name, on.sum(), "first clay loam", (first[on] == SOIL_TEXTURE.index("clay_loam")).sum(),
              "coarsest sandy loam", (coarse[on] == SOIL_TEXTURE.index("sandy_loam")).sum(),
              "clayey before/after", old[on].sum(), new[on].sum())


def _parse(arm: str):
    clog, spread, clay, *extra = arm.split(":")
    raw = next((e for e in extra if e.startswith("raw")), "")
    bands = [a for a in extra if a.startswith("band")]
    if len(bands) > 1 or (bands and "unlimited" in extra):
        raise ValueError("Choose one start band with a finite summer limit")
    wet = [a for a in extra if a.startswith("wet")]
    if len(wet) > 1 or (wet and spread == "off"):
        raise ValueError("Choose one wetness factor with spread enabled")
    retreat = [a for a in extra if a.startswith(("retreat", "mretreat"))]
    if len(retreat) > 1 or (retreat and spread not in ("once", "timed")):
        raise ValueError("Choose one retreat rate with single arrival")
    by_plant = "byplant" in extra
    if by_plant and raw:
        raise ValueError("byplant cannot be combined with raw_k")
    bp = "bp" in extra
    ds = "ds" in extra
    assert clog in ("none", "exp", "asymp") and spread in ("off", "on", "once", "timed") and clay in ("all", "ctill", "notill", "till6nc")
    assert raw in RAW_K and set(extra) <= ({raw} if raw else set()) | {"bp", "ds", "monthly", "unlimited", "byplant", "band1", "band2", "band4", "years4", "wet2", "wet4", "retreat0.5", "retreat1", "mretreat0.5", "mretreat1"}
    return clog, spread, clay, RAW_K[raw], bp, ds


def save(path, out, target=SAVED):
    """Middle fifth of each build neighbourhood square. Blank starts mean no bog."""
    with np.load(path) as v, np.load(out) as z:
        at = v["at"][z["s_base"]]
        series = z["base_series"]
        cols = {
            f"{arm}/{seed}": start_age(series[a, i, :, :, bog_mark.PART])
            for i, arm in enumerate(z["arms"])
            for a, seed in enumerate(z["seeds"])
        }
    with Path(target).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "col", *cols])
        for (r, c), *ages in zip(at, *cols.values(), strict=True):
            w.writerow([r, c, *(int(v) if np.isfinite(v) else "" for v in ages)])


def _archive(saved=SAVED):
    with open(ROOT / "checks/data/peat_bases_split.csv") as f:
        deal = [q for q in csv.DictReader(f) if q["part"] == "build"]
    with Path(saved).open() as f:
        rows = list(csv.DictReader(f))
    if Path(saved) != SAVED:
        with SAVED.open() as f:
            expected = sorted((q["row"], q["col"]) for q in csv.DictReader(f))
        if sorted((q["row"], q["col"]) for q in rows) != expected:
            raise ValueError("Predictions must cover exactly the archived build squares")
    at = np.array([(int(q["row"]), int(q["col"])) for q in rows])
    x, y, place = (np.array([float(q[k]) for q in deal]) for k in ("x", "y", "place"))
    return deal, rows, around(at, x, y), place


def _distance(mine):
    """Distance in years after binning both sets of place means by millennium."""
    if len(mine) != 14:
        raise ValueError("Expected 14 build places")
    cdf = (mine[:, None] >= EMP_AGES).mean(axis=0)
    delta = np.abs(cdf - EMP_CDF)
    return cdf, delta.max(), delta.sum() * 1000


def replay():
    """Rescore the archived middle fifths without any individual core ages."""
    _, rows, base, place = _archive()
    for name in list(rows[0])[2:]:
        starts = np.array([float(q[name] or "nan") for q in rows])
        nine = np.where(base >= 0, starts[base], np.nan)
        _, gap, w1 = _distance(_place_starts(nine, place))
        print(f"{name:28s} gap {gap:.2f} W1 {w1:.0f}")


def _place_starts(nine, place):
    bases = np.array([np.nanmedian(v) if np.isfinite(v).any() else 0.0 for v in nine])
    return bog_mark.by_place(bases, place)


def mark(table, saved=SAVED):
    """Use the original Mark 1 with the build-only core ages requested in swarm #28."""
    deal, rows, base, place = _archive(saved)
    cores = {(float(q["lon"]), float(q["lat"])): [] for q in deal}
    with open(table) as f:
        for q in csv.DictReader(f):
            cores[float(q["lon"]), float(q["lat"])].append(float(q["age_cal_bp"]))
    if len(cores) != 27 or not all(cores.values()):
        raise ValueError("Need dates for all 27 build bases")
    z = dict(square=np.arange(len(rows)), base=base, base_place=place,
             base_age=np.array([np.median(v) for v in cores.values()]))
    for name in list(rows[0])[2:]:
        print(name)
        bog_mark.time(z, np.array([float(q[name] or "nan") for q in rows]), np.random.default_rng(1))


def _warmest(arm):
    return np.inf if "unlimited" in arm.split(":") else peat.BLANKET_WARMEST


def _active(path, arms, s_all, s_base, s_probe, tight_m, hill_m):
    # All arms share one set of squares. Only skip summers too warm for every arm.
    limit = max(map(_warmest, arms))
    active = (tight_m | hill_m).any(1)
    if np.isfinite(limit):
        with np.load(path) as z:
            _, at_fn = nation.take(z, s_all)
        ever_cool = np.zeros(len(s_all), bool)
        for age in range(peat.START, 0, -100):
            ever_cool |= at_fn(age)["tas"].max(-1) <= limit
        active &= ever_cool
    return active | np.isin(s_all, s_base) | np.isin(s_all, s_probe)


def _clogging(clog, clay_mode, till_flag, m):
    clogs = peat.CLOG_ASYMP_YR if clog == "asymp" else peat.CLOG_YR if clog == "exp" else 0.0
    if clay_mode == "till6nc" and clogs:
        clogs = np.where(np.repeat(till_flag, m), 0.0, clogs)
    clog_ratio = peat.CLOG_RATIO if clog == "asymp" and np.any(clogs > 0) else 0.0
    return clogs, clog_ratio


def _one(args):
    path, s, way, drain, pslope, there, tight_m, hill_m, clayey_flag, till_flag, fines, lat, arm, seed = args
    clog, spread_on, clay_mode, raw_k, bound_peat, double_slope = _parse(arm)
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
    if spread_on != "off":
        slope_deg = np.degrees(np.arctan(np.where(there, pslope, 0.0)))
        rate = peat.creep_rate(slope_deg, fines[:, None], lat[:, None])
        step = np.full((n, m), peat.CREEP_FLOOR_M)
        dw = np.maximum(way[:, :-1] - way[:, 1:], peat.CREEP_FLOOR_M)
        step[:, 1:] = np.where(np.isfinite(dw), dw, peat.CREEP_FLOOR_M)
        eligible = there & (tight_m | hill_m)
        spread_kw = dict(spread_once=spread_on in ("once", "timed"), spread_timed=spread_on == "timed", spread_parts=m, spread_rate=rate.ravel(), spread_step=step.ravel(), spread_on=eligible.ravel())

    clogs, clog_ratio = _clogging(clog, clay_mode, till_flag, m)
    parts = arm.split(":")
    retreat_tok = next((a for a in parts if a.startswith(("retreat", "mretreat"))), "")
    retreat_monthly = retreat_tok.startswith("mretreat")
    retreat_val = float(retreat_tok[8 if retreat_monthly else 7:]) if retreat_tok else 0.0
    # Reproduce the PR 88 comparison, including its single slope and hill layer.
    profile = PROFILES["integration_monthly_rot" if "monthly" in parts else "integration"]
    pet = {"warmth": 0, "sun": 1}[profile.evaporation]
    bog, lost = peat.bogs(
        p_rep,
        lambda age: {k: np.repeat(v[pet:pet + 1] if k == "pet" else v, m, axis=-2) for k, v in at_fn(age).items()},
        1,
        seed=seed,
        washes=peat.WASHED,
        warmest=_warmest(arm),
        by_plant="byplant" in parts,
        spread_retreat=retreat_val,
        spread_retreat_monthly=retreat_monthly,
        spread_wet=next((float(a[3:]) for a in parts if a.startswith("wet")), 1.),
        start_band=next((float(a[4:]) for a in parts if a.startswith("band")), 0.),
        years=4 if "years4" in parts else peat.YEARS,
        monthly_rot=profile.monthly_rot,
        bound_peat=bound_peat,
        double_slope=double_slope,
        side_k=peat.HILL_K,
        clogs=clogs,
        clog_ratio=clog_ratio,
        raw_k=raw_k,
        clayey=clay_f,
        **spread_kw,
        **nation.month(20),
    )
    assert lost < 1e-7 and np.isfinite(bog).all()
    res = bog[:, 0].reshape(len(bog), n, m).astype("f4")
    res[:, ~there] = 0.0
    return res


def grow(path, store, out, processes, seeds, *arms, map_rows=None, probes_only=False):
    t0 = time.time()
    bases_only = "bases" in arms
    arms = tuple(a for a in arms if a != "bases")
    till = next((a.split("=")[1] for a in arms if a.startswith("till=")), "stored")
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

    if bases_only:
        s_map, s_probe = s_map[:0], s_probe[:0]
    elif probes_only:
        s_map, s_base = s_map[:0], s_base[:0]
        pos, _ = probe_rows(s_probe, at_all, store)
        s_probe = np.unique(s_probe[pos])
    elif map_rows is not None:
        # Small paired replay of selected build rows only.
        s_map = q_pick["square"][map_rows]
        s_base, s_probe = s_base[:0], s_probe[:0]

    s_all = np.unique(np.r_[s_map, s_base, s_probe])
    r, c = at_all[s_all].T
    f = before(store)
    ft = tight_leak.ground(store, till=till)
    parts_f = fetch(BRITAIN, "open", store, groups=("parts",)).fields
    elev = fetch(BRITAIN, "open", store).fields["elevation"][r, c]
    way = parts_f["part_to_hollow"][r, c].astype(float)
    drain = parts_f["part_drain"][r, c].astype(float)
    pslope = parts_f["part_slope"][r, c].astype(float)
    there = np.isfinite(way) & np.isfinite(drain)

    rock_idx = np.nan_to_num(f["bedrock_class"][r, c]).astype(int)
    drift_idx = np.nan_to_num(f["superficial_class"][r, c]).astype(int)
    ru = np.nan_to_num(ft["rock_unit"][r, c]).astype(int)
    du = np.nan_to_num(ft["drift_unit"][r, c]).astype(int)
    du_c = np.where(np.isin(du, [DRIFT_UNITS.index(v) for v in LAID]), 0, du)
    clay_map = {
        "all": np.isin(drift_idx, [SUPERFICIAL.index(k) for k in CLAYEY_ALL]),
        "ctill": np.isin(du_c, [DRIFT_UNITS.index(k) for k in CLAYEY_CTILL]),
        "notill": np.isin(drift_idx, [SUPERFICIAL.index(k) for k in CLAYEY_NOTILL]),
        "till6nc": np.isin(drift_idx, [SUPERFICIAL.index(k) for k in CLAYEY_NOTILL]),
    }
    till_flag = np.isin(drift_idx, [SUPERFICIAL.index(k) for k in TILL_ONLY])
    own, below, down = flows(ru, du_c)
    fall = np.where(there, pslope, 0.0) / (2 * to_ch_all[s_all][:, None])
    spare_sun = (pr_all[s_all] - sun_all[s_all]) / 365.25
    tight_m = (1000 * (own[:, None] * fall + np.minimum(below[:, None] * fall, down[:, None])) < spare_sun[:, None]) & there
    hill_m = np.broadcast_to((np.nan_to_num(elev) >= peat_sample.HILL_M)[:, None], there.shape) & there

    active = _active(path, arms, s_all, s_base, s_probe, tight_m, hill_m)
    act_i = np.flatnonzero(active)
    print(f"Total union squares: {len(s_all):,} (map {len(s_map):,}, base {len(s_base)}, probe {len(s_probe)}); active to simulate: {len(act_i):,}", flush=True)

    x_sq, y_sq = at_all[s_all, 1] * 1000 + 500.0, (1229 - at_all[s_all, 0]) * 1000 + 500.0
    lat_sq = Transformer.from_crs(27700, 4326, always_xy=True).transform(x_sq, y_sq)[1]
    fines_sq = np.array([100 - SAND[COVER_TEXTURE.get(SUPERFICIAL[d]) or ROCK_TEXTURE[BEDROCK[b]]] for d, b in zip(drift_idx, rock_idx, strict=True)], float)

    map_pos = np.searchsorted(s_all, s_map)
    base_pos = np.searchsorted(s_all, s_base)
    probe_pos = np.searchsorted(s_all, s_probe)
    at_map = at_all[s_map].copy()
    del f, ft, parts_f, elev, at_all, pr_all, sun_all, to_ch_all, own, below, down, fall, spare_sun, pd_raw, grid
    gc.collect()

    m = way.shape[1]
    map_depth = np.zeros((len(seeds), len(arms), len(s_map), m), "f4")
    map_start = np.full((len(seeds), len(arms), len(s_map), m), -1, "i2")
    base_series = np.zeros((len(seeds), len(arms), peat.START // 100, len(s_base), m), "f4")
    probe_depth = np.zeros((len(seeds), len(arms), len(s_probe), m), "f4")

    bits = np.array_split(np.random.default_rng(0).permutation(act_i), 1 if bases_only else max(1, len(act_i) // 60))
    with ProcessPoolExecutor(int(processes)) as pool:
        for a, seed in enumerate(seeds):
            ts = time.time()
            jobs = [(n_i, b) for n_i in range(len(arms)) for b in bits]
            arg_list = [
                (path, s_all[b], way[b], drain[b], pslope[b], there[b], tight_m[b], hill_m[b], clay_map[_parse(arms[n_i])[2]][b], till_flag[b], fines_sq[b], lat_sq[b], arms[n_i], seed)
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
                till=till,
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
            if probes_only or bases_only:
                print(f"seed {seed} done in {time.time() - ts:.0f} s", flush=True)
                continue
            print(
                f"seed {seed} done in {time.time() - ts:.0f} s; % active map fifths >=0.1m:",
                {arm: round(100 * float((map_depth[a, n_i] >= peat.BOG_M).mean()), 2) for n_i, arm in enumerate(arms)},
                flush=True,
            )
    print(f"All {len(seeds)} seeds done in {time.time() - t0:.0f} s", flush=True)


def probe_rows(s_probe, at_all, store):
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
    build = pm["part"][pr_r, pr_c] == 1
    p_mapped = np.zeros_like(build)
    p_mapped[build] = pm["percent"][pr_r[build], pr_c[build]] >= 50
    hill_mapped = (psq >= 0) & (p_elev >= 10) & p_mapped & (pdepth >= 0.1)
    p_pos = np.searchsorted(s_probe, psq[hill_mapped])
    np.testing.assert_array_equal(s_probe[p_pos], psq[hill_mapped])
    return p_pos, pdepth[hill_mapped]


def score_probes(z, at_all, store):
    arms, seeds = z["arms"].tolist(), z["seeds"].tolist()
    p_pos, observed_depth = probe_rows(z["s_probe"], at_all, store)
    print(f"\n=== 2. BUILD PEAT DEPTH PROBES (mapped hills >=10m, depth>=0.1m, n={len(observed_depth)} probes) ===")
    print(f"  probed depth: median {np.median(observed_depth):.2f} m, IQR {np.percentile(observed_depth, [25, 75]).round(2).tolist()}")
    for n_i, arm in enumerate(arms):
        meds, iqr25, iqr75, counts, observed = [], [], [], [], []
        for a in range(len(seeds)):
            d5 = z["probe_depth"][a, n_i, p_pos]  # (n_probes, 5)
            # Median over boggy fifths, conditional on at least one.
            has_bog = d5 >= peat.BOG_M
            sq_med = np.array([np.median(row[ok]) if ok.any() else np.nan for row, ok in zip(d5, has_bog, strict=True)])
            ok_sq = np.isfinite(sq_med)
            observed.append(round(float(np.median(observed_depth[ok_sq])), 2))
            counts.append(int(ok_sq.sum()))
            meds.append(float(np.median(sq_med[ok_sq])))
            iqr25.append(float(np.percentile(sq_med[ok_sq], 25)))
            iqr75.append(float(np.percentile(sq_med[ok_sq], 75)))
        print(f"  {arm:18s}: median {[round(v, 2) for v in meds]} m, IQR [{np.mean(iqr25):.2f}, {np.mean(iqr75):.2f}] (probes with bog {counts}/{len(ok_sq)}, observed medians there {observed} m)")

    return p_pos, observed_depth


def score(path, store, ways, countries, out):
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
    np.testing.assert_array_equal(s_base, np.unique(base[base >= 0]))
    idx_b = np.searchsorted(s_base, np.maximum(base, 0))
    land = (base >= 0).sum(1)

    print("=== 1. TIMING ON 14 BUILD PLACES (27 BUILD BASES, MIDDLE FIFTH part=2) ===")
    print(f"{'arm':22s} {'sd':>2} {'n0':>2} {'sh9':>4} {'med':>5} {'gap':>4} {'W1':>5} {'dep':>5}  " + " ".join(f"{a//1000:3d}k" for a in EMP_AGES))
    print(f"{'EMPIRICAL BASES':22s} {'-':>2} {'0':>2} {'-':>4} {'-':>5} {'0.00':>4} {'0':>5} {'-':>5}  " + " ".join(f"{v:4.2f}" for v in EMP_CDF))
    for n_i, arm in enumerate(arms):
        for a, seed in enumerate(seeds):
            ser = z["base_series"][a, n_i, :, :, 2]  # middle fifth
            st = start_age(ser)
            nine = np.where(base >= 0, st[idx_b], np.nan)
            has = ~np.isnan(nine)
            mine = _place_starts(nine, place)
            no0 = int((np.array([has[place == p_id].any() for p_id in names]) == 0).sum())
            sh9 = float(np.mean([np.mean(has[place == p_id].sum(1) / land[place == p_id]) for p_id in names]))
            cdf, gap, w1 = _distance(mine)
            on_b = z["base_series"][a, n_i, -1] >= peat.BOG_M
            dep_b = float(np.median(z["base_series"][a, n_i, -1][on_b])) if on_b.any() else 0.0
            print(f"{arm:22s} {seed:2d} {no0:2d} {sh9:4.2f} {np.median(mine):5.0f} {gap:4.2f} {w1:5.0f} {dep_b:4.2f}m  " + " ".join(f"{v:4.2f}" for v in cdf))

    score_probes(z, at_all, store)
    pm = np.load(pan_nation.PEAT)
    # --- 3. NATIONAL BUILD PEAT MAP (7,971 squares, part == 1) ---
    if len(z["s_map"]) != len(np.load(peat_sample.PICKED)["square"]):
        print(f"\nSkipping full 7,971-square map score (file has {len(z['s_map'])} squares).")
        return
    g = pit_layer.Ground(path, store, ways, countries, till=str(z.get("till", "stored")))
    np.testing.assert_array_equal(z["at_map"], g.at)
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

    # Reference arm 0 (and `asymp:once:all` if present) for paired deltas over the same 50 km block draws
    base_shares = {a: bog_share(z["map_depth"][a, 0], peat.BOG_M) for a in range(len(seeds))}
    once_i = arms.index("asymp:once:all") if "asymp:once:all" in arms else -1
    once_shares = {a: bog_share(z["map_depth"][a, once_i], peat.BOG_M) for a in range(len(seeds))} if once_i >= 0 else {}

    print("\n=== 3. NATIONAL BUILD PEAT MAP (7,971 squares, part == 1, 17.2% mapped) ===")
    for n_i, arm in enumerate(arms):
        for a, seed in enumerate(seeds):
            b0 = bog_share(z["map_depth"][a, n_i], peat.BOG_M)
            b_deep = bog_share(z["map_depth"][a, n_i], peat_deep.DEEP)
            text = [f"warm squares worth {b0[~cool].sum():.2f}"]
            for k, (on, t, cut) in parts.items():
                b, i = (b0 if cut == peat.BOG_M else b_deep), np.flatnonzero(on)
                line = f"{k} {100*b[i].mean():.3f}% ({b[i].sum():.0f}/{t[i].sum():.0f}) wet {lead(b, t, i, g.wet):+.1f} cdr {lead(b, t, i, cold['drained']):+.1f}"
                if k in ("all", "E&W deep"):
                    two = np.array([(lead(b, t, j, g.wet), lead(b, t, j, cold["drained"])) for w in draws for j in [w[on[w]]]])
                    line += " " + str(np.nanpercentile(two, [5, 95], axis=0).T.round(1).tolist())
                text.append(line)
            if n_i > 0:
                dw = [lead(b0, peaty, w, g.wet) - lead(base_shares[a], peaty, w, g.wet) for w in draws]
                dc = [lead(b0, peaty, w, cold["drained"]) - lead(base_shares[a], peaty, w, cold["drained"]) for w in draws]
                text.append(f"vs {arms[0]} wet {np.nanpercentile(dw, [5, 95]).round(1).tolist()} cdr {np.nanpercentile(dc, [5, 95]).round(1).tolist()}")
            if once_i >= 0 and n_i != once_i:
                dw1 = [lead(b0, peaty, w, g.wet) - lead(once_shares[a], peaty, w, g.wet) for w in draws]
                dc1 = [lead(b0, peaty, w, cold["drained"]) - lead(once_shares[a], peaty, w, cold["drained"]) for w in draws]
                text.append(f"vs asymp:once:all wet {np.nanpercentile(dw1, [5, 95]).round(1).tolist()} cdr {np.nanpercentile(dc1, [5, 95]).round(1).tolist()}")
            st = z["map_start"][a, n_i]
            ok_st = (st >= 0) & (z["map_depth"][a, n_i] >= peat.BOG_M)
            med_st = float(np.median(st[ok_st])) if ok_st.any() else 0.0
            f500 = 100 * float((st[ok_st] >= peat.START - 500).mean()) if ok_st.any() else 0.0
            print(f"seed {seed} {arm:22s} (start med {med_st:.0f}, <500y {f500:.0f}%): " + "; ".join(text), flush=True)
            bins = [f"{lo}-{hi}d:{100*b0[cool&(deg>=lo)&(deg<hi)].mean():.1f}%(m{100*peaty[cool&(deg>=lo)&(deg<hi)].mean():.1f}%)" for lo, hi in SLOPE_BINS]
            print("   cool slopes: " + ", ".join(bins), flush=True)


if __name__ == "__main__":
    {"till": till_counts, "replay": replay, "save": save, "mark": mark, "grow": grow, "score": score}[sys.argv[1]](*sys.argv[2:])
