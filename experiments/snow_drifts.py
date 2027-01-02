"""Building comparison of snow on exposed ground and in drifts.

NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py rivers BASIN_CELLS.npz FLOW_DIR
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py build-basins OUT.npz STORE [NETWORK.npz]
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py engine BUILD_BASINS_195.npz
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py normals STORE
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py stations STORE
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py cold
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py grid BUILD_ONLY.npz

Append --thaw to cross limited drifts with faster exposed melt.
Append --wet instead to cross limited drifts with intermittent rain.
Each row gives seed, fraction moved, relief, extra thaw fraction, scores and changes
from uniform cover. Grid scores are the three median ratios of check 5.7.
Rivers gives days by height, high February store, largest September mean
store (both mm), median error factors overall and in the coldest tenth,
then cold median predicted / observed. Engine runs the opt-in Engine snow rules
("drifts" and "drifts_wet") directly on the 195 build gauges under both TWICE and
WAITS routing. Cold gives days, Septembers with snow and annual change in
September store, columns in order of January temperature then precipitation.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from snow_days import LEAST_MM, OFF, SHARE, SPREAD, YEARS, drawn, winter

from waited_twice import TWICE, TWICE_DAYS
from wold import rivers
from wold.engine.params import VALUE
from wold.engine.water import SNOW_TRANSFER, T_RAIN, PatchRule, SnowDays, snow_patches

ROOT = Path(__file__).parents[1]
SEEDS = range(3)
# Prior sensitivity to extra melt on the exposed patch, with and without drifts.
ARMS = [(strength, relief, 0.0) for strength, relief in
        ((0.0, np.inf), (0.5, np.inf), (0.6, np.inf), (0.8, np.inf), (0.6, 120.0), (0.6, 240.0))]
THAW = [(strength, 120.0, extra) for strength in (0.0, 0.6) for extra in (0.0, 0.25, 0.5, 1.0)]


def patches(t, p, transfer, days, noise, rain, melt, relief=np.inf, exposure=None, extra_thaw=0.0):
    if exposure is None:
        exposure = np.zeros_like(transfer)
    rule = PatchRule(melt, relief, extra_thaw, SPREAD, LEAST_MM)
    return snow_patches(t, p, transfer, exposure, SnowDays(days, noise, rain), rule)


def weather(years, seed):
    days = np.array(
        [[31, 28 + (y % 4 == 0), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] for y in years]
    ).ravel()
    noise = drawn(len(days), 1, seed)[0]
    rain = np.interp(SPREAD * noise, OFF, SHARE)
    rain[np.arange(31) >= days[:, None]] = 0
    return days, noise, rain / rain.sum(1, keepdims=True)


def wet_days(weather, seed, persistence):
    """Keep a random wetness rank from yesterday or draw a fresh one."""
    days, noise, rain = weather
    rng = np.random.default_rng([seed, 12])
    rank = rng.random(noise.shape)
    repeat = rng.random(noise.shape) < persistence
    for d in range(1, rank.shape[1]):
        rank[:, d] = np.where(repeat[:, d], rank[:, d - 1], rank[:, d])
    # Prior straight line between the two reported MIDAS frequencies.
    chance = np.interp(SPREAD * noise, OFF[[0, -1]], [0.36, 0.78])
    amount = np.where(rank < chance, rain / chance, 0.0)
    total = amount.sum(1, keepdims=True)
    # Keep the original allocation if every real day was dry.
    return days, noise, np.divide(amount, total, out=rain.copy(), where=total > 0)


def compare(t, p, z, years, score, mode):
    bands = np.digitize(z, [200, 400])
    print("cells", np.bincount(bands))
    for seed in SEEDS:
        w = weather(years, seed)
        for strength, relief, extra, draw, label in treatments(w, seed, mode):
            # Exposure proxy, a continuous rise between the card's two boundaries.
            exposure = np.clip((z - 200) / 200, 0, 1)
            cover, liquid, store = patches(
                t, p, strength * exposure, *draw, VALUE["melt_open"], relief, exposure, extra
            )
            np.testing.assert_allclose(
                (p - liquid).sum(0), store[-1], atol=1e-7, rtol=0
            )
            result = score(cover, liquid, store, bands)
            if not strength and not extra and not label:
                base = result
            print(
                seed,
                strength,
                relief,
                extra,
                *([label] if label else []),
                result.round(5),
                "change",
                (result - base).round(5),
                flush=True,
            )


def treatments(w, seed, mode):
    if mode == "wet":
        for persistence in (None, 0.0, 0.5):
            draw = w if persistence is None else wet_days(w, seed, persistence)
            for strength in (0.0, 0.6):
                yield strength, 120.0, 0.0, draw, f"repeat={persistence}" if persistence is not None else ""
    else:
        for arm in THAW if mode == "thaw" else ARMS:
            yield *arm, w, ""


def cold(mode=None):
    """A repeated synthetic year. Does a drift ever clear by September?"""
    years = range(2000, 2030)
    jan = np.repeat([-3.0, 0.0, 3.0], 3)
    rain = np.tile([80.0, 160.0, 320.0], 3)
    t = jan + 5 * (1 - np.cos(np.arange(12 * len(years))[:, None] * np.pi / 6))
    p = np.broadcast_to(rain, t.shape)

    def score(cover, liquid, store, bands):
        sept = store[8::12]
        return np.stack(
            [
                cover[12:].sum(0) / (len(years) - 1),
                (sept > 0).sum(0),
                (sept[-1] - sept[0]) / (len(years) - 1),
            ]
        )

    compare(t, p, np.full_like(jan, 500), years, score, mode)


def grid(path, mode=None):
    with np.load(path) as f:
        z = f["height"]
        t, p, seen = (f[k].astype(float) for k in ("tas", "rainfall", "snowLying"))
    assert t.shape == p.shape == seen.shape == (len(YEARS), 12, 3893)

    land = np.isfinite(z)
    z = z[land]
    t, p, seen = (a[..., land] for a in (t, p, seen))
    assert np.isfinite(t).all() and np.isfinite(p).all()

    def score(cover, liquid, store, bands):
        y = winter(seen)
        x = winter(cover.reshape(seen.shape))
        ratio = np.nanmean(np.where(np.isfinite(y), x, np.nan), 0) / np.maximum(
            np.nanmean(y, 0), 0.1
        )
        return np.array([np.nanmedian(ratio[bands == i]) for i in range(3)])

    compare(t.reshape(-1, len(z)), p.reshape(-1, len(z)), z, YEARS, score, mode)


def basins(path, folder, mode=None):
    from rain_passes import flows

    rows = {
        r["id"]: float(r["km2"])
        for r in csv.DictReader(open(ROOT / "checks/data/leak_basins.csv"))
        if r["part"] == "build"
    }
    with np.load(path) as f:
        ids, idx = np.unique(f["of"], return_inverse=True)
        assert set(ids) <= rows.keys()
        index = {s: i for i, s in enumerate(f["sq"])}
        at = np.array([index[s] for s in f["in_sq"]])
        weight = f["weight"]
        t, p, e, z = (
            f["f " + k].astype(float) for k in ("tas", "pr", "pet", "elevation")
        )
        rock = rivers.waiting_rock(f["f bedrock_class"], f["f superficial_class"])

    def mean(x):
        return np.bincount(idx, weight * x[at]) / np.bincount(idx, weight)

    cold = mean(t[:, [11, 0, 1]].mean(1))
    obs = np.stack([flows(Path(folder) / f"{i}.csv", rows[i], 2001, 19) for i in ids])
    valid = np.isfinite(obs).sum(1).min(1) >= 10

    def ratio(q):
        return q[:, [11, 0, 1]].mean(1) / q[:, 5:8].mean(1)

    real = ratio(np.nanmean(obs[valid], 1))
    low = cold[valid] <= np.quantile(cold[valid], 0.1)
    print(
        "valid, cold",
        len(real),
        low.sum(),
        cold[valid][low].min(),
        cold[valid][low].max(),
    )
    share = np.array(list(TWICE.values()))[rock][:, None]

    def errors(q):
        routed = (1 - share) * q + share * rivers.wait(q, TWICE_DAYS)
        pred = ratio(np.stack([mean(m) for m in routed.T], 1)[valid])
        miss = np.exp(np.abs(np.log(pred / real)))
        return [np.median(miss), np.median(miss[low]), np.median((pred / real)[low])]

    for rule in ("month_mean", "drawn_days"):
        print(
            rule,
            errors(rivers.monthly_runoff(t, p, e, table="simple", snow=rule)),
            flush=True,
        )

    def score(cover, liquid, store, bands):
        def years(x):
            return x.reshape(-1, 12, len(z))[1:].mean(0).T

        # Already partitioned. Clamp below the growth threshold so no second snowfall.
        q = rivers.soil_runoff(np.maximum(t, T_RAIN), years(liquid), e, table="simple", snow="month_mean")
        q = rivers.to_year(q, rivers.habitat.runoff(p, e))
        days = years(cover).sum(1)
        high = bands == 2
        return np.array(
            [
                *(np.median(days[bands == i]) for i in range(3)),
                np.median(years(store)[high, 1]),
                np.max(years(store)[:, 8]),
                *errors(q),
            ]
        )

    compare(np.tile(t.T, (11, 1)), np.tile(p.T, (11, 1)), z, range(2000, 2011), score, mode)


def snow_run(clim, elevation, cover, snow, seed, relief, table, uniform=False, hill_lift=None, snow_transfer=SNOW_TRANSFER, taper=False, retention=0.0, drift_melt=1.0, spare_thaw=False, rain_heat=False, latitude=None, excess_wind=False):
    """One settling year, then ten scored. Zero heights explicitly switch off exposure."""
    from wold.engine import Engine, Places

    n = len(elevation)
    one = np.ones((n, 1))
    heights = np.zeros_like(elevation) if uniform else elevation
    lift = None if (uniform or hill_lift is None) else hill_lift
    p = Places(["c"] * n, ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"), elevation=heights, hill_lift=lift, latitude=latitude)
    e = Engine(p, ["fine"], [table], ["off"], cover=cover, snow=snow, snow_seed=seed, snow_relief=relief, snow_transfer=snow_transfer, snow_taper=taper, snow_retention=retention, snow_drift_melt=drift_melt, snow_spare_thaw=spare_thaw, snow_rain_heat=rain_heat, snow_daylight=latitude is not None, snow_excess_wind=excess_wind)
    e.year(clim)
    q = np.zeros((n, 12))
    days, depth = np.zeros(n), np.zeros(n)
    for _ in range(10):
        e.year(clim)
        q += e.sent[0] / 10
        if e.snow_days.shape[-1]:
            covered = e.snow_days[0, :, 0]
            days += covered.sum(1)
            depth += (e.snow_bare[0, :, 0] * covered).sum(1)
    assert np.abs(e.residual()).max() < 1e-7
    bands = np.digitize(elevation, [200, 400])
    cm = np.divide(depth, days, out=np.zeros(n), where=days > 0) / 1.2
    return q, [np.median(days[bands == i]) / 10 for i in range(3)], [np.median(cm[bands == i]) for i in range(3)]


def build_basins(out_path, store, network_path=None, mode=None):
    """Build the 195-gauge build-only basin file with elevation, hill_lift and NRFA open monthly flows."""
    import json
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import numba as nb
    from scipy.spatial import cKDTree

    from wold import hub
    from wold.store import fetch

    rows = [r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"]
    net_file = Path(network_path) if network_path else hub.data().rivers
    n = rivers.Network.load(net_file)
    g_e = np.array([float(r["easting"]) for r in rows])
    g_n = np.array([float(r["northing"]) for r in rows])
    g_a = np.array([float(r["area_km2"]) for r in rows])
    g_id = [r["id"] for r in rows]

    alike, near_m = 1.5, 1500.0
    big = np.flatnonzero(n.area_km2 > g_a.min() / alike)
    tree = cKDTree(np.c_[n.x[big], n.y[big]])
    at = np.full(len(rows), -1)
    for i, near in enumerate(tree.query_ball_point(np.c_[g_e, g_n], near_m)):
        if near:
            c = big[near]
            miss = np.abs(np.log(n.area_km2[c] / g_a[i]))
            at[i] = c[miss.argmin()] if miss.min() <= np.log(alike) else -1
    assert (at >= 0).all(), f"unmatched build gauges: {(at < 0).sum()}"

    inc = n.area_km2.astype(np.float64).copy()
    has_down = n.down >= 0
    np.subtract.at(inc, n.down[has_down], n.area_km2[has_down])
    inc = np.maximum(inc, 0.0)

    @nb.njit
    def _trace(down, nodes, n_nodes):
        label = np.full(n_nodes, -1, np.int32)
        for k in range(len(nodes)):
            label[nodes[k]] = k
        path = np.empty(100000, np.int32)
        for i in range(n_nodes):
            if label[i] != -1:
                continue
            cnt, j = 0, i
            while label[j] == -1:
                label[j] = -2
                path[cnt] = j
                cnt += 1
                nxt = down[j]
                if nxt < 0:
                    break
                j = nxt
            res = label[j] if j >= 0 and label[j] >= 0 else -2
            for k in range(cnt):
                label[path[k]] = res
        return label

    uniq, inv = np.unique(at, return_inverse=True)
    label = _trace(n.down, uniq, len(n.cell))
    g_down = np.array([label[n.down[node]] if n.down[node] >= 0 and label[n.down[node]] >= 0 else -1 for node in uniq], np.int32)
    nx50 = (rivers.BRITAIN[2] - rivers.BRITAIN[0]) // 50
    nx1k = (rivers.BRITAIN[2] - rivers.BRITAIN[0]) // 1000
    ny1k = (rivers.BRITAIN[3] - rivers.BRITAIN[1]) // 1000
    on_b = np.flatnonzero(label >= 0)
    cell1k = ((n.cell[on_b] // nx50) // 20) * nx1k + ((n.cell[on_b] % nx50) // 20)
    here = np.flatnonzero(np.bincount(cell1k, minlength=ny1k * nx1k))
    num = np.zeros(ny1k * nx1k, np.int64)
    num[here] = np.arange(here.size)
    share = np.zeros((len(uniq), here.size), np.float64)
    np.add.at(share, (label[on_b], num[cell1k]), inc[on_b])
    depth = np.zeros(len(uniq), int)
    for i in range(len(uniq)):
        j = i
        while g_down[j] >= 0:
            j, depth[i] = g_down[j], depth[i] + 1
    for k in np.argsort(-depth):
        if g_down[k] >= 0:
            share[g_down[k]] += share[k]
    km2 = share[inv].astype(np.float32)

    f = fetch(rivers.BRITAIN, "open", store, groups=("static", "climate", "habitat")).fields
    rr, cc = here // nx1k, here % nx1k
    hl = f["hill_lift[class]"][rr, cc]
    sf = f["site_fraction[class]"][rr, cc]
    hill_lift = (np.nansum(hl * sf, -1) / np.maximum(np.nansum(sf, -1), 1e-9)).astype(np.float32)

    url = "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?format=json-object&data-type=gmf&station={}"

    def _one(gid):
        with urllib.request.urlopen(urllib.request.Request(url.format(gid), headers={"User-Agent": "wold"}), timeout=60) as r:
            s = json.load(r)["data-stream"]
        by_m = [[] for _ in range(12)]
        for t, v in zip(s[::2], s[1::2], strict=True):
            if v is not None:
                by_m[int(t[5:7]) - 1].append(float(v))
        return [np.mean(x) if x else np.nan for x in by_m]

    with ThreadPoolExecutor(4) as pool:
        real_m = np.array(list(pool.map(_one, g_id)), dtype=np.float32)
    assert np.isfinite(real_m).all(), "missing NRFA build monthly flow"

    np.savez_compressed(
        out_path,
        id=np.array([int(i) for i in g_id], dtype=np.int32),
        km2=km2,
        here=here,
        real_m=real_m,
        tas=f["tas"][rr, cc].astype(np.float32),
        pr=f["pr"][rr, cc].astype(np.float32),
        pet=f["pet"][rr, cc].astype(np.float32),
        elevation=f["elevation"][rr, cc].astype(np.float32),
        hill_lift=hill_lift,
        bedrock_class=f["bedrock_class"][rr, cc],
        superficial_class=f["superficial_class"][rr, cc],
    )
    print(f"wrote {out_path}: {len(g_id)} build gauges, {len(here)} cells ({(f['elevation'][rr, cc] >= 400).sum()} >= 400 m)")


def station_days(monthly):
    """Count October to April only, keeping the full year for snow carry-over."""
    from snow_stations import WINTER

    return monthly[..., np.asarray(WINTER) - 1].sum(axis=-1)


def stations_normals(store, mode=None):
    """Named build stations from snow_days.yaml (1981-2010 normals, no MIDAS snow depth read)."""
    from wold.engine import Engine, Places
    from wold.store import fetch

    named = [
        ("Balmoral", 326060, 794651, 283.0),
        ("Braemar", 315188, 791408, 339.0),
        ("Dalwhinnie", 263936, 785421, 351.0),
        ("Cwmystwyth", 277314, 274968, 301.0),
        ("Okehampton", 258486, 92850, 372.0),
    ]
    tas, pr, pet, elev, lift = [], [], [], [], []
    for _, x, y, z in named:
        x0, y0 = (int(x) // 1000) * 1000, (int(y) // 1000) * 1000
        f = fetch((x0, y0, x0 + 1000, y0 + 1000), "open", store, groups=("static", "climate", "habitat")).fields
        tas.append(f["tas"][0, 0])
        pr.append(f["pr"][0, 0])
        pet.append(f["pet"][0, 0])
        elev.append(z)
        hl, sf = f["hill_lift[class]"][0, 0], f["site_fraction[class]"][0, 0]
        lift.append(float(np.nansum(hl * sf) / max(np.nansum(sf), 1e-9)))
    clim = {k: np.asarray(v, float)[None] for k, v in (("tas", tas), ("pr", pr), ("pet", pet))}
    for (name, _, _, z), value in zip(named, lift, strict=True):
        print(f"{name} {z:g} m hill_lift {value:+.3f}", flush=True)
    n = len(named)
    one = np.ones((n, 1))
    for label, rule, z_in, hl_in in (
        ("uniform", "drifts", np.zeros(n), None),
        ("drifts_elev", "drifts", np.asarray(elev, float), None),
        ("drifts_wind", "drifts", np.asarray(elev, float), np.asarray(lift, float)),
        ("drifts_wet_elev", "drifts_wet", np.asarray(elev, float), None),
        ("drifts_wet_wind", "drifts_wet", np.asarray(elev, float), np.asarray(lift, float)),
    ):
        p = Places([s[0] for s in named], ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"), elevation=z_in, hill_lift=hl_in)
        for seed in SEEDS:
            e = Engine(p, ["fine"], ["off"], ["off"], cover="grass", snow=rule, snow_seed=seed, snow_relief=240.0)
            e.year(clim)
            days = np.zeros(n)
            for _ in range(10):
                e.year(clim)
                days += station_days(e.snow_days[0, :, 0])
            print(label, seed, np.round(days / 10, 2), flush=True)


def normals(store, mode=None):
    """Sample only the build squares. Climate normals contain no snow observations."""
    from wold.store import fetch, load_manifest

    with (ROOT / "checks/data/haduk_split.csv").open() as f:
        squares = sorted(r["square_100km"] for r in csv.DictReader(f) if r["part"] == "build")
    m = load_manifest(store, "open")
    assert len(squares) == 22 and m["res"] == 1000
    x0, y0, x1, y1 = m["bounds"]
    cells = []
    for square in squares:
        x, y = (int(i) * 100000 for i in square.split("_"))
        bounds = max(x, x0), max(y, y0), min(x + 100000, x1), min(y + 100000, y1)
        f = fetch(bounds, "open", store, groups=("static", "climate", "habitat")).fields
        land = f["land_fraction"] >= 0.5
        hl, sf = f["hill_lift[class]"][land], f["site_fraction[class]"][land]
        hl_m = np.nansum(hl * sf, -1) / np.maximum(np.nansum(sf, -1), 1e-9)
        rows = np.column_stack([f["elevation"][land], hl_m, f["tas"][land], f["pr"][land], f["pet"][land]])
        cells.append(rows[np.isfinite(rows).all(1)])
    pool = np.vstack(cells)
    bands = np.digitize(pool[:, 0], [200, 400])
    rng = np.random.default_rng(0)
    at = np.concatenate([rng.choice(np.flatnonzero(bands == i), 1000, replace=False) for i in range(3)])
    sample = pool[at].astype(float)
    clim = dict(zip(("tas", "pr", "pet"), np.split(sample[None, :, 2:], 3, axis=-1), strict=True))
    for cover in ("grass", "forest"):
        for label, rule, use_hl in (
            ("uniform", "drifts", False),
            ("drifts_elev", "drifts", False),
            ("drifts_wind", "drifts", True),
            ("drifts_wet_elev", "drifts_wet", False),
            ("drifts_wet_wind", "drifts_wet", True),
        ):
            if cover == "forest" and label == "uniform":
                continue
            for seed in SEEDS:
                uniform = label == "uniform"
                _, days, cm = snow_run(clim, sample[:, 0], cover, rule, seed, 240, "off", uniform, hill_lift=sample[:, 1] if use_hl else None)
                print(cover, label, seed, np.round(days, 2), np.round(cm, 2), flush=True)


def terrain_lift(store, here=None, elevation=None):
    """Use the same class weights as build_basins, checking the exported cell order."""
    from wold.store import fetch

    f = fetch(rivers.BRITAIN, "open", store, groups=("static", "habitat")).fields
    cells = np.s_[:]
    if here is not None:
        cells = np.unravel_index(here, f["elevation"].shape)
        np.testing.assert_allclose(f["elevation"][cells], elevation, atol=0.01)
    lift = f["hill_lift[class]"][cells]
    area = f["site_fraction[class]"][cells]
    return np.nansum(lift * area, -1) / np.maximum(np.nansum(area, -1), 1e-9)


def engine_basins(path, mode=None, *, seasonal=None, trials=None, controls=True, taper=False, retention=0.0, drift_melt=1.0, spare_thaw=False, daylight=False, rain_heat=False, trial_rule="drifts_wet", terrain=None, excess_wind=False):
    """Score the snow engine directly on the 195 build gauges."""

    rows = {r["id"] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    with np.load(path) as d:
        ids = [str(int(i)) for i in d["id"]]
        assert set(ids) <= rows
        km2 = d["km2"].astype(float)
        if seasonal is None:
            real_m = d["real_m"].astype(float)
            real = real_m[:, [11, 0, 1]].mean(1) / real_m[:, 5:8].mean(1)
        else:
            with open(seasonal) as stream:
                ratios = {r["id"]: float(r["djf_q"]) / float(r["jja_q"]) for r in csv.DictReader(stream) if r["id"] in rows}
            real = np.array([ratios[i] for i in ids])
        tas, pr, pet = (np.nan_to_num(d[k].astype(float)) for k in ("tas", "pr", "pet"))
        ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
        z = d["elevation"].astype(float)
        latitude = None
        if daylight:
            from wold.grid import Grid

            grid = Grid("EPSG:27700", 1000., *rivers.BRITAIN)
            latitude = grid.latitudes().ravel()[d["here"]]
        hl = d["hill_lift"].astype(float) if "hill_lift" in d.files else None
        if terrain is not None:
            hl = terrain_lift(terrain, d["here"], z)
        rock = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])

    cold = km2 @ tas[:, [11, 0, 1]].mean(1) / km2.sum(1)
    low = cold <= np.quantile(cold, 0.1)
    findhorn = ids.index("7001")
    yr_runoff = rivers.habitat.runoff(pr, pet)
    share_twice = np.array(list(TWICE.values()))[rock][:, None]
    share_once = np.array(list(rivers.WAITS.values()))[rock][:, None]
    clim = {"tas": tas[None], "pr": pr[None], "pet": pet[None]}

    baseline = {}

    def score(q_simple, q_off):
        out = {}
        for name, q, sh, wd in (("TWICE", q_simple, share_twice, TWICE_DAYS), ("WAITS", q_off, share_once, rivers.P["wait_days"])):
            q2 = np.where(ok[:, None], q, 25.0)
            f = km2 @ ((1 - sh) * q2 + sh * rivers.wait(q2, wd))
            model = f[:, [11, 0, 1]].mean(1) / f[:, 5:8].mean(1)
            miss = np.exp(np.abs(np.log(model / real)))
            if seasonal is not None and controls:
                if name not in baseline:
                    baseline[name] = miss
                    baseline[name + "_winter"] = f[:, [11, 0, 1]].mean(1)
                else:
                    winter = f[:, [11, 0, 1]].mean(1)
                    print(name, "winter % vs monthly", {g: round(float(100 * (winter[i] / baseline[name + "_winter"][i] - 1)), 5) for i, g in enumerate(ids) if low[i]})
                    delta = miss - baseline[name]
                    print(name, "cold gauge changes", dict(zip(np.array(ids)[low].tolist(), delta[low].round(5).tolist(), strict=True)))
                    print(name, "within factor 1.5, monthly and trial", (baseline[name] <= 1.5).sum(), (miss <= 1.5).sum())
            out[name] = (np.median(miss), np.median(miss[low]), np.median((model / real)[low]), model[findhorn])
        return out

    def run_arm(snow, seed=0, relief=240.0, use_elev=True, use_lift=False, transfer=SNOW_TRANSFER):
        qs = {}
        for tbl in ("simple", "off"):
            wet = snow in ("drifts_wet", "drifts_spells", "drifts_joined")
            q, days_yr, bare_cm = snow_run(
                clim, z, "grass", snow, seed, relief, tbl, uniform=not use_elev,
                excess_wind=excess_wind and use_lift,
                hill_lift=hl if use_lift else None, snow_transfer=transfer, taper=taper,
                latitude=latitude if wet else None, spare_thaw=spare_thaw and wet, rain_heat=rain_heat and wet,
                drift_melt=drift_melt if wet else 1.0, retention=retention if wet else 0.0,
            )
            qs[tbl] = rivers.to_year(q, yr_runoff)
        return score(qs["simple"], qs["off"]), days_yr, bare_cm

    if controls:
        for rule in ("month_mean", "drawn_days"):
            r, _, _ = run_arm(rule)
            print(rule, r, flush=True)
    if trials is not None:
        for transfer, relief in trials:
            for seed in SEEDS:
                r, dy, cm = run_arm(trial_rule, seed, relief, use_lift=terrain is not None, transfer=transfer)
                print(transfer, relief, seed, np.round(dy, 2), np.round(cm, 2), r, flush=True)
        return
    arms = [
        ("daily_uniform", "drifts", 240.0, False, False),
        ("drifts_240_elev", "drifts", 240.0, True, False),
        ("drifts_wet_240_elev", "drifts_wet", 240.0, True, False),
    ]
    if hl is not None:
        arms += [
            ("drifts_240_wind", "drifts", 240.0, True, True),
            ("drifts_wet_240_wind", "drifts_wet", 240.0, True, True),
        ]
    for label, rule, rel, use_elev, use_lift in arms:
        for seed in SEEDS:
            r, dy, cm = run_arm(rule, seed=seed, relief=rel, use_elev=use_elev, use_lift=use_lift)
            print(label, seed, np.round(dy, 2), np.round(cm, 2), r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["rivers", "build-basins", "engine", "normals", "stations", "grid", "cold"])
    parser.add_argument("paths", nargs="*")
    options = parser.add_mutually_exclusive_group()
    for mode in ("wet", "thaw"):
        options.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    args = parser.parse_args()
    {"rivers": basins, "build-basins": build_basins, "engine": engine_basins, "normals": normals, "stations": stations_normals, "grid": grid, "cold": cold}[args.run](*args.paths, mode=args.mode)
