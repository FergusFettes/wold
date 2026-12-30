"""Building comparison of snow on exposed ground and in drifts.

NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py rivers BASIN_CELLS.npz FLOW_DIR
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py engine BUILD_BASINS_195.npz
NUMBA_NUM_THREADS=2 uv run python experiments/snow_drifts.py normals out/natural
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

from wold import rivers
from wold.engine.params import VALUE
from wold.engine.water import T_RAIN, PatchRule, SnowDays, snow_patches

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
    share = np.array(list(rivers.TWICE.values()))[rock][:, None]

    def errors(q):
        routed = (1 - share) * q + share * rivers.wait(q, rivers.TWICE_DAYS)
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


def snow_run(clim, elevation, cover, snow, seed, relief, table, uniform=False):
    """One settling year, then ten scored. Zero heights explicitly switch off exposure."""
    from wold.engine import Engine, Places

    n = len(elevation)
    one = np.ones((n, 1))
    heights = np.zeros_like(elevation) if uniform else elevation
    p = Places(["c"] * n, ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"), elevation=heights)
    e = Engine(p, ["fine"], [table], ["off"], cover=cover, snow=snow, snow_seed=seed, snow_relief=relief)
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
        f = fetch(bounds, "open", store, groups=("static", "climate")).fields
        land = f["land_fraction"] >= 0.5
        rows = np.column_stack([f[k][land] for k in ("elevation", "tas", "pr", "pet")])
        cells.append(rows[np.isfinite(rows).all(1)])
    pool = np.vstack(cells)
    bands = np.digitize(pool[:, 0], [200, 400])
    rng = np.random.default_rng(0)
    at = np.concatenate([rng.choice(np.flatnonzero(bands == i), 1000, replace=False) for i in range(3)])
    sample = pool[at].astype(float)
    clim = dict(zip(("tas", "pr", "pet"), np.split(sample[None, :, 1:], 3, axis=-1), strict=True))
    for cover in ("grass", "forest"):
        for label in ("uniform", "drifts", "drifts_wet"):
            if cover == "forest" and label == "uniform":
                continue
            for seed in SEEDS:
                uniform = label == "uniform"
                _, days, cm = snow_run(clim, sample[:, 0], cover, "drifts" if uniform else label, seed, 240, "off", uniform)
                print(cover, label, seed, np.round(days, 2), np.round(cm, 2), flush=True)


def engine_basins(path, mode=None):
    """Score Engine(snow='drifts' | 'drifts_wet') directly on the 195 build gauges."""

    rows = {r["id"] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    with np.load(path) as d:
        ids = [str(int(i)) for i in d["id"]]
        assert set(ids) <= rows
        km2 = d["km2"].astype(float)
        real_m = d["real_m"].astype(float)
        tas, pr, pet = (np.nan_to_num(d[k].astype(float)) for k in ("tas", "pr", "pet"))
        ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
        z = d["elevation"].astype(float)
        rock = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])

    real = real_m[:, [11, 0, 1]].mean(1) / real_m[:, 5:8].mean(1)
    cold = km2 @ tas[:, [11, 0, 1]].mean(1) / km2.sum(1)
    low = cold <= np.quantile(cold, 0.1)
    findhorn = ids.index("7001")
    yr_runoff = rivers.habitat.runoff(pr, pet)
    share_twice = np.array(list(rivers.TWICE.values()))[rock][:, None]
    share_once = np.array(list(rivers.WAITS.values()))[rock][:, None]
    clim = {"tas": tas[None], "pr": pr[None], "pet": pet[None]}

    def score(q_simple, q_off):
        out = {}
        for name, q, sh, wd in (("TWICE", q_simple, share_twice, rivers.TWICE_DAYS), ("WAITS", q_off, share_once, rivers.P["wait_days"])):
            q2 = np.where(ok[:, None], q, 25.0)
            f = km2 @ ((1 - sh) * q2 + sh * rivers.wait(q2, wd))
            model = f[:, [11, 0, 1]].mean(1) / f[:, 5:8].mean(1)
            miss = np.exp(np.abs(np.log(model / real)))
            out[name] = (np.median(miss), np.median(miss[low]), np.median((model / real)[low]), model[findhorn])
        return out

    def run_arm(snow, seed=0, relief=240.0, use_elev=True):
        qs = {}
        for tbl in ("simple", "off"):
            q, days_yr, bare_cm = snow_run(clim, z, "grass", snow, seed, relief, tbl, uniform=not use_elev)
            qs[tbl] = rivers.to_year(q, yr_runoff)
        return score(qs["simple"], qs["off"]), days_yr, bare_cm

    for rule in ("month_mean", "drawn_days"):
        r, _, _ = run_arm(rule)
        print(rule, r, flush=True)
    for label, rule, rel, use_elev in (
        ("daily_uniform", "drifts", 240.0, False),
        ("drifts_120", "drifts", 120.0, True),
        ("drifts_240", "drifts", 240.0, True),
        ("drifts_wet_120", "drifts_wet", 120.0, True),
        ("drifts_wet_240", "drifts_wet", 240.0, True),
    ):
        for seed in SEEDS:
            r, dy, cm = run_arm(rule, seed=seed, relief=rel, use_elev=use_elev)
            print(label, seed, np.round(dy, 2), np.round(cm, 2), r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["rivers", "engine", "normals", "grid", "cold"])
    parser.add_argument("paths", nargs="*")
    options = parser.add_mutually_exclusive_group()
    for mode in ("wet", "thaw"):
        options.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    args = parser.parse_args()
    {"rivers": basins, "engine": engine_basins, "normals": normals, "grid": grid, "cold": cold}[args.run](*args.paths, mode=args.mode)
