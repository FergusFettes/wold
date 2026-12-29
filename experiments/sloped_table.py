"""Flat or sloped water table, soil or rock drainage, on the wells of check 2.4 (experiments/sloped_table.yaml).

uv run python experiments/sloped_table.py fit      # the yields of ROCK_WATER_SLOPED, from the build wells
uv run python experiments/sloped_table.py regions  # yields fitted on three quarters of the build country, scored on the fourth
uv run python experiments/sloped_table.py build    # five arms side by side on a part
uv run python experiments/sloped_table.py test
"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
import c2_4_water_table as c24  # noqa: E402

from wold.cards import Data  # noqa: E402
from wold.engine import Engine, Places, Record, Weather  # noqa: E402
from wold.engine.params import ROCK_WATER, ROCK_WATER_SLOPED  # noqa: E402

LEAST_YIELD = {"clay_rocks": 0.020}  # clay's mean specific yield in Johnson 1967; half the mudstone boreholes tap limestone or greensand beneath
FEW = 5  # wells; a rock with fewer to fit on takes the yield fitted to all wells together


def load(part: str) -> dict:
    """The wells of a part, and what the check makes of their records."""
    data = Data(ROOT / "checks" / "data", part)
    at = {r["id"]: r for r in csv.DictReader(open(data.file("wells.csv")))}
    place = {r["id"]: r for r in csv.DictReader(open(data.file("wells_place.csv")))}
    d = dict(np.load(data.file("wells.npz")))
    on = np.array([at[i]["part"] == part for i in d["id"]])
    d = {k: v if k in ("habitats", "years") or k.startswith("year_") else v[on] for k, v in d.items()}
    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    river = np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]])
    summer, winter, swing = c24.summary(d["level"].astype(float))
    return {
        "d": d, "own": c24.over_stream(d, datum), "river": river, "ok": ~c24.pumped(full) & ~np.isnan(river), "swing": swing,
        "summer": datum - summer, "winter": datum - winter, "rock": d["rock"].astype(str), "square": np.array([at[i]["square"] for i in d["id"]]),
    }


def run_arm(w: dict, rock_table: bool, table_shape: str, yields: dict | None = None) -> dict:
    """The check's engine at every well. `yields`, by the names of SWING_ROCKS, stand in for the table's own; each rock keeps its memory."""
    d = w["d"]
    p = Places(
        [str(i) for i in d["id"]],
        [str(h) for h in d["habitats"]],
        *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")),
        bog=d["bog"],
        fen=d["fen"],
        rock=[str(r) for r in d["rock"]],
    )
    r = Record(d["years"], *(d[f"year_{k}"][:, d["weather"]].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", rock_table=rock_table, table_shape=table_shape)
    if yields:
        for name, y in yields.items():
            e._yield[np.isin(w["rock"], c24.SWING_ROCKS[name])] = y
        e._top = 1000 * e._yield * (p.area * p.height).sum(-1)
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    yrs = [e.year(weather.year(y), keep=True) for y in range(len(r.years))][1:]
    store = np.stack([y["months"]["table"][0] for y in yrs], 1)
    out = {"wet": np.mean([y["wetness"][0] for y in yrs], 0), "dry": np.mean([y["index"][0] for y in yrs], 0), "res": float(np.abs(e.residual()).max())}
    for name, over in (("own", w["own"]), ("river", w["river"])):  # a sloped table is worked at the height the well is measured from
        s, win, out[f"{name}_swing"] = c24.summary(np.where(np.isnan(d["level"]), np.nan, e.table_level(over, store)))
        out[f"{name}_summer"], out[f"{name}_winter"] = np.maximum(over - s, 0.0), np.maximum(over - win, 0.0)
    return out


def fit(w: dict, use: np.ndarray, table_shape: str, say: bool = False) -> dict:
    """The yield of each rock that makes the middle swing modelled that measured, over the free wells `use` whose summer level lies under the ground.
    Memories stay as rock_water.py found them from the timing of months, which yield does not touch. No depth or class of depth is used."""
    use = use & w["ok"] & (w["summer"] >= 0)
    of = {k: use & np.isin(w["rock"], v) for k, v in c24.SWING_ROCKS.items()}
    every = np.any(list(of.values()), axis=0)
    few = [k for k in of if of[k].sum() < FEW]
    of |= {k: every for k in few}
    yields = {k: 0.05 for k in of}
    for turn in range(30):
        made = run_arm(w, True, table_shape, yields)["own_swing"]
        ratio = {k: float(np.median(made[q]) / np.median(w["swing"][q])) for k, q in of.items()}
        new = {k: max(y * ratio[k], LEAST_YIELD.get(k, 0.0)) for k, y in yields.items()}
        moved = max(abs(new[k] / yields[k] - 1) for k in of)
        yields = new
        if moved < 0.002:
            break
    if say:
        print(f"{table_shape}: {turn + 1} turns, last moved {moved:.4f}")
        for k, y in yields.items():
            print(f"  {k:12s} {of[k].sum():3d} wells  yield {y:.4f}{' (at its least)' if y == LEAST_YIELD.get(k) else ''}{' (all rocks together)' if k in few else ''}")
    return yields


def classes(depth: np.ndarray) -> np.ndarray:
    return np.digitize(depth, [1, 3])


def block_ci(diff: np.ndarray, squares: np.ndarray, seeds=(0, 1, 2), n_boot: int = 1000) -> tuple[float, float, float]:
    """Mean paired difference and 90% block-bootstrap interval across 10 km squares (averaged over 3 seeds)."""
    uniq = np.unique(squares)
    groups = [np.flatnonzero(squares == s) for s in uniq]
    lo_all, hi_all = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[i] for i in pick])
            vals.append(float(diff[idx].mean()))
        lo_all.append(float(np.quantile(vals, 0.05)))
        hi_all.append(float(np.quantile(vals, 0.95)))
    return float(diff.mean()), float(np.mean(lo_all)), float(np.mean(hi_all))


def main(part: str):
    w = load(part)
    ok, rock, swing, depth_s, depth_w, squares = (w[k] for k in ("ok", "rock", "swing", "summer", "winter", "square"))
    seen = classes(depth_s[ok])
    art = ok & (depth_s < 0)
    sh = ok & (depth_s >= 0) & (depth_s < 3.0)
    deep_ok = ok & (depth_s >= 3.0)
    print(f"=== Check 2.4 factorial ({part}, n={ok.sum()}, commonest={np.bincount(seen).max() / len(seen):.3f}) ===")
    print(f"  class counts (<1m, 1-3m, >=3m): {np.bincount(seen).tolist()}; artesian (summer depth < 0): {art.sum()}; shallow (0 to 3 m): {sh.sum()}")
    for k, v in c24.SWING_ROCKS.items():
        q = ok & np.isin(rock, v)
        print(f"  rock {k:12s}: n={q.sum():3d}, artesian={(q & art).sum():2d}, med_swing={np.median(swing[q]):.2f}m (unconf={np.median(swing[q & ~art]):.2f}m)")

    old = {k: ROCK_WATER[v[0]][1] for k, v in c24.SWING_ROCKS.items()}
    arms = {
        "soil_flat": (False, "flat", None),
        "soil_sloped": (False, "sloped", None),
        "rock_flat": (True, "flat", None),
        "rock_flat_yields_sloped": (True, "sloped", old),
        "rock_sloped": (True, "sloped", None),
    }
    out = {k: run_arm(w, *v) for k, v in arms.items()}
    right = {(k, to): (classes(o[f"{to}_summer"][ok]) == seen).astype(float) for k, o in out.items() for to in ("own", "river")}
    miss = {(k, s): np.abs(o[f"own_{s}"][sh] - w[s][sh]) for k, o in out.items() for s in ("summer", "winter")}
    print("\nshallow wells' error is of depth, 0 <= measured summer depth < 3 m, from wold's own stream: middle (median) and mean")
    for name, o in out.items():
        said = classes(o["own_summer"][ok]) == 0
        wet = seen == 0
        ratio = lambda q: {k: round(float(np.median(o["own_swing"][q & np.isin(rock, v)]) / np.median(swing[q & np.isin(rock, v)])), 2) for k, v in c24.SWING_ROCKS.items()}  # noqa: B023, E731
        near = np.mean(np.abs(np.log(np.maximum(o["own_swing"][deep_ok], 1e-6) / np.maximum(swing[deep_ok], 1e-6))) < np.log(1.5))
        print(
            f"{name:24s} right={right[name, 'own'].mean():.3f} (mapped river {right[name, 'river'].mean():.3f}) "
            f"under 1 m: said {said.sum()}, true {(said & wet).sum()}, false {(said & ~wet).sum()}, of {wet.sum()} (free {(said & wet & ~art[ok]).sum()} of {(wet & ~art[ok]).sum()}) "
            f"summer error middle {np.median(miss[name, 'summer']):.2f} mean {miss[name, 'summer'].mean():.2f} m, winter middle {np.median(miss[name, 'winter']):.2f} mean {miss[name, 'winter'].mean():.2f} m, "
            f"w1.5={near:.2f} res={o['res']:.1e}"
        )
        print(f"    swings, all wells: {ratio(ok)}")
        print(f"    swings, not artesian: {ratio(ok & ~art)}")

    print("\n=== Paired differences (mean, 90% 10-km block bootstrap, 3 seeds) ===")
    for a, b in [("rock_sloped", "rock_flat"), ("rock_sloped", "soil_flat"), ("rock_flat_yields_sloped", "rock_flat")]:
        for what, x, sq, unit in (
            ("right, own stream", right[a, "own"] - right[b, "own"], squares[ok], ""),
            ("right, mapped river", right[a, "river"] - right[b, "river"], squares[ok], ""),
            ("shallow summer error", miss[a, "summer"] - miss[b, "summer"], squares[sh], " m"),
            ("shallow winter error", miss[a, "winter"] - miss[b, "winter"], squares[sh], " m"),
        ):
            m, lo, hi = block_ci(x, sq)
            print(f"  {a} - {b}: {what} {m:+.3f} ({lo:+.3f} to {hi:+.3f}){unit}")

    print("\n=== Modelled wetness (and drought index) by habitat; no measurement stands beside it ===")
    habs = list(w["d"]["habitats"])
    for name, kinds in (("chalk", ["chalk"]), ("limestone", ["limestone"]), ("sandstone", ["sandstone", "conglomerate_breccia"])):
        print(f"  {name}:")
        for h in ("floodplain", "valley_floor", "lower_slope", "mid_slope"):
            hi = habs.index(h)
            q = np.isin(rock, kinds) & (w["d"]["area"][:, hi] > 0)
            if q.sum() >= 5:
                print(f"    {h:14s} (n={q.sum():3d}): " + "  ".join(f"{k}={out[k]['wet'][q, hi].mean():.3f}({out[k]['dry'][q, hi].mean():.3f})" for k in ("soil_flat", "rock_flat", "rock_sloped")))


def yields_fitted():
    w = load("build")
    for shape in ("flat", "sloped"):
        fit(w, w["ok"], shape, say=True)
    print("in the engine, sloped:", {k: ROCK_WATER_SLOPED[v[0]] for k, v in c24.SWING_ROCKS.items()})


def regions():
    """Both tables' yields fitted on three quarters of the build country and scored on the fourth. Quarters part at the middle easting and northing of
    the wells' 10 km squares, so no square is cut."""
    w = load("build")
    ok, shallow = w["ok"], w["ok"] & (w["summer"] >= 0) & (w["summer"] < 3)
    east, north = (np.array([int(s.split("_")[k]) for s in w["square"]]) for k in (0, 1))
    e0, n0 = np.median(east[ok]), np.median(north[ok])
    print(f"parted at easting {e0 * 10:.0f} km, northing {n0 * 10:.0f} km; right from wold's own stream, shallow summer error in its mean")
    region = np.where(north >= n0, "N", "S").astype(object) + np.where(east >= e0, "E", "W").astype(object)
    soil = run_arm(w, False, "flat")
    held = {k: np.full(len(ok), np.nan) for k in ("flat", "sloped")}
    score = lambda depth, q: (classes(depth[q & ok]) == classes(w["summer"][q & ok])).mean()  # noqa: E731
    error = lambda depth, q: np.abs(depth - w["summer"])[q & shallow].mean()  # noqa: E731
    for name in ("SW", "SE", "NW", "NE"):
        q = region == name
        for shape in held:
            y = fit(w, ~q, shape)
            held[shape][q] = run_arm(w, True, shape, y)["own_summer"][q]
            print(f"  {name} {shape:6s} yields from the rest: " + ", ".join(f"{k} {v:.3f}" for k, v in y.items()))
        print(f"  {name}: {(q & ok).sum()} wells, {(q & shallow).sum()} shallow: right soil {score(soil['own_summer'], q):.3f} flat {score(held['flat'], q):.3f} sloped {score(held['sloped'], q):.3f}; "
              f"error soil {error(soil['own_summer'], q):.2f} flat {error(held['flat'], q):.2f} sloped {error(held['sloped'], q):.2f} m")
    seen = classes(w["summer"][ok])
    for other, depth in (("rock, flat, held out", held["flat"]), ("soil, flat", soil["own_summer"])):
        r = (classes(held["sloped"][ok]) == seen).astype(float) - (classes(depth[ok]) == seen)
        m = np.abs(held["sloped"] - w["summer"])[shallow] - np.abs(depth - w["summer"])[shallow]
        print("all four, sloped held out less {}: right {:+.3f} ({:+.3f} to {:+.3f}); shallow summer error {:+.2f} ({:+.2f} to {:+.2f}) m".format(other, *block_ci(r, w["square"][ok]), *block_ci(m, w["square"][shallow])))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    what = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"fit": yields_fitted, "regions": regions}.get(what, lambda: main(what))()
