"""Factorial check of flat vs sloped water table and soil vs rock drainage on check 2.4 wells (experiments/sloped_table.yaml).

uv run python experiments/sloped_table.py build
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
from wold.engine.params import ROCK_WATER  # noqa: E402


def run_arm(d, own, rock_table: bool, table_shape: str, force_flat_rock_yields: bool = False):
    p = Places(
        [str(i) for i in d["id"]],
        [str(h) for h in d["habitats"]],
        *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")),
        bog=d["bog"],
        fen=d["fen"],
        rock=[str(r) for r in d["rock"]],
    )
    w = d["weather"]
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", rock_table=rock_table, table_shape=table_shape)
    if force_flat_rock_yields:
        for j, rk in enumerate(p.rock):
            if rk in ROCK_WATER:
                e._recession[..., j], e._yield[..., j] = ROCK_WATER[rk]
        e._top = 1000 * e._yield * (p.area * p.height).sum(-1)
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    yrs = [e.year(weather.year(y), keep=True) for y in range(len(r.years))][1:]
    tabs = np.stack([y["months"]["table"][0] for y in yrs], 1)
    lvl = e.table_level(own, tabs)
    wet = np.mean([y["wetness"][0] for y in yrs], 0)
    dry = np.mean([y["index"][0] for y in yrs], 0)
    return lvl, wet, dry, float(np.abs(e.residual()).max())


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
    warnings.simplefilter("ignore")
    data = Data(ROOT / "checks" / "data", part)
    at = {r["id"]: r for r in csv.DictReader(open(data.file("wells.csv")))}
    place = {r["id"]: r for r in csv.DictReader(open(data.file("wells_place.csv")))}
    d = dict(np.load(data.file("wells.npz")))
    on = np.array([at[i]["part"] == part for i in d["id"]])
    d = {k: v if k in ("habitats", "years") or k.startswith("year_") else v[on] for k, v in d.items()}

    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    river = np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]])
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    own = c24.over_stream(d, datum)
    ok = ~c24.pumped(full) & ~np.isnan(river)
    seen_s, seen_w, swing = c24.summary(d["level"].astype(float))
    depth_s, depth_w = datum - seen_s, datum - seen_w
    rock = d["rock"].astype(str)
    squares = np.array([at[i]["square"] for i in d["id"]])

    seen_c = np.digitize(depth_s[ok], [1, 3])
    art = ok & (depth_s < 0)
    sh = ok & (depth_s >= 0) & (depth_s < 3.0)
    deep_ok = ok & (depth_s >= 3.0)
    comm = float(np.bincount(seen_c).max() / len(seen_c))
    print(f"=== Check 2.4 factorial ({part}, n={ok.sum()}, commonest={comm:.3f}) ===")
    print(f"  class counts (<1m, 1-3m, >=3m): {np.bincount(seen_c).tolist()}; artesian (summer depth < 0): {art.sum()} ({(art & (depth_s < 1)).sum()} of {(ok & (depth_s < 1)).sum()} <1m wells)")
    for k, v in c24.SWING_ROCKS.items():
        q = ok & np.isin(rock, v)
        print(f"  rock {k:12s}: n={q.sum():3d}, artesian={(q & art).sum():2d}, med_swing={np.median(swing[q]):.2f}m (unconf={np.median(swing[q & ~art]):.2f}m)")

    arms = [
        ("soil_flat", False, "flat", False),
        ("soil_sloped", False, "sloped", False),
        ("rock_flat", True, "flat", False),
        ("rock_flat_yields_sloped", True, "sloped", True),
        ("rock_sloped", True, "sloped", False),
    ]
    correct = {}
    shallow_err = {}
    wets = {}
    drys = {}
    print()
    for name, rt, shape, force_flat in arms:
        lvl, wet, dry, res = run_arm(d, own, rt, shape, force_flat)
        wets[name], drys[name] = wet, dry
        lvl_m = np.where(np.isnan(d["level"]), np.nan, lvl)
        s_sum, s_win, sw_m = c24.summary(lvl_m)
        gd_s, gd_w = np.maximum(own - s_sum, 0.0), np.maximum(own - s_win, 0.0)
        gd_riv = np.maximum(gd_s + (river - own), 0.0)
        mc = np.digitize(gd_s[ok], [1, 3])
        mc_riv = np.digitize(gd_riv[ok], [1, 3])
        correct[name] = (mc == seen_c).astype(float)
        shallow_err[name] = np.abs(gd_s[sh] - depth_s[sh])
        sw_all = {k: round(float(np.median(sw_m[ok & np.isin(rock, v)]) / np.median(swing[ok & np.isin(rock, v)])), 2) for k, v in c24.SWING_ROCKS.items()}
        sw_unc = {k: round(float(np.median(sw_m[ok & ~art & np.isin(rock, v)]) / np.median(swing[ok & ~art & np.isin(rock, v)])), 2) for k, v in c24.SWING_ROCKS.items()}
        w15 = float(np.mean(np.abs(np.log(np.maximum(sw_m[deep_ok], 1e-6) / np.maximum(swing[deep_ok], 1e-6))) < np.log(1.5)))
        wet_found = int(((mc == 0) & (seen_c == 0)).sum())
        wet_said = int((mc == 0).sum())
        wet_unconf_found = int(((np.digitize(gd_s[ok & ~art], [1, 3]) == 0) & (np.digitize(depth_s[ok & ~art], [1, 3]) == 0)).sum())
        wet_unconf_tot = int((np.digitize(depth_s[ok & ~art], [1, 3]) == 0).sum())
        print(
            f"{name:24s} right={correct[name].mean():.3f} (riv={np.mean(mc_riv == seen_c):.3f}) "
            f"wet={wet_found}/{int((seen_c == 0).sum())}(said={wet_said:2d}, unconf={wet_unconf_found}/{wet_unconf_tot}) "
            f"MAE_s={np.median(shallow_err[name]):.2f}m MAE_w={np.median(np.abs(gd_w[sh] - depth_w[sh])):.2f}m "
            f"w1.5={w15:.2f} res={res:.1e}"
        )
        print(f"    swings(all):    {sw_all}")
        print(f"    swings(unconf): {sw_unc}")

    print("\n=== Paired differences (90% 10-km block bootstrap, 3 seeds) ===")
    for a, b in [("rock_sloped", "rock_flat"), ("rock_sloped", "soil_flat"), ("rock_flat_yields_sloped", "rock_flat")]:
        m, lo, hi = block_ci(correct[a] - correct[b], squares[ok])
        ms, los, his = block_ci(shallow_err[a] - shallow_err[b], squares[sh])
        print(f"  {a} - {b}: right {m:+.3f} ({lo:+.3f} to {hi:+.3f}); shallow abs err {ms:+.2f}m ({los:+.2f} to {his:+.2f})")

    print("\n=== Habitat wetness (and drought index) on chalk, limestone, sandstone ===")
    habs = list(d["habitats"])
    for rk_name, kinds in (("chalk", ["chalk"]), ("limestone", ["limestone"]), ("sandstone", ["sandstone", "conglomerate_breccia"])):
        print(f"  {rk_name}:")
        for h in ("floodplain", "valley_floor", "lower_slope", "mid_slope"):
            hi = habs.index(h)
            q = np.isin(rock, kinds) & (d["area"][:, hi] > 0)
            if q.sum() >= 5:
                vals = "  ".join(f"{nm}={wets[nm][q, hi].mean():.3f}({drys[nm][q, hi].mean():.3f})" for nm in ("soil_flat", "rock_flat", "rock_sloped"))
                print(f"    {h:14s} (n={q.sum():3d}): {vals}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build")
