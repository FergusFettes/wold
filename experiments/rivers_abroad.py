"""Paper steps for a test of the wait by rock on rivers abroad (experiments/rivers_abroad.yaml). No flow from abroad is opened here.

uv run --with pandas python experiments/rivers_abroad.py rocks SETS_FOLDER SPLIT.csv     # shares of wold's river groups, snow and height, from the sets' descriptions
uv run python experiments/rivers_abroad.py gain BASINS.npz NRFA_FOLDER              # what rock is worth on the British build gauges, and how well it could be seen
uv run python experiments/rivers_abroad.py weather STORE BASINS.npz                 # what one weather a basin, and wind of 2 m/s, do to the months wold makes
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))

from wold import rivers

SHARE = np.array(list(rivers.RECORDED.values()))  # chalk, limestone, sand and sandstone, other
SMALL = 1000  # km2


def germany(folder):
    """Kept basins and their shares of limestone, sand and sandstone, other."""
    import pandas as pd

    t, c, h, u = (pd.read_csv(f"{folder}/de/CAMELS_DE_{k}_attributes.csv", index_col="gauge_id") for k in ("topographic", "climatic", "hydrogeology", "humaninfluence"))
    lime = h.cavity_fissure_karst_perc / 100
    sand = (h.aquifer_perc / 100 - lime).clip(0)
    out = pd.DataFrame({"chalk": 0.0, "limestone": lime, "sand and sandstone": sand, "other": (1 - lime - sand).clip(0), "loose": h.consolidation_unconsolidated_rock_perc / 100, "snow": c.frac_snow,
                        "high": t.elev_mean, "east": t.gauge_easting, "north": t.gauge_northing, "state": t.federal_state})
    return out[(t.area < SMALL) & ~(u.dams_num.fillna(0) > 0)]


def denmark(folder):
    import pandas as pd

    g, c, t = (pd.read_csv(f"{folder}/dk/{k}.csv", index_col="catch_id") for k in ("geology", "climate", "topography"))
    on = t.gauged_type.astype(str).str.upper().eq("TRUE") & (t.catch_area / 1e6 < SMALL) & ((31 * t.gauge_record_pct / 100).round(1) >= 20)
    sand = g[["pct_aeolain_sand", "pct_marine_sand", "pct_beach", "pct_glaf_sand", "pct_down_sand"]].sum(axis=1).clip(0, 100) / 100
    return pd.DataFrame({"sand and sandstone": sand, "other": 1 - sand, "chalk_d": g.chalk_d, "snow": c.frac_snow, "high": t.elev_mean})[on]


def parts():
    """Each used basin's groups by the part it was dealt to. The blocks are squares of 50 km, by the gauge, since neighbours are alike."""
    import pandas as pd

    s = pd.read_csv(sys.argv[3], dtype={"gauge_id": str}).query("use == 'yes'").set_index("gauge_id")
    d, k = germany(sys.argv[2]), denmark(sys.argv[2])
    k.index = k.index.astype(str)
    k = k.assign(chalk=0.0, limestone=0.0, loose=1.0)
    v = pd.concat([d, k])[["chalk", "limestone", "sand and sandstone", "other", "loose", "snow", "high"]].join(s[["set", "part", "lon", "lat", "years"]], how="inner")
    print(f"{len(s)} used basins dealt, {len(v)} with descriptions here")
    v["block"] = (v.lon * 111 * 0.64 // 50).astype(int).astype(str) + "_" + (v.lat * 111 // 50).astype(int).astype(str)
    v["wait"] = v[list(rivers.RECORDED)].to_numpy() @ SHARE
    solid = v[(v.loose < 1 / 3) | (v.set == "CAMELS-DK")]
    for part in ("build", "test", "sealed"):
        for name, a in (("all", v[v.part == part]), ("rock known", solid[solid.part == part])):
            print(f"{part}, {name}: {len(a)} basins ({(a.set == 'CAMELS-DK').sum()} Danish) in {a.block.nunique()} blocks; two thirds or more of", {g: int((a[g] >= 2 / 3).sum()) for g in rivers.RECORDED},
                  f"; share that waits {np.percentile(a['wait'], [10, 50, 90]).round(2)}, spread {a['wait'].std():.3f}; snow 10 % {int((a.snow >= 0.1).sum())}, 15 % {int((a.snow >= 0.15).sum())}; over 600 m {int((a.high > 600).sum())}")


def rocks():
    parts()
    groups = list(rivers.RECORDED)
    d, k = germany(sys.argv[2]), denmark(sys.argv[2])
    for name, v in (("Germany", d), ("Germany, solid rock on two thirds", d[d.loose < 1 / 3])):
        wait = v[groups].to_numpy() @ SHARE
        print(f"{name}, {len(v)}: two thirds or more of one group", {g: int((v[g] >= 2 / 3).sum()) for g in groups}, f"none {int((v[groups].max(axis=1) < 2 / 3).sum())}; share that waits, 10, 50, 90 %: {np.percentile(wait, [10, 50, 90]).round(2)}, spread {wait.std():.3f}")
        print(f"  snow a tenth of the rain or more {int((v.snow >= 0.1).sum())}, 15 % {int((v.snow >= 0.15).sum())}; mean height over 600 m {int((v.high > 600).sum())}, 800 m {int((v.high > 800).sum())}")
    wait = k["sand and sandstone"] * SHARE[2] + k["other"] * SHARE[3]
    print(f"Denmark, {len(k)}: sand on two thirds {int((k['sand and sandstone'] >= 2 / 3).sum())}, other {int((k['other'] >= 2 / 3).sum())}; chalk under 10, 20, 50 m down {[int((k.chalk_d < m).sum()) for m in (10, 20, 50)]}; spread {wait.std():.3f}; snow a tenth or more {int((k.snow >= 0.1).sum())}")


def gain():
    import engine_flow as ef
    import two_outlets as two

    r = two.Rivers(*sys.argv[2:4])
    off = r.gain.reshape(len(r.gain), -1, 12).mean(1)
    late = rivers.wait(off, rivers.RECORDED_DAYS)
    now, slow, total = r.w @ off, r.w @ late, (r.w @ off).sum(1)
    shape = np.stack([r.w @ (off.sum(1) * (r.group == j)) for j in range(4)], 1) / total[:, None]  # share of the basin's water by group
    area = np.array([int(i) // 1000 for i in r.ids])

    def made(held):
        v = (1 - held[:, None]) * now + held[:, None] * slow
        return v / v.mean(1, keepdims=True)

    rng = np.random.default_rng(1)
    for name, on in (("all", np.ones(len(area), bool)), ("no chalk to speak of", shape[:, 0] < 0.05)):
        held, real = shape[on] @ SHARE, r.real[on]
        of = lambda h, on=on, real=real: np.abs(made(h)[on] - real).mean(1)  # noqa: E731
        put = lambda h, on=on: np.bincount(np.flatnonzero(on), h, len(on))  # noqa: E731
        same = np.array([np.abs(np.median(real[area[on] != a], 0) / np.median(real[area[on] != a], 0).mean() - v).mean() for a, v in zip(area[on], real, strict=True)])
        rule, one = of(put(held)), of(put(np.full(on.sum(), held.mean())))
        mixed = np.mean([of(put(rng.permutation(held))) for _ in range(300)], 0)
        near = np.min([of(put(np.full(on.sum(), h))) for h in np.arange(0, 1.01, 0.1)], 0)
        print(f"{name}, {on.sum()} gauges in {len(set(area[on]))} areas: share that waits {np.percentile(held, [10, 50, 90]).round(2)}, spread {held.std():.3f}")
        print(f"  each month, middle (mean) river: same year {np.median(same):.3f} ({same.mean():.3f}), rock {np.median(rule):.3f} ({rule.mean():.3f}), one share for all {np.median(one):.3f} ({one.mean():.3f}),"
              f" rock shuffled {np.median(mixed):.3f} ({mixed.mean():.3f}), each river's own best share {np.median(near):.3f} ({near.mean():.3f})")
        for t, other in (("shuffled", mixed), ("one share", one), ("same year", same)):
            by = [(rule - other)[area[on] == a] for a in sorted(set(area[on]))]
            draws = np.array([np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(2000)])
            print(f"  rock less {t:9s}: mean {(rule - other).mean():+.4f}, 90 % over areas {np.percentile(draws, 5):+.4f} to {np.percentile(draws, 95):+.4f}; standard error {draws.std():.4f}, {len(by)} areas")
    print("  rock groups that lead:", {n: int((r.rock == j).sum()) for j, n in enumerate(ef.NAMES)})


def weather():
    from daily_flows import places
    from wold.history.guard import BRITAIN

    from wold.grid import Grid
    from wold.sources import Raw, climate
    from wold.store import fetch
    import engine_flow as ef

    d, _, share = ef.basins(sys.argv[3])
    f, raw = fetch(BRITAIN, "open", sys.argv[2]).fields, Raw.default(download=False)
    grid, high = Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float))
    true, read = climate.sunny(raw, grid, high).reshape(-1, 12), climate._uk
    calm = 2.0 / (4.87 / np.log(67.8 * 10 - 5.42))  # 2 m/s at 2 m, as FAO-56 has it where there is no wind, said at 10 m
    climate._uk = lambda path, k: (lambda a, t, res: (np.where(np.isfinite(a), calm, a) if k == "sfcWind" else a, t, res))(*read(path, k))
    still = climate.sunny(raw, grid, high).reshape(-1, 12)
    at = places(d, f)
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(true[at[use]]).all(1)]
    w, group = share[:, use] / share[:, use].sum(1, keepdims=True), rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])[use]
    tas, pr, held = d["tas"][use].astype(float), d["pr"][use].astype(float), SHARE[group][:, None]
    pet, dull = true[at[use]].astype(float), still[at[use]].astype(float)
    flow = lambda v, h: (1 - h) * v + h * rivers.wait(v, rivers.RECORDED_DAYS)  # noqa: E731
    norm = lambda v: v / v.mean(1, keepdims=True)  # noqa: E731
    own = w @ flow(rivers.soil_runoff(tas, pr, pet), held)
    lump = (w @ tas, w @ pr, w @ pet)
    arms = {"one weather a basin": flow(rivers.soil_runoff(*lump), w @ held), "wind of 2 m/s": w @ flow(rivers.soil_runoff(tas, pr, dull), held), "both": flow(rivers.soil_runoff(*lump[:2], w @ dull), w @ held)}
    print(f"{len(w)} basins, {len(use)} squares, the average year. Evaporation {np.median(w @ pet.sum(1)):.0f} mm a year, with wind of 2 m/s {np.median(w @ dull.sum(1)):.0f}")
    for name, v in arms.items():
        far = np.abs(norm(v) - norm(own)).mean(1)
        print(f"  {name:22s}moves each month by {np.median(far):.3f} of the mean flow, nine in ten under {np.percentile(far, 90):.3f}; year's flow by {np.median(v.sum(1) / own.sum(1) - 1):+.1%}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]]()
