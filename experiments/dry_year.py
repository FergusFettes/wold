"""Where does the engine lose the year's water of dry country? British build basins, one thing changed at a time (experiments/dry_year.yaml, issue 207).

uv run python experiments/dry_year.py run [dry]     # each arm's year by square; `dry` is the second look. No flow. Seven minutes and two. WOLD_RAW_PATH and WOLD_GB_STORE set
uv run python experiments/dry_year.py tell     # by rain, against the river map's formula; and on rivers without towns, against the gauges"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "checks"), str(Path(__file__).parent)]
import engine_rivers as er  # noqa: E402
import one_table as ot  # noqa: E402

OUT = ROOT / "out/dutch/dry_year"
ARMS = {  # soil, table, land, passes, recorded years
    "as check 3.16": ("detailed", "simple", "grass", 0.0, True),
    "no table": ("detailed", "off", "grass", 0.0, True),
    "crops and towns": ("detailed", "simple", "fields", 0.0, True),
    "rain passes": ("detailed", "simple", "grass", 2.0, True),
    "crops, towns, passes": ("detailed", "simple", "fields", 2.0, True),
    "no table, crops, towns": ("detailed", "off", "fields", 0.0, True),
    "average year": ("detailed", "simple", "grass", 0.0, False),
    "no table, map's soil": ("map", "off", "grass", 0.0, True),
}
# The second look, on the squares of the 30 dry rivers alone. The first look's two soils without a table differ in depth and in how they dry; here one goes at a time. The last number is the most a soil may be deep, m
DRY = {
    "no table, one layer": ("fine", "off", "grass", 0.0, True, 9.0),
    "no table, 1 m": ("detailed", "off", "grass", 0.0, True, 1.0),
    "no table, one layer, 1 m": ("fine", "off", "grass", 0.0, True, 1.0),
    "1 m": ("detailed", "simple", "grass", 0.0, True, 1.0),
    "0.7 m": ("detailed", "simple", "grass", 0.0, True, 0.7),
    "1 m, crops, towns": ("detailed", "simple", "fields", 0.0, True, 1.0),
    "1 m, crops, towns, passes": ("detailed", "simple", "fields", 2.0, True, 1.0),
    "as check 3.16, again": ("detailed", "simple", "grass", 0.0, True, 9.0),
}
BANDS = {"under 800 mm": (0, 800), "800 to 1500": (800, 1500), "over 1500": (1500, 1e9)}


def one(name) -> None:
    """The arm's year in mm: what each square sends, and by kind of land what it evaporates and what roots drew up from water under them."""
    import numba as nb

    from wold import rivers
    from wold.engine import Engine
    from wold.engine.site import read_cells
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel

    nb.set_num_threads(1)
    soil, table, land, passes, recorded, *most = (ARMS | DRY)[name]
    ids, w, row, col, (tas, pr, pet), (at, off), whole, _ = ot.ground()
    if land == "fields":
        pet = pet * ot.thirst(ids, w)
    if most:
        dry = w @ pr.sum(1) < 800
        s = (w[dry] > 0).any(0)
        ids, w, row, col, tas, pr, pet, at, whole = [i for i, d in zip(ids, dry, strict=True) if d], w[dry][:, s], row[s], col[s], tas[s], pr[s], pet[s], at[s], whole[s]
    if soil == "map":
        q = rivers.soil_runoff(tas, pr, pet, years=(at, off), passes=passes).sum(1)
        np.savez(OUT / f"{name}.npz", sent=q, whole=whole, rain=pr.sum(1), w=w, id=ids)
        return
    p, _ = read_cells(er.STORE, BRITAIN, row, col)
    from dataclasses import replace

    if most:
        p = replace(p, soil_depth=np.minimum(p.soil_depth, most[0]))
    e = Engine(replace(p, to_channel=to_channel(er.NETWORK, np.c_[row, col])), [soil], [table], ["off"], cover="grass", passes=passes)
    n = len(off["tas"])
    sums = {k: np.zeros(p.area.shape) for k in ("evap", "risen", "want")}
    sent = np.zeros(len(tas))
    for y in range(-er.SETTLE, n if recorded else 1):
        before = e.books[0, :, 3].copy()
        for m in range(12):
            t, r, v = (off[k][max(y, 0)][at, m] for k in ("tas", "pr", "pet")) if recorded else (0, 1, 1)
            f = e.month((tas[:, m] + t)[None], (pr[:, m] * r)[None], (pet[:, m] * v)[None])
            if y >= 0:
                for k in sums:
                    sums[k] += f[k][0] * p.area / (n if recorded else 1)
        if y >= 0:
            sent += (e.books[0, :, 3] - before) / (n if recorded else 1)
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    np.savez(OUT / f"{name}.npz", sent=sent, whole=whole, rain=pr.sum(1), w=w, id=ids, area=p.area, kinds=p.habitats, **sums)


def run(which="first") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(one, {"first": ARMS, "dry": DRY}[which]))


def line(name, made, flow, area) -> None:
    r = np.maximum(made, 1) / flow
    print(f"    {name:26s}{np.median(r):.2f}  {np.median(made - flow):+5.0f}  {np.median(er.factor(r, 1)):.2f}   " + "mean miss {:+.0f} ({:+.0f} to {:+.0f})".format(*ot.drawn(made - flow, area)))


def tell() -> None:
    a = {k: np.load(OUT / f"{k}.npz") for k in ARMS}
    z = a["as check 3.16"]
    rain, whole, w, ids = z["rain"], z["whole"], z["w"], list(z["id"])
    print("SQUARES of these basins, mean mm a year; the river map's formula, then each arm")
    for b, (lo, hi) in BANDS.items():
        s = (rain >= lo) & (rain < hi)
        print(f"  {b}, {s.sum()} squares: map {whole[s].mean():.0f};", "; ".join(f"{k} {v['sent'][s].mean():.0f}" for k, v in a.items()))
        kinds = z["kinds"]
        print("     drawn up from water under roots, mm over the square, by land:", {str(k): round(float(z["risen"][s, i].mean()), 1) for i, k in enumerate(kinds) if z["risen"][s, i].mean() > 0.5},
              "| that land's evaporation in its own mm", {str(k): round(float(z["evap"][s, i].sum() / z["area"][s, i].sum())) for i, k in enumerate(kinds) if z["area"][s, i].sum() > 0}, "asked", {str(k): round(float(z["want"][s, i].sum() / z["area"][s, i].sum())) for i, k in enumerate(kinds) if z["area"][s, i].sum() > 0})
    km2 = {r["id"]: float(r["area_km2"]) for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open())}
    flow = er.months("build", ids).mean(1) * 86400 * 365.25 / np.array([km2[i] for i in ids]) / 1000
    town = {r["id"]: r["below_towns"] == "1" for r in csv.DictReader((ROOT / "checks/data/below_towns.csv").open())}
    clear, wet, area = np.array([not town[i] for i in ids]), w @ rain, np.array([int(i) // 1000 for i in ids])
    again = {k: np.load(OUT / f"{k}.npz") for k in DRY if (OUT / f"{k}.npz").exists()}
    print("RIVERS without towns: made over measured, middle; mm made less measured, middle; times out, middle")
    made = {"the river map": w @ whole} | {k: w @ v["sent"] for k, v in a.items()}
    for b, (lo, hi) in BANDS.items():
        s = clear & (wet >= lo) & (wet < hi)
        print(f"  {b}, {s.sum()} rivers in {len(set(area[s]))} areas, measured {np.median(flow[s]):.0f} mm")
        for k, v in made.items():
            line(k, v[s], flow[s], area[s])
        if lo == 0:
            for k, v in again.items():
                line(k, np.array([dict(zip(v["id"], v["w"] @ v["sent"], strict=True))[i] for i in np.array(ids)[s]]), flow[s], area[s])


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"run": run, "tell": tell}[sys.argv[1]](*sys.argv[2:])
