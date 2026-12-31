"""How fast British rivers run down, and what the engine's own table sends them (experiments/engine_flow.yaml). Build gauges only.

uv run python experiments/engine_flow.py falls BASINS.npz NRFA_FOLDER
uv run python experiments/engine_flow.py flow STORE BASINS.npz NRFA_FOLDER LINES.npz     (WOLD_RAW_PATH set)"""

import csv
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numba as nb
import numpy as np

from wold import rivers

ROOT = Path(__file__).parents[1]
DAY0 = np.datetime64("2000-01-01")
NAMES = list(rivers.WAITS)
PART = "build"  # whose gauges


def basins(path):
    d = np.load(path)
    build = {r["id"] for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open()) if r["part"] == PART}
    k = np.array([str(int(i)) in build for i in d["id"]])
    km2 = d["km2"][k].astype(float)
    return d, [str(int(i)) for i in d["id"][k]], km2 / km2.sum(1, keepdims=True)


def lead(d, share):
    """The rock that leads in each basin."""
    group = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
    return np.stack([share[:, group == j].sum(1) for j in range(len(NAMES))], 1).argmax(1), group


def falls_of(q, least=10):
    """First and last day of each run of days, none above the one before, that lasts `least` days after its first."""
    down = np.r_[False, np.isfinite(q[1:]) & np.isfinite(q[:-1]) & (q[1:] <= q[:-1]) & (q[1:] > 0), False]
    turn = np.flatnonzero(down[1:] != down[:-1])
    return [(a, b) for a, b in zip(turn[::2], turn[1::2], strict=True) if b - a >= least]


def spread(v):
    v = np.asarray(v)[np.isfinite(v)]
    return f"{np.median(v):5.0f} ({np.percentile(v, 10):.0f} to {np.percentile(v, 90):.0f})" if len(v) >= 5 else "  few"


def falls():
    d, ids, share = basins(sys.argv[2])
    z = np.load(Path(sys.argv[3]) / "daily_build.npz")
    q = z["q"][[list(z["id"]).index(i) for i in ids]].astype(float)
    rock, _ = lead(d, share)
    area = np.array([int(i) // 1000 for i in ids])
    kept = [falls_of(v) for v in q]
    month = lambda a: int((DAY0 + int(a)).astype("datetime64[M]").astype(int) % 12) + 1  # noqa: E731
    cold = [np.array([month(a) in (11, 12, 1, 2, 3, 4) for a, _ in f], bool) for f in kept]
    log = np.log(np.where(q > 0, q, np.nan))
    sets = {"all": rock >= 0} | {n: rock == j for j, n in enumerate(NAMES)}
    print(f"{sum(map(len, kept))} falls of 10 days or more at {len(ids)} gauges, {sum(c.sum() for c in cold)} of them November to April")
    print("days to run down: middle gauge (10 to 90 % of gauges), for the middle fall and the slowest tenth")
    for season, when in (("November to April", True), ("May to October", False)):
        for first, least in ((5, 10), (3, 10), (10, 15)):
            mid, slow = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
            for g, f in enumerate(kept):
                m = [(b - a - first) / max(log[g, a + first] - log[g, b], 1e-9) for (a, b), c in zip(f, cold[g], strict=True) if c == when and b - a >= least]
                if len(m) >= 5:
                    mid[g], slow[g] = np.percentile(m, [50, 90], method="lower")
            print(f"  {season}, from day {first}")
            for t, on in sets.items():
                print(f"    {t:20s}{np.isfinite(mid[on]).sum():4d} gauges  middle fall {spread(mid[on])}  slowest tenth {spread(slow[on])}")
    print("\nis it still growing? The same falls throughout, all seasons and November to April")
    rng = np.random.default_rng(1)
    for title, windows in (("20 days or more", ((5, 10), (10, 15), (15, 20))), ("30 days or more", ((5, 10), (10, 15), (15, 20), (20, 30)))):
        for season, only in (("all seasons", False), ("November to April", True)):
            time = np.full((len(ids), len(windows)), np.nan)
            for g, f in enumerate(kept):
                use = [a for (a, b), c in zip(f, cold[g], strict=True) if b - a >= windows[-1][1] and (c or not only)]
                if len(use) >= 3:
                    time[g] = [(j - i) / max(np.mean([log[g, a + i] - log[g, a + j] for a in use]), 1e-9) for i, j in windows]
            on = np.isfinite(time[:, 0])
            if on.sum() < 10:
                print(f"  falls of {title}, {season}: too few gauges, {on.sum()}")
                continue
            ratio = time[:, -1] / time[:, -2]
            draws = [np.median(np.concatenate([ratio[on & (area == s)] for s in rng.choice(np.unique(area[on]), len(np.unique(area[on])))])) for _ in range(1000)]
            print(f"  falls of {title}, {season}, 3 or more at {on.sum()} gauges: days {list(windows)}: {np.median(time[on], 0).round().astype(int).tolist()}; last over the one before {np.median(ratio[on]):.2f} ({np.percentile(draws, 5):.2f} to {np.percentile(draws, 95):.2f})")
            for j, n in enumerate(NAMES):
                if (on & (rock == j)).sum() >= 5:
                    print(f"    {n:20s}{(on & (rock == j)).sum():4d}  {np.median(time[on & (rock == j)], 0).round().astype(int).tolist()}")


def sent(e, air, years, settle=3):
    """What the engine sends its streams less what it takes, mm by month, the mean of the recorded years."""
    tas, pr, pet = air
    at, off = years
    n, out = len(off["tas"]), np.zeros_like(tas)
    for y in range(-settle, n):
        k = max(y, 0)
        for m in range(12):
            before = e.books[0, :, 3].copy()
            e.month((tas[:, m] + off["tas"][k][at, m])[None], (pr[:, m] * off["pr"][k][at, m])[None], (pet[:, m] * off["pet"][k][at, m])[None])
            if y >= 0:
                out[:, m] += (e.books[0, :, 3] - before) / n
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError(f"the books are {np.abs(e.residual()).max():.1e} mm out")
    return out


def flow():
    from daily_flows import places
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from sun_wind_evaporation import forms

    from wold import habitat
    from wold.engine import Engine
    from wold.engine.site import read_cells
    from wold.sources import Raw
    from wold.sources.records import haduk_years
    from wold.store import fetch

    d, ids, share = basins(sys.argv[3])
    f, raw = fetch(BRITAIN, "open", sys.argv[2]).fields, Raw.default(download=False)
    at = places(d, f)
    pet = forms(raw, f)["FAO 56"].reshape(-1, 12)
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1)]
    row, col = np.divmod(at[use], 660)
    air = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    rock, group = lead(d, share)
    group = group[use]
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    whole = habitat.runoff(*air[1:])
    total = {}
    for r in csv.DictReader((Path(sys.argv[4]) / "monthly_build.csv").open()):
        total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    months = np.array([[np.mean(total[i, m]) for m in range(12)] for i in ids])

    held = np.array(list(rivers.RECORDED.values()))[group][:, None]
    off = rivers.to_year(rivers.soil_runoff(*air, years=years), whole)
    arms = {"soil, waits": (1 - held) * off + held * rivers.wait(off, rivers.RECORDED_DAYS), "soil, no wait": off}
    own = {"plain table": rivers.soil_runoff(*air, table="simple", years=years)}
    p, _ = read_cells(sys.argv[2], BRITAIN, row, col)
    p = replace(p, to_channel=to_channel(sys.argv[5], np.c_[row, col]))
    for name, how in (("engine as it is", {}), ("engine, by rock", {"rock_table": True})):
        own[name] = sent(Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **how), air, years)
    arms |= {k: rivers.to_year(v, whole) for k, v in own.items()}
    rain = w @ air[1].sum(1)
    sets = {"all": rain > 0} | {n: rock == j for j, n in enumerate(NAMES)} | {"under 800 mm": rain < 800, "over 1500 mm": rain >= 1500}
    print(f"{len(ids)} build gauges, {len(use)} squares. Yearly flow, mm, middle basin: river map {np.median(w @ whole):.0f},", ", ".join(f"{k} {np.median(w @ v.sum(1)):.0f}" for k, v in own.items()))
    swing = lambda v: v[:, [11, 0, 1]].mean(1) / v[:, 5:8].mean(1)  # noqa: E731
    real = months / months.mean(1, keepdims=True)
    for t, on in sets.items():
        print(f"{t}, {on.sum()}")
        for name, cells in arms.items():
            v = w @ cells
            v = v / v.mean(1, keepdims=True)
            dry = v[:, 5:8].mean(1) <= 0
            bias = np.where(dry, np.inf, np.log(np.where(dry, 1, swing(np.where(dry[:, None], 1, v)) / swing(real))))
            low = np.median((v[:, 5:8].mean(1) / real[:, 5:8].mean(1))[on])
            print(f"  {name:18s}winter over summer {np.exp(np.median(np.abs(bias[on]))):5.3f} out, within 1.5 {np.mean(np.abs(bias[on]) <= np.log(1.5)):4.0%}, bias {np.exp(np.median(bias[on])):5.2f}, nothing in summer {dry[on].sum()}"
                  f"; each month {np.median(np.abs(v - real).mean(1)[on]):.3f}; summer flow over measured {low:.2f}")
    print("middle river's months over its mean, January to December")
    print("  measured          ", np.median(real, 0).round(2).tolist())
    for name, cells in arms.items():
        v = w @ cells
        print(f"  {name:18s}", np.median(v / v.mean(1, keepdims=True), 0).round(2).tolist())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(4)
    globals()[sys.argv[1]]()
