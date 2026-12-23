"""How much runoff waits in the rock, and how long, fitted to winter over summer flow of the build gauges; and which yearly total fits them.

uv run python experiments/river_season.py out/rivers/basins.npz"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from wold import habitat, rivers
from wold.engine import Engine, Places
from wold.rivers import wait

ROOT = Path(__file__).parents[1]
flow = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/raw/nrfa/river_flows.csv"))}  # experiments/split_gauges.py
rows = {r["id"]: r | flow[r["id"]] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
d = np.load(sys.argv[1])
k = np.array([str(int(i)) in rows for i in d["id"]])
km2, g = d["km2"][k].astype(float), [rows[str(int(i))] for i in d["id"][k]]
seen = {c: np.array([float(r[c]) for r in g]) for c in ("mean_q", "jja_q", "djf_q")}
basin = np.array([str(int(r["id"]) // 1000) for r in g])
ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
tas, pr, pet = (np.nan_to_num(d[c].astype(float)) for c in ("tas", "pr", "pet"))
q = np.where(ok[:, None], rivers.monthly_runoff(tas, pr, pet, table="simple"), 25.0)
GROUPS = tuple(rivers.WAITS)
N = len(GROUPS)
group = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
to_m3s = 1e3 / (rivers.YEAR_S / 12)
part = np.stack([km2 @ (q * (group == j)[:, None]) for j in range(N)]) * to_m3s  # group, gauge, month
ratio = lambda f: f[:, [11, 0, 1]].mean(1) / f[:, 5:8].mean(1)  # noqa: E731
real = seen["djf_q"] / seen["jja_q"]


def flow(p):
    share, days = p[:N], np.exp(p[N])
    return sum((1 - s) * part[j] + s * wait(part[j], days) for j, s in enumerate(share))


def fit(on):
    # Shares lean weakly to one common value, so a group few gauges hold is not set by one of them.
    f = lambda p: np.r_[np.log(ratio(flow(p)) / real)[on], (p[:N] - p[:N].mean()) * 0.5]  # noqa: E731
    return least_squares(f, [0.5] * N + [np.log(90)], bounds=([0] * N + [np.log(20)], [1] * N + [np.log(1500)]), loss="soft_l1", f_scale=0.3).x


def tell(name, m):
    e = np.exp(np.abs(np.log(m / real)))
    print(f"{name:34s} middle {np.median(e):.2f}, within 1.5 {np.mean(e <= 1.5):.0%}, model over seen {np.median(m / real):.2f}, rank {np.corrcoef(m.argsort().argsort(), real.argsort().argsort())[0, 1]:.2f}")


total = km2.sum(1)
print(len(g), "build gauges. Share of their land:", dict(zip(GROUPS, (np.array([(km2 @ (group == j)).sum() for j in range(N)]) / total.sum()).round(2), strict=True)))
tell("no waiting", ratio(part.sum(0)))
tell("the same everywhere", np.full(len(g), np.median(real)))
p = fit(np.ones(len(g), bool))
print("share that waits:", dict(zip(GROUPS, p[:N].round(2), strict=True)), f"for {np.exp(p[N]):.0f} days")
tell("fitted to all", ratio(flow(p)))
names, out = np.unique(basin), np.zeros(len(g))
for fold in range(6):
    held = np.isin(basin, names[fold::6])
    pf = fit(~held)
    out[held] = ratio(flow(pf))[held]
    print("  fold", fold, pf[:N].round(2), f"{np.exp(pf[N]):.0f} days")
tell("fitted to other basins", out)

# Yearly totals, by the rain that falls on the basin.
one = np.ones((len(tas), 1))
e = Engine(Places(["c"] * len(tas), ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((len(tas), 1), "silt_loam")), ["fine"], ["simple"], ["off"], cover="grass")
for _ in range(4):
    before = e.books[0, :, 3].copy()
    for m in range(12):
        e.month(tas[None, :, m], pr[None, :, m], pet[None, :, m])
year = {"habitat": np.where(ok, habitat.runoff(pr, pet), 300), "engine": np.where(ok, e.books[0, :, 3] - before, 300)}
rain, obs = km2 @ pr.sum(1) / total, seen["mean_q"] / total * rivers.YEAR_S / 1e3
print("yearly runoff, mm: rain band, gauges, seen, then each rule's middle, its middle ratio to seen and share within 1.25")
for lo, hi in ((0, 700), (700, 1000), (1000, 1500), (1500, 9999), (0, 9999)):
    b = (rain >= lo) & (rain < hi)
    line = f"{lo:5d}-{hi:<5d} {b.sum():4d} {np.median(obs[b]):6.0f}"
    for name, v in year.items():
        r = (km2 @ v / total / obs)[b]
        line += f" | {name} {np.median((km2 @ v / total)[b]):5.0f} {np.median(r):.2f} {np.mean(np.abs(np.log(r)) <= np.log(1.25)):.0%}"
    print(line)
