# ruff: noqa
"""Does a well's place between stream and ridge explain its swing, and how far do neighbours agree? Build wells only.

uv run --with scipy python experiments/rock_water_place.py ROCK RIVERS OUT      ROCK from rock_water.py
"""

import sys
import csv
import numpy as np
from scipy.spatial import cKDTree

z = np.load(sys.argv[1])
n = np.load(sys.argv[2])
at = {r["id"]: r for r in csv.DictReader(open("checks/data/wells.csv"))}
d = np.load("checks/data/wells.npz")
ids = [i for i in d["id"] if at[i]["part"] == "build"]
xy = np.array([[float(at[i]["x"]), float(at[i]["y"])] for i in ids])
c = n["cell"]
X = np.c_[c % 13200 * 50.0 + 25, 1_230_000 - (c // 13200) * 50.0 - 25]
T = cKDTree(X)
x = T.query(xy)[0]
R = 3000
N = np.array([len(v) for v in T.query_ball_point(xy, R)])
L = np.pi * R * R / (2 * np.maximum(N, 1) * 57)
np.savez(sys.argv[3], x=x, L=L)
u = np.clip(x / L, 0, 1)
shape = 1.5 * (1 - (1 - u) ** 2)
use = ~z["out"]
k = z["kind"]
sw = z["swing"]
M = [10, 20, 30, 45, 60, 90, 120, 180, 250, 350, 500, 700, 1000]
print(
    "x/L quantiles",
    np.quantile(x / L, [0.1, 0.25, 0.5, 0.75, 0.9]).round(2),
    "L",
    np.median(L).round(),
)
sq = np.array([at[i]["square"] for i in ids])
fold = np.array(
    [hash(int(s.split("_")[0]) * 7919 + int(s.split("_")[1]) * 104729) % 5 for s in sq]
)


def rank(a, b):
    return np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]


D = {
    "chalk": 180,
    "clay rocks": 90,
    "limestone": 60,
    "sandstone": 120,
    "young sands": 180,
}
s = np.array([z["size"][M.index(D[a]), i] for i, a in enumerate(k)])
for a in D:
    q = (k == a) & use
    print(
        a,
        "rank of swing/store with x/L",
        round(rank((sw / s)[q], (x / L)[q]), 2),
        "with height over stream",
        round(rank((sw / s)[q], z["over"][q]), 2),
        "with depth",
        round(rank((sw / s)[q], z["depth"][q]), 2),
    )
for name, f in (
    ("flat", np.ones(len(s))),
    ("parabola", np.maximum(shape, 0.1)),
    ("parabola floor .3", np.maximum(shape, 0.3)),
    ("0.5+parabola/2", 0.5 + shape / 2),
):
    pred = np.empty(len(s))
    ys = {}
    for a in D:
        ys[a] = round(float(np.median((s * f / sw)[(k == a) & use])), 3)
        for g in range(5):
            tr = (k == a) & use & (fold != g)
            te = (k == a) & (fold == g)
            pred[te] = (s * f)[te] / np.median((s * f / sw)[tr])
    e = np.abs(np.log(pred / sw))
    print(
        f"{name:18s} left-out squares: within 1.5 {np.mean(e[use] < np.log(1.5)):.0%}, deep {np.mean(e[use & (z['depth'] >= 3)] < np.log(1.5)):.0%}, middle factor {np.exp(np.median(e[use])):.2f}, yields",
        ys,
    )
print("--- chalk, streams from 16 km2")
big = n["area_km2"] >= 16
T2 = cKDTree(X[big])
q = (k == "chalk") & use
x2 = T2.query(xy)[0]
N2 = np.array([len(v) for v in T2.query_ball_point(xy, 8000)])
L2 = np.pi * 8000**2 / (2 * np.maximum(N2, 1) * 57)
u2 = np.clip(x2 / L2, 0, 1)
sh2 = 1.5 * (1 - (1 - u2) ** 2)
print(
    "rank with x/L",
    round(rank((sw / s)[q], (x2 / L2)[q]), 2),
    "with height over that stream",
    round(
        rank(
            (sw / s)[q],
            (
                np.array([float(at[i]["datum"]) for i in ids])
                - n["z"][big][T2.query(xy)[1]]
            )[q],
        ),
        2,
    ),
)
for nm, f in (("flat", np.ones(len(s))), ("parabola", np.maximum(sh2, 0.1))):
    m = np.median((s * f / sw)[q])
    e = np.abs(np.log(s * f / m / sw))[q]
    print(
        nm,
        "yield",
        m.round(3),
        "within 1.5",
        np.mean(e < np.log(1.5)).round(2),
        "middle factor",
        np.exp(np.median(e)).round(2),
    )
pair = []
for a in set(sq):
    j = np.flatnonzero((sq == a) & use)
    if len(j) == 2 and k[j[0]] == k[j[1]]:
        pair.append(abs(np.log(sw[j[0]] / sw[j[1]])))
print(
    "two wells of one rock in one 10 km square:",
    len(pair),
    "pairs, within 1.5",
    np.mean(np.array(pair) < np.log(1.5)).round(2),
    "middle factor",
    np.exp(np.median(pair)).round(2),
)
