"""Depth to water in soil tubes beside rivers, only for the sites named (river_soil_water.yaml).

uv run python experiments/riparian_levels.py ZIP SITES METADATA"""

import csv
import io
import re
import sys
import warnings
import zipfile

import numpy as np

warnings.simplefilter("ignore")
SITES = sys.argv[2].split(",")  # only these sites' columns are read
meta = {r["Header"]: r for r in csv.DictReader(open(sys.argv[3], encoding="utf-8-sig")) if r["Header"]}
z = zipfile.ZipFile(sys.argv[1])
n = [x for x in z.namelist() if x.endswith("_data.csv")][0]
f = csv.reader(io.TextIOWrapper(z.open(n), "utf-8-sig"))
h = [x.strip() for x in next(f)]
use = [i for i, x in enumerate(h) if x.split("_")[0].rstrip("0123456789") in SITES and ("WT" in x or "RiverSt" in x)]
print("columns", [h[i] for i in use])
T = []
V = []
for r in f:
    T.append(r[0])
    V.append([float(r[i]) if i < len(r) and re.fullmatch(r"-?\d+(\.\d+)?", r[i].strip()) else np.nan for i in use])
V = np.array(V)
print("first, last", T[0], T[-1])


def month(t):
    m = re.match(r"(\d+)[/-](\d+)[/-](\d+)", t)
    a, b, c = map(int, m.groups())
    return b


M = np.array([month(t) for t in T])
S = np.isin(M, [5, 6, 7, 8, 9])
W = np.isin(M, [12, 1, 2])
riv = {h[i].split("_")[0]: V[:, k] for k, i in enumerate(use) if "RiverSt" in h[i]}
for k, i in enumerate(use):
    if "WT" not in h[i]:
        continue
    g = float(meta[h[i]]["Height_at_soil_surface"])
    own = "Rugged" in meta[h[i]]["Data_measuring_device"]
    d = g - V[:, k]
    s = h[i].split("_")[0].rstrip("0123456789")
    R = g - riv[s]
    s_, w_ = d[S & ~np.isnan(d)], d[W & ~np.isnan(d)]
    print(
        f"{h[i]:8s}{'own ' if own else 'part'} days {np.sum(~np.isnan(d)) / 24:4.0f} summer {np.mean(s_):5.2f} winter {np.mean(w_) if len(w_) else np.nan:5.2f} within .3 {np.mean(s_ < 0.3):4.0%} .5 {np.mean(s_ < 0.5):4.0%} of summer; over ground {365 * np.nanmean(d[~np.isnan(d)] < 0):4.0f} d/yr | ground over river: summer middle {np.nanmedian(R[S]):5.2f} low {np.nanpercentile(R, 95):5.2f}"
    )
