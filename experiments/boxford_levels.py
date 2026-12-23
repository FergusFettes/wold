"""Depth to water in peat, gravel and chalk at Boxford (river_soil_water.yaml).

uv run python experiments/boxford_levels.py FOLDER"""

import csv
import datetime as dt
import sys
import warnings
from collections import defaultdict

import numpy as np

warnings.simplefilter("ignore")
R = sys.argv[1] + "/data/"
g = {r["id"].lower(): float(r["Ground level"]) for r in csv.DictReader(open(R + "Piezometer_Datums_Ground_Levels.csv", encoding="utf-8-sig"))}


def daily(f):
    s = defaultdict(lambda: [0.0, 0])
    with open(R + f, encoding="utf-8-sig") as fh:
        h = [x.strip().lower() for x in next(fh).split(",")]
        for line in fh:
            p = line.rstrip("\n\r").split(",")
            day = p[0][:10]
            for k, v in zip(h[1:], p[1:]):
                if v:
                    try:
                        q = s[k, day]
                        q[0] += float(v)
                        q[1] += 1
                    except ValueError:
                        pass
    out = defaultdict(dict)
    for (k, day), (a, n) in s.items():
        out[k][dt.datetime.strptime(day, "%d/%m/%Y").date()] = a / n
    return out


P = daily("Peat_Piezometer_Logged_Heads.csv")
G = daily("Gravel_Piezometer_Logged_Heads.csv")


def stat(k, D):
    d = D[k]
    s = np.array([g[k] - v for t, v in d.items() if 5 <= t.month <= 9])
    w = np.array([g[k] - v for t, v in d.items() if t.month in (12, 1, 2)])
    return s, w


for name, D in (("peat", P), ("gravel", G)):
    rows = [(k, *stat(k, D)) for k in sorted(D, key=lambda x: (len(x), x)) if k in g]
    rows = [r for r in rows if len(r[1]) > 120]
    print(
        name,
        len(rows),
        "tubes: summer",
        np.round(np.percentile([np.mean(r[1]) for r in rows], [0, 25, 50, 75, 100]), 2),
        "winter",
        np.round(np.percentile([np.mean(r[2]) for r in rows if len(r[2]) > 50], [0, 25, 50, 75, 100]), 2),
        "summer share within 0.3, 0.5 m",
        round(np.mean([np.mean(r[1] < 0.3) for r in rows]), 2),
        round(np.mean([np.mean(r[1] < 0.5) for r in rows]), 2),
        "over ground all year days/yr",
        round(365 * np.mean([np.mean(np.array([g[r[0]] - v for v in D[r[0]].values()]) < 0) for r in rows]), 0),
    )
both = []
for k in P:
    q = k[:-1] + "g"
    if q in G and k in g and q in g:
        c = sorted(set(P[k]) & set(G[q]))
        x = np.array([P[k][t] - G[q][t] for t in c])
        if len(c) > 120:
            both.append((k[:-1], len(c), x.mean(), np.abs(x).mean()))
print("peat head less gravel head, m, by spot", [(a, n, round(b, 2), round(c, 2)) for a, n, b, c in both])
m = list(csv.DictReader(open(R + "Manual_Observations.csv", encoding="utf-8-sig")))
for c, p in (("3c", "3p"), ("22c", "4p"), ("23c", "3p")):
    x = [(float(r[c]), float(r["3g"] or "nan"), float(r["3p"] or "nan")) for r in m if r[c]]
    x = np.array(x)
    print(c, "ground", g.get(c), "dips", len(x), "chalk head less 3g", np.round(np.nanmean(x[:, 0] - x[:, 1]), 2), "less 3p", np.round(np.nanmean(x[:, 0] - x[:, 2]), 2))
# months of peat depth for the comparison
mon = defaultdict(list)
for k in P:
    if k in g:
        for t, v in P[k].items():
            mon[t.year, t.month].append(g[k] - v)
print({f"{y}-{q:02d}": round(float(np.mean(v)), 2) for (y, q), v in sorted(mon.items())})
