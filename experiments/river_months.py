"""Shares that wait and days waited, fitted to all twelve months of the build gauges (river_months.yaml).

uv run python experiments/river_months.py out/rivers/basins.npz     (under a minute; WOLD_RAW_PATH set)"""

import csv
import sys

import numpy as np
from autumn_rise import ROOT, climb, nearest, runoff, seen, winter
from scipy.optimize import least_squares

from wold import rivers
from wold.sources import Raw


def flow(p, q, part, lime):
    """(gauges, 12). `p` is a share for each rock group, then the log of the days, one for all or one for chalk and limestone and one for the rest."""
    n, out = part.shape[1], np.zeros_like(q)
    for days, cols in ((p[n], lime), (p[-1], ~lime)):
        out += (part[:, cols].sum(1) - part[:, cols] @ p[:n][cols])[:, None] * q + (part[:, cols] @ p[:n][cols])[:, None] * rivers.wait(q, np.exp(days))
    return out


def fit(q, part, months, lime, waits, to):
    n = part.shape[1]
    real = months / months.mean(1, keepdims=True)

    def miss(p):
        v = flow(p, q, part, lime)
        v = v / v.mean(1, keepdims=True)
        seasons = np.log(winter(v) / winter(real))
        away = seasons if to == "seasons" else (np.log(np.maximum(v, 0.01) / real) / np.sqrt(12)).ravel()
        return np.r_[away, (p[:n] - p[:n].mean()) * 0.5]

    return least_squares(miss, [0.5] * n + [np.log(90)] * waits, bounds=([0] * n + [np.log(20)] * waits, [1] * n + [np.log(1500)] * waits), loss="soft_l1", f_scale=0.3).x


def left_out(q, part, months, basin, *how):
    out, names = np.zeros_like(q), np.unique(basin)
    for fold in range(6):
        k = np.isin(basin, names[fold::6])
        out[k] = flow(fit(q[~k], part[~k], months[~k], *how), q[k], part[k], how[0])
    return out


def score(v, months) -> dict[str, np.ndarray]:
    return {"swing": np.log(winter(v) / winter(months)), "month": np.abs(v / v.mean(1, keepdims=True) - months / months.mean(1, keepdims=True)).mean(1), "late": climb(v) - climb(months)}


def main(path: str) -> None:
    d = np.load(path)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    tas, pr, pet = (share @ np.where(ok[:, None], np.nan_to_num(d[c].astype(float)), 0) / (share @ ok)[:, None] for c in ("tas", "pr", "pet"))
    group = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
    part = np.stack([share[:, group == j].sum(1) for j in range(len(rivers.WAITS))], 1)
    basin, months, names = np.array([int(i) // 1000 for i in ids]), seen(ids), list(rivers.WAITS)
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    q = {"average year": runoff(tas, pr, pet, None, "off"), "recorded years": runoff(tas, pr, pet, nearest(Raw.default(download=False), x, y), "off")}
    lime, rain, lead = np.array([n in ("chalk", "limestone") for n in names]), pr.sum(1), part.argmax(1)
    sets = {"all": rain > 0} | {n: lead == j for j, n in enumerate(names)} | {"rain under 800": rain < 800, "over 1500": rain >= 1500}
    for year, r in q.items():
        now = np.array([rivers.WAITS[n] for n in names] + [np.log(rivers.P["wait_days"])])
        out = {"the rule as it is": flow(now, r, part, lime), "seasons, left out": left_out(r, part, months, basin, lime, 1, "seasons"),
               "months, left out": left_out(r, part, months, basin, lime, 1, "months"), "months, two waits": left_out(r, part, months, basin, lime, 2, "months")}
        print(f"{year}, {len(ids)} gauges")
        for w in (1, 2):
            p = fit(r, part, months, lime, w, "months")
            print(f"  fitted to all, {w} wait: shares {dict(zip(names, p[:4].round(2).tolist(), strict=True))}, days {np.exp(p[4:]).round(0)}")
        for t, on in sets.items():
            print(f"  {t}, {on.sum()}")
            for name, v in out.items():
                s = {a: b[on] for a, b in score(v, months).items()}
                print(f"    {name:20s} winter over summer {np.exp(np.median(np.abs(s['swing']))):.3f} out, within 1.5 {np.mean(np.abs(s['swing']) <= np.log(1.5)):.0%}, bias {np.exp(np.median(s['swing'])):.2f}; each month {np.median(s['month']):.3f}; autumn {np.median(s['late']):+.2f} months")


if __name__ == "__main__":
    main(sys.argv[1])
