"""What sets the water in five British floodplain soils: the river, or rain and plants? (experiments/falling_together.yaml). Reads only the four floodplain sites named, all spent.

uv run python experiments/who_sets_the_level.py RIPARIAN_ZIP"""

import csv
import io
import re
import sys
import warnings
import zipfile
from datetime import datetime

import numpy as np

SITES = {"T": "Tarland", "R": "Robberby", "I": "Invercauld", "CR": "Carlisle"}
OWN = {"T": (2, 4, 6), "R": (2, 5), "I": (2, 5), "CR": (1, 2, 3, 4, 5, 6)}  # tubes with a recorder of their own; the rest are partly a neighbour's record shifted. 1 to 3 or so stand further from the river


def read(path):
    z = zipfile.ZipFile(path)
    name = lambda end: next(n for n in z.namelist() if n.endswith(end))  # noqa: E731
    meta = {r["Header"].strip(): r for r in csv.DictReader(io.StringIO(z.read(name("metadata.csv")).decode("utf-8-sig", "replace"))) if r["Header"]}
    f = csv.reader(io.TextIOWrapper(z.open(name("_data.csv")), "utf-8-sig"))
    head = [x.strip() for x in next(f)]
    use = [i for i, x in enumerate(head) if x.split("_")[0].rstrip("0123456789") in SITES and ("WT" in x or "RiverSt" in x)]
    when, rows = [], []
    for r in f:
        when.append(r[0])
        rows.append([float(r[i]) if i < len(r) and re.fullmatch(r"-?\d+(\.\d+)?", r[i].strip()) else np.nan for i in use])
    return meta, [head[i] for i in use], when, np.array(rows)


def day_of(text) -> datetime:
    a, b, c = map(int, re.match(r"(\d+)[/-](\d+)[/-](\d+)", text).groups())
    return datetime(a, b, c) if a > 1900 else datetime(c, b, a)


def main():
    meta, head, when, v = read(sys.argv[1])
    days, which = np.unique([day_of(t).toordinal() for t in when], return_inverse=True)
    daily = np.stack([np.where((n := np.bincount(which, np.isfinite(x))) >= 18, np.bincount(which, np.nan_to_num(x)) / np.maximum(n, 1), np.nan) for x in v.T], 1)
    month = np.array([datetime.fromordinal(d).month for d in days])
    summer, winter = np.isin(month, (5, 6, 7, 8, 9)), np.isin(month, (12, 1, 2))
    mid = lambda x, on: np.nanmedian(x[on]) if np.isfinite(x[on]).any() else np.nan  # noqa: E731
    print("depth, and water over the river, m, middle of days, summer / winter; river's own swing, 5 to 95 %; how the soil water goes with the river, day by day and in its changes over 7 days (metres a metre, r2);")
    print("and the fall, mm a day, over dry spells in May to August, of the soil water and of the river")
    for site, name in SITES.items():
        river = daily[:, next(k for k, h in enumerate(head) if h.split("_")[0].rstrip("0123456789") == site and "RiverSt" in h)]
        for k, h in enumerate(head):
            m = re.match(rf"{site}(\d)", h)
            if not m or "WT" not in h or int(m[1]) not in OWN[site]:
                continue
            level, ground = daily[:, k], float(meta[h]["Height_at_soil_surface"])
            fits = []
            for a, b in ((river, level), (river[7:] - river[:-7], level[7:] - level[:-7])):
                on = np.isfinite(a) & np.isfinite(b)
                fits.append((np.polyfit(a[on], b[on], 1)[0], np.corrcoef(a[on], b[on])[0, 1] ** 2))
            foot = float(meta[h]["Height_of_WT_sensor"] or "nan")
            low = np.nanmean(level[summer & np.isfinite(level)] < foot + 0.05)
            d_soil, d_river = level[1:] - level[:-1], river[1:] - river[:-1]
            dry = np.isin(month[1:], (5, 6, 7, 8)) & (d_river <= 0) & (d_soil <= 0)
            print(f"{name:11s}{h[:9]:10s}depth {mid(ground - level, summer):5.2f} /{mid(ground - level, winter):5.2f}  over the river {mid(level - river, summer):+.2f} /{mid(level - river, winter):+.2f}  river {np.nanpercentile(river, 95) - np.nanpercentile(river, 5):.2f}"
                  f"  day {fits[0][0]:4.2f} ({fits[0][1]:.2f})  week {fits[1][0]:4.2f} ({fits[1][1]:.2f})  falls {-1000 * np.nanmean(d_soil[dry]):4.1f} river {-1000 * np.nanmean(d_river[dry]):4.1f}  recorder {ground - foot:.2f} m down, summer days at its foot {low:.0%}")
    print("\nshare of days with the water no more than 1, 2 and 5 cm over the recorder: summer; winter. Longest run of summer days within 2 cm, and how far the level moved in it, mm")
    for site, name in SITES.items():
        for k, h in enumerate(head):
            m = re.match(rf"{site}(\d)", h)
            if not m or "WT" not in h or int(m[1]) not in OWN[site]:
                continue
            over = daily[:, k] - float(meta[h]["Height_of_WT_sensor"] or "nan")
            share = lambda on, over=over: [f"{np.mean(over[on & np.isfinite(over)] < c):.0%}" for c in (0.01, 0.02, 0.05)] if np.isfinite(over[on]).any() else []  # noqa: E731
            at, best, run = summer & (over < 0.02), [], []
            for i in range(len(at)):
                run = [*run, i] if at[i] else []
                best = max(best, run, key=len)
            print(f"  {name:11s}{h:8s}", share(summer), share(winter), len(best), f"{1000 * np.ptp(over[best]):.0f}" if best else "")
    print("\nsummer miss of slice 4's arms, m, where a tube dry on most summer days says only `at least this deep`: any depth below it is no miss")
    dry = {"Tarland", "Invercauld", "Carlisle"}
    for arm, said in ARMS.items():
        old = {k: abs(v - SEEN[k]) for k, v in said.items()}
        new = {k: max(SEEN[k] - v, 0.0) if k in dry else old[k] for k, v in said.items()}
        print(f"  {arm:11s} as scored {np.mean(list(old.values())):.2f}  so read {np.mean(list(new.values())):.2f}", {k: round(v, 2) for k, v in new.items()},
              "each left out", [round(float(np.mean([v for j, v in new.items() if j != k])), 2) for k in new])


SEEN = {"Boxford": 0.18, "Robberby": 0.30, "Tarland": 0.90, "Invercauld": 0.77, "Carlisle": 0.78}  # summer, m (floodplain_level.yaml)
ARMS = {"as now": dict(zip(SEEN, (0.87, 0.59, 0.47, 0.52, 0.49), strict=True)), "as written": dict(zip(SEEN, (1.09, 1.06, 0.97, 1.87, 1.01), strict=True)),
        "by reach": dict(zip(SEEN, (1.29, 1.16, 0.98, 2.05, 1.22), strict=True))}  # table_first.yaml, 20 steps


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
