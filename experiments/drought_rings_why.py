"""Why every arm loses more than the rings do (drought_judges.yaml). Looked at after the marks were read: it explains and judges nothing.

uv run --with-editable WEALD python experiments/drought_rings_why.py RINGS.csv     half a minute"""

import sys
from collections import defaultdict

import numpy as np
from drought_judges import BEFORE, grows, index, limits, ours_to_read

from wold.sources import Raw, records
from wold.sources.climate import thornthwaite

STORES = (90.0, 170.0, 240.0, 350.0, 500.0)


def main(path):
    rows = defaultdict(dict)
    for r in ours_to_read(path):
        rows[r["kind"], r["place"], float(r["lat"]), float(r["lon"])][int(r["year"])] = float(r["grew"])
    raw, now = Raw.default(), limits()["as now"]
    tell = defaultdict(list)
    for (kind, _, lat, lon), count in rows.items():
        c = records.terraclimate(raw, lon, lat)
        at = {int(y): n for n, y in enumerate(c["years"]) if n}
        thorn = thornthwaite(c["tas"], np.full(len(c["tas"]), lat))
        i = {q: index(c["pr"][None], thorn[None], c["tas"][None], q, kind != "pine")[0] for q in STORES}
        ys = [y for y in count if y in at and all(b in count and b in at for b in range(y - BEFORE, y))]
        if len(ys) < 20:
            continue
        grew = np.array([count[y] / np.mean([count[b] for b in range(y - BEFORE, y)]) for y in ys])
        k = np.array([at[y] for y in ys])
        short = 1 - i[170.0][k]
        order = np.argsort(-short)[: max(1, round(0.1 * len(ys)))]
        if short[order].mean() < 0.1:
            continue
        after = [count[ys[o] + 1] / np.mean([count[b] for b in range(ys[o] - BEFORE, ys[o])]) for o in order if ys[o] + 1 in count]
        loss = {}
        for q in STORES:
            g = grows(i[q], now[kind], "graded")
            loss[q] = np.mean([1 - g[k[o]] / g[k[o] - BEFORE : k[o]].mean() for o in order])
        tell[kind].append([np.corrcoef(short, grew)[0, 1], np.polyfit(short, grew, 1)[0], short[order].mean(), 1 - grew[order].mean(), 1 - np.mean(after or [np.nan]), 1 - np.sort(grew)[: len(order)].mean(), 1 - grew.mean(), *loss.values()])
    for kind, v in tell.items():
        v = np.array(v)
        if len(v) < 3:
            continue
        m = np.nanmedian(v, 0)
        print(f"{kind}: {len(v)} places; growth against shortage at 170 mm: likeness {m[0]:+.2f}, under 0 at {(v[:, 0] < 0).mean():.0%} of places; a shortage of 0.1 takes {-m[1] / 10:.3f} of growth")
        print(f"   driest tenth of years: short by {m[2]:.2f}, counted loss {m[3]:.2f}, the year after {m[4]:.2f}; the place's own worst tenth of years {m[5]:.2f}; all years {m[6]:.2f} (age)")
        print("   the graded curve's loss in those years, today's limits: " + ", ".join(f"{q:.0f} mm {x:.2f}" for q, x in zip(STORES, m[7:], strict=True)) + f"; too much at {(v[:, 8] > 2 * np.maximum(v[:, 3], 0.05)).mean():.0%} of places on 170 mm, too little at {(v[:, 8] < np.maximum(v[:, 3], 0.05) / 2).mean():.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
