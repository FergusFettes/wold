"""Rain's yearly swing at gauges, with and without a stretch set on the build stations (rain_swing.yaml).

uv run python experiments/rain_stretch.py STATIONS"""

import sys
from pathlib import Path

import numpy as np
from old_years import PARTS, against_round, station

from wold.sources import Raw
from wold.sources.records import terraclimate

HALVES = {"summer half": np.arange(3, 9), "winter half": np.array([0, 1, 2, 9, 10, 11])}


def stretched(dep: np.ndarray, by) -> np.ndarray:
    """Departures, (years, 12) ratios, stretched by one number a half-year. No month under zero, and each calendar month's mean kept."""
    out = dep.copy()
    for months, k in zip(HALVES.values(), by, strict=True):
        out[:, months] = np.maximum(1 + (dep[:, months] - 1) * k, 0)
    return out * dep.mean(0) / out.mean(0)


def pairs(folder: str, name: str):
    rain, _, lat, lon = station(Path(folder) / f"{name}.txt")
    t = terraclimate(Raw.default(), lon, lat)
    now = against_round(dict(zip(t["years"], t["pr"], strict=True)), True)
    with np.errstate(all="ignore"):
        seen = against_round(rain, True)
    years = [y for y in sorted(now) if y in seen]
    return np.stack([seen[y] for y in years]), np.stack([now[y] for y in sorted(now)]), [sorted(now).index(y) for y in years]


def main(folder: str) -> None:
    got = {p: [pairs(folder, n) for n in names] for p, names in PARTS.items()}

    def score(part, by):
        rows = []
        for seen, now, at in got[part]:
            x = stretched(now, by)[at]
            r = []
            for months in HALVES.values():
                ok = np.isfinite(seen[:, months]).all(1)
                s, m = seen[ok][:, months].mean(1), x[ok][:, months].mean(1)
                r += [m.std() / s.std(), np.sort(m)[:5].mean() - np.sort(s)[:5].mean(), np.sort(m)[-5:].mean() - np.sort(s)[-5:].mean()]
            rows.append(r)
        return np.array(rows)

    plain = score("build", (1, 1))
    by = 1 / np.median(plain[:, [0, 3]], 0)
    print("stretch, summer half and winter half:", by.round(2))
    for part in PARTS:
        for title, k in (("as it is", (1, 1)), ("stretched", by)):
            v = score(part, k)
            print(f"{part:6s}{title:10s}" + " | ".join(f"{h}: spread {np.median(v[:, i]):.2f} ({v[:, i].min():.2f} to {v[:, i].max():.2f}), five driest {np.median(v[:, i + 1]):+.3f}, five wettest {np.median(v[:, i + 2]):+.3f}"
                                                       for h, i in zip(HALVES, (0, 3), strict=True)))


if __name__ == "__main__":
    main(sys.argv[1])
