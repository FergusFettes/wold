"""Weather of 1766 on laid over single places, against old station records (old_years.yaml).

uv run python experiments/old_years.py STATIONS build|test       STATIONS the folder of Met Office station files"""

import re
import sys
from pathlib import Path

import numpy as np

from wold.sources import Raw
from wold.sources.records import terraclimate

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c5_2_runs import ROUND, monthly  # noqa: E402

PARTS = {"build": ["armagh", "durham", "eskdalemuir", "lerwick", "lowestoft", "nairn", "oxford", "sheffield"],
         "test": ["bradford", "rossonwye", "southampton", "stornoway", "tiree", "valley", "wickairport"]}
MODERN = 1950
MEASURES = {"warm summer": ("tas", slice(5, 8)), "warm winter": ("tas", [0, 1, 11]), "wet summer half": ("pr", slice(3, 9)), "wet winter": ("pr", [0, 1, 11])}


def against_round(x: dict[int, np.ndarray], ratio: bool) -> dict[int, np.ndarray]:
    """Each year's months against the mean of the same month in the 31 years round it."""
    out = {}
    for y, v in x.items():
        near = np.nanmean([x[q] for q in range(y - ROUND, y + ROUND + 1) if q in x], 0)
        out[y] = v / near if ratio else v - near
    return out


def national() -> tuple[np.ndarray, np.ndarray]:
    """Years, and (years, 12, 2) departures: England and Wales rain as a ratio less 1, and central England warmth in degC."""
    rain = against_round(monthly(ROOT / "checks/data/hadewp_monthly.txt"), True)
    warm = against_round(monthly(ROOT / "checks/data/hadcet_monthly.txt"), False)
    years = sorted(rain.keys() & warm.keys())
    return np.array(years), np.stack([np.stack([rain[y] - 1, warm[y]], -1) for y in years])


def lay(years, nation, place_years, place: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A place's departures in every national year, (years, 12), from its own of the modern years: those of the like month, moved by what the
    difference in the national figures is worth there. `place` holds departures: degC, or a ratio less 1."""
    both = np.intersect1d(years, place_years)
    a, b = np.searchsorted(years, both), np.searchsorted(place_years, both)
    out = {k: np.empty((len(years), 12)) for k in place}
    for m in range(12):
        x = nation[a, m]
        scale = x.std(0)
        like = np.argmin((((nation[:, None, m] - x[None]) / scale) ** 2).sum(-1), 1)
        for k, v in place.items():
            y = v[b, m]
            worth = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0][:2]
            out[k][:, m] = y[like] + (nation[:, m] - x[like]) @ worth
            if k != "tas":
                out[k][:, m] = np.maximum(out[k][:, m], -1)
    return out


def station(path: Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], float, float]:
    """Monthly rain and warmth by year, gaps as nan, and the place."""
    text = path.read_text(encoding="latin1")
    lat, lon = map(float, re.search(r"Lat\s*(-?[\d.]+)\s*Lon\s*(-?[\d.]+)", text).groups())
    rain, warm = {}, {}
    num = lambda s: float(re.sub(r"[*#$]", "", s)) if re.match(r"-?\d", s) else np.nan  # noqa: E731
    for line in text.splitlines():
        r = line.split()
        if len(r) >= 6 and re.fullmatch(r"1[89]\d\d|20\d\d", r[0]) and r[1].isdigit():
            y, m = int(r[0]), int(r[1]) - 1
            warm.setdefault(y, np.full(12, np.nan))[m] = (num(r[2]) + num(r[3])) / 2
            rain.setdefault(y, np.full(12, np.nan))[m] = num(r[5])
    return rain, warm, lat, lon


def main(folder: str, part: str) -> None:
    years, nation = national()
    raw, wins = Raw.default(), {}
    for name in PARTS[part]:
        rain, warm, lat, lon = station(Path(folder) / f"{name}.txt")
        t = terraclimate(raw, lon, lat)
        now = {k: against_round(dict(zip(t["years"], t[k], strict=True)), k != "tas") for k in ("tas", "pr")}
        modern = np.array(sorted(now["tas"]))
        laid = lay(years, nation, modern, {"tas": np.stack([now["tas"][y] for y in modern]), "pr": np.stack([now["pr"][y] for y in modern]) - 1})
        with np.errstate(all="ignore"):
            seen = {"tas": against_round(warm, False), "pr": {y: v - 1 for y, v in against_round(rain, True).items()}}
        line = f"{name:12s}"
        for title, (k, part_of) in MEASURES.items():
            rows = [(seen[k][y][part_of].mean(), laid[k][i, part_of].mean(), nation[i, part_of, 0 if k == "pr" else 1].mean())
                    for i, y in enumerate(years) if y < MODERN and y in seen[k] and np.isfinite(seen[k][y][part_of]).all()]
            s, a, b = np.array(rows).T
            r, r0 = np.corrcoef(s, a)[0, 1], np.corrcoef(s, b)[0, 1]
            wins.setdefault(title, []).append((r, r0, a.std() / s.std(), b.std() / s.std()))
            line += f" | {title} n {len(s):2d} follows {r:.2f}, nation {r0:.2f}; spread {a.std() / s.std():.2f}, {b.std() / s.std():.2f}"
        print(line)
    for title, v in wins.items():
        v = np.array(v)
        fair = np.abs(np.log(v[:, 2:])) < np.log(1.2)
        print(f"{title:16s} middle: follows {np.median(v[:, 0]):.2f}, nation {np.median(v[:, 1]):.2f}; better at {(v[:, 0] > v[:, 1]).mean():.0%}; spread within a fifth {fair[:, 0].mean():.0%}, nation {fair[:, 1].mean():.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
