"""Weather of 1884 on, from the Met Office's district figures, laid over single places (old_years.yaml, second try).

uv run python experiments/old_years_district.py STATIONS DISTRICTS build|test"""

import sys
from pathlib import Path

import numpy as np
from old_years import MEASURES, MODERN, PARTS, against_round, station

from wold.sources import Raw
from wold.sources.records import terraclimate

DISTRICT = {"armagh": "Northern_Ireland", "durham": "England_E_and_NE", "eskdalemuir": "Scotland_W", "lerwick": "Scotland_N", "lowestoft": "East_Anglia",
            "nairn": "Scotland_E", "oxford": "Midlands", "sheffield": "England_E_and_NE", "bradford": "England_E_and_NE", "rossonwye": "Midlands",
            "southampton": "England_SE_and_Central_S", "stornoway": "Scotland_N", "tiree": "Scotland_W", "valley": "England_NW_and_N_Wales", "wickairport": "Scotland_N"}
HALVES = (slice(3, 9), [0, 1, 2, 9, 10, 11])


def district(folder: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Years, and (years, 12, 2) departures: rain as a ratio less 1, and warmth in degC."""
    def read(kind):
        rows = [ln.split() for ln in open(folder / f"{kind}-{name}.txt")]
        return {int(r[0]): np.array(r[1:13], float) for r in rows if len(r) >= 13 and r[0].isdigit() and "---" not in r[1:13]}
    rain, warm = against_round(read("Rainfall"), True), against_round(read("Tmean"), False)
    years = sorted(rain.keys() & warm.keys())
    return np.array(years), np.stack([np.stack([rain[y] - 1, warm[y]], -1) for y in years])


def lay(years, area, place_years, place: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A place's departures in every year of its district: what the district's are worth there, month by month, and the rest from the modern
    year whose half-year was most like."""
    both = np.intersect1d(years, place_years)
    a, b = np.searchsorted(years, both), np.searchsorted(place_years, both)
    out = {k: np.empty((len(years), 12)) for k in place}
    for half in HALVES:
        whole = area[:, half].mean(1)
        like = np.argmin((((whole[:, None] - whole[a][None]) / whole[a].std(0)) ** 2).sum(-1), 1)
        for m in np.arange(12)[half]:
            x = np.c_[area[a, m], np.ones(len(a))]
            for k, v in place.items():
                worth = np.linalg.lstsq(x, v[b, m], rcond=None)[0]
                out[k][:, m] = np.c_[area[:, m], np.ones(len(years))] @ worth + (v[b, m] - x @ worth)[like]
    return {k: v if k == "tas" else np.maximum(v, -1) for k, v in out.items()}


def main(stations: str, districts: str, part: str) -> None:
    raw, marks = Raw.default(), {}
    for name in PARTS[part]:
        years, area = district(Path(districts), DISTRICT[name])
        rain, warm, lat, lon = station(Path(stations) / f"{name}.txt")
        t = terraclimate(raw, lon, lat)
        now = {k: against_round(dict(zip(t["years"], t[k], strict=True)), k != "tas") for k in ("tas", "pr")}
        modern = np.array(sorted(now["tas"]))
        laid = lay(years, area, modern, {"tas": np.stack([now["tas"][y] for y in modern]), "pr": np.stack([now["pr"][y] for y in modern]) - 1})
        with np.errstate(all="ignore"):
            seen = {"tas": against_round(warm, False), "pr": {y: v - 1 for y, v in against_round(rain, True).items()}}
        line = f"{name:12s}"
        for title, (k, months) in MEASURES.items():
            rows = [(seen[k][y][months].mean(), laid[k][i, months].mean(), area[i, months, 0 if k == "pr" else 1].mean())
                    for i, y in enumerate(years) if y < MODERN and y in seen[k] and np.isfinite(seen[k][y][months]).all()]
            s, a, b = np.array(rows).T
            v = np.corrcoef(s, a)[0, 1], np.corrcoef(s, b)[0, 1], a.std() / s.std(), b.std() / s.std()
            marks.setdefault(title, []).append(v)
            line += f" | {title} n {len(s):2d} follows {v[0]:.2f}, {v[1]:.2f}; spread {v[2]:.2f}, {v[3]:.2f}"
        print(line)
    print("laid, then the plain district figure")
    for title, v in marks.items():
        v = np.array(v)
        fair = np.abs(np.log(v[:, 2:])) < np.log(1.2)
        ok = fair[:, 0] & (v[:, 0] >= v[:, 1] - 0.05)
        print(f"{title:16s} follows {np.median(v[:, 0]):.2f}, {np.median(v[:, 1]):.2f}; spread within a fifth {fair[:, 0].sum()}, {fair[:, 1].sum()} of {len(v)}; meets the mark {ok.sum()} of {len(v)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
