"""wold's present record, and the plain district figure, against stations since 1950; the district figure before 1950 (old_years.yaml, third step).

uv run python experiments/old_years_yardstick.py STATIONS DISTRICTS build|test"""

import sys
from pathlib import Path

import numpy as np
from old_years import MEASURES, MODERN, PARTS, against_round, station
from old_years_district import DISTRICT, district

from wold.sources import Raw
from wold.sources.records import terraclimate


def main(stations: str, districts: str, part: str) -> None:
    raw, out = Raw.default(), {}
    for name in PARTS[part]:
        years, area = district(Path(districts), DISTRICT[name])
        rain, warm, lat, lon = station(Path(stations) / f"{name}.txt")
        t = terraclimate(raw, lon, lat)
        now = {k: against_round(dict(zip(t["years"], t[k], strict=True)), k != "tas") for k in ("tas", "pr")}
        with np.errstate(all="ignore"):
            seen = {"tas": against_round(warm, False), "pr": against_round(rain, True)}
        plain = {"tas": {y: area[i, :, 1] for i, y in enumerate(years)}, "pr": {y: area[i, :, 0] + 1 for i, y in enumerate(years)}}
        for title, (k, months) in MEASURES.items():
            for what, model, on in (("present record, since 1950", now, lambda y: y >= MODERN), ("district, since 1950", plain, lambda y: y >= MODERN), ("district, before 1950", plain, lambda y: y < MODERN)):
                x = np.array([(seen[k][y][months].mean(), model[k][y][months].mean()) for y in seen[k] if on(y) and y in model[k] and np.isfinite(seen[k][y][months]).all()])
                out.setdefault((title, what), []).append((len(x), np.corrcoef(x.T)[0, 1], x[:, 1].std() / x[:, 0].std()))
    for (title, what), v in out.items():
        v = np.array(v)
        print(f"{title:16s}{what:28s} years {v[:, 0].min():.0f}+  follows {np.median(v[:, 1]):.2f} (least {v[:, 1].min():.2f})  spread {np.median(v[:, 2]):.2f} ({v[:, 2].min():.2f} to {v[:, 2].max():.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
