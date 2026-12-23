"""What the years 1884 to 1949 hold that the years since 1950 do not, by district (old_years.yaml).

uv run python experiments/old_years_worst.py DISTRICTS"""

import sys
from pathlib import Path

import numpy as np
from old_years_district import DISTRICT, district

KINDS = {"driest summer half": 1, "driest 18 months": 1, "coldest winter": 1, "hottest summer": -1}


def years_of(area):
    rain, warm = area[..., 0] + 1, area[..., 1]
    total = np.convolve(rain.ravel(), np.ones(18) / 18, "valid")[::12]  # from each January
    return {"driest summer half": rain[:, 3:9].mean(1), "driest 18 months": total, "coldest winter": warm[:, [0, 1, 11]].mean(1), "hottest summer": warm[:, 5:8].mean(1)}


tally = {k: 0 for k in KINDS}
names = sorted(set(DISTRICT.values()) | {"England_SW_and_S_Wales"})
for name in names:
    years, area = district(Path(sys.argv[1]), name)
    line = f"{name:26s}"
    for k, x in years_of(area).items():
        y = years[: len(x)]
        old, new = ((y[on], x[on] * KINDS[k]) for on in (y < 1950, y >= 1950))
        a, b = old[1].argmin(), new[1].argmin()
        tally[k] += old[1][a] < new[1][b]
        line += f" | {k}: {x[y < 1950][a]:.2f} in {old[0][a]}, {x[y >= 1950][b]:.2f} in {new[0][b]}"
    print(line)
print("districts whose worst is before 1950, of", len(names), tally)
