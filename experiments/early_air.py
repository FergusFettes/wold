"""wold's air for trees in England from 11,500 to 7,500 years ago, by each climate it can take: what is to be held against records that are not pollen (early_air.yaml).

uv run python experiments/early_air.py STORE MODEL[,MODEL]     seconds; WOLD_RAW_PATH set"""

import sys

import numpy as np

from wold import fetch
from wold.history.climate import Past
from wold.history.guard import BRITAIN

PLACES = {"Breckland": (590_000, 290_000), "Thames": (505_000, 180_000), "Hampshire": (440_000, 130_000), "Holderness": (515_000, 445_000), "Malham": (389_000, 467_000), "north Cumbria": (354_500, 558_900)}
AGES = (0, 7500, 8000, 8500, 9000, 9500, 10_000, 10_500, 11_000, 11_500)
MID = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


def warm_days(tas):
    """Day-degrees over 5 C in the mean year, from months joined by straight lines."""
    day = np.interp(np.arange(365), np.r_[MID[-1] - 365, MID, MID[0] + 365], np.r_[tas[-1], tas, tas[0]])
    return np.maximum(day - 5, 0).sum()


def main(store: str, models: str) -> None:
    x, y = (np.array(v, float) for v in zip(*PLACES.values(), strict=True))
    f = fetch(BRITAIN, "open", store).fields
    r, c = 1229 - (y // 1000).astype(int), (x // 1000).astype(int)
    now = {k: f[k][r, c].astype(float) for k in ("tas", "pr", "pet")}
    for model in models.split(","):
        past = Past(now, x, y, model=model)
        for i, name in enumerate(PLACES):
            print(f"{name}, {model}; today (1981-2010) coldest {now['tas'][i].min():.1f}, warmest {now['tas'][i].max():.1f} C, {warm_days(now['tas'][i]):.0f} day-degrees")
            print("  BP      warmest  coldest  April   May   day-degrees   rain   May-Aug rain less evaporation, mm")
            for age in AGES:
                v = {k: np.asarray(a)[i] for k, a in past.at(age).items()}
                t = v["tas"]
                print(f"  {age:6d}  {t.max():6.1f}  {t.min():6.1f}  {t[3]:6.1f}  {t[4]:5.1f}  {warm_days(t):8.0f}  {v['pr'].sum():8.0f}  {(v['pr'] - v['pet'])[4:8].sum():8.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
