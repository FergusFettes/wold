"""wold's air for trees in England from 11,500 to 7,500 years ago, by each climate it can take: what is to be held against records that are not pollen (early_air.yaml).

uv run python experiments/early_air.py STORE MODEL[,MODEL] [records]     seconds; WOLD_RAW_PATH set. With `records`, beside those of early_air.yaml"""

import sys
from pathlib import Path

import numpy as np
import yaml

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


def beside(store: str, models: str) -> None:
    f, off = fetch(BRITAIN, "open", store).fields, {}
    for name, k in yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())["records"].items():
        if "C" not in k:  # a range or words, told in the yaml
            continue
        (x, y), bp, seen = k["at"], np.array(k["BP"]), np.array(k["C"], float)
        r, c = 1229 - y // 1000, x // 1000
        now = {v: f[v][[r], [c]].astype(float) for v in ("tas", "pr", "pet")}
        print(f"{name}, {k['measures']} month, C, at {bp}: {seen}")
        for model in models.split(","):
            past, pick = Past(now, np.array([float(x)]), np.array([float(y)]), model=model), np.max if k["measures"] == "warmest" else np.min
            ours = np.array([pick(past.at(a)["tas"][0]) for a in bp])
            shape = (ours - ours.mean()) - (seen - seen.mean())
            off.setdefault((model, k["measures"]), []).append(np.median(ours - seen))
            print(f"  {model:12s} {ours.round(1)}; over the record by {np.median(ours - seen):.1f} at the middle, {(ours - seen).min():.1f} to {(ours - seen).max():.1f}; by shape {shape.min():.1f} to {shape.max():.1f}; rises {ours[-1] - ours[0]:.1f}, the record {seen[-1] - seen[0]:.1f}")
    for (model, what), v in off.items():
        print(f"{model}, {what}: {len(v)} places, off by {np.median(v):.1f} at the middle place")


def main(store: str, models: str, records: str = "") -> None:
    if records:
        return beside(store, models)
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
