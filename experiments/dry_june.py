"""The early Holocene's dry June by each climate wold can take, and what the ground holds under it (dry_june.yaml).

uv run python experiments/dry_june.py STORE MODEL[,MODEL ...]     WOLD_RAW_PATH set; seconds a model"""

import sys

import numpy as np

from wold.history.climate import box
from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch, load_manifest

AGES = (0, 7000, 8000, 9000, 9700, 10000, 11000)
PLACES = {"chalk": (410_000, 148_000), "midland": (414_000, 272_000), "Breckland": (590_000, 290_000)}
SPAN = {"June": slice(5, 6), "June to August": slice(5, 8), "May to September": slice(4, 9)}
HALF = 15_000


def main(store, models):
    for model in models.split(","):
        print(model)
        for name, (x, y) in PLACES.items():
            at = box(store, (x - HALF, y - HALF, x + HALF, y + HALF), model=model)
            got = {a: {k: np.nanmean(v, (0, 1)) for k, v in at(a).items()} for a in AGES}
            for span, m in SPAN.items():
                rain, pet = (np.array([got[a][k][m].sum() for a in AGES]) for k in ("pr", "pet"))
                print(f"  {name:10s} {span:17s} rain", dict(zip(AGES, (rain / rain[0]).round(2).tolist(), strict=True)), f"of {rain[0]:.0f} mm; evaporation {pet[4] / pet[0]:.2f} of {pet[0]:.0f} at 9,700; rain less it, mm", (rain - pet).round().astype(int).tolist())


def ground(store):
    kinds = [c["name"] for c in load_manifest(store, "open")["classes"]]
    for name, (x, y) in PLACES.items():
        f = fetch((x - HALF, y - HALF, x + HALF, y + HALF), "open", store).fields
        rock = np.array(BEDROCK, dtype=object)[np.nan_to_num(f["bedrock_class"]).astype(int)]
        drift = np.array(SUPERFICIAL, dtype=object)[np.nan_to_num(f["superficial_class"]).astype(int)]
        share, deep = np.nan_to_num(f["site_fraction[class]"]), np.nan_to_num(f["soil_depth[class]"])
        chalk = rock == "chalk"
        print(name, "rocks", {str(k): round(float((rock == k).mean()), 2) for k in np.unique(rock)}, "bare of drift", round(float((drift == SUPERFICIAL[0]).mean()), 2))
        for what, on in (("chalk", chalk), ("other rock", ~chalk)):
            if on.sum() > 20:
                w = share[on][:, 1:]
                print(f"  on {what}: soil {(w * deep[on][:, 1:]).sum() / w.sum():.2f} m, holding {150 * (w * deep[on][:, 1:]).sum() / w.sum():.0f} mm; by kind", dict(zip(kinds[1:], np.round([(w[:, k] * deep[on][:, k + 1]).sum() / max(w[:, k].sum(), 1e-9) for k in range(len(kinds) - 1)], 2).tolist(), strict=True)))


if __name__ == "__main__":
    ground(sys.argv[1])
    main(*sys.argv[1:])
