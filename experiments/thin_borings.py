"""The soil depth rule of thin_soils.yaml judged a second time, on the building borings.

uv run python experiments/thin_borings.py STORE LANDIS_FOLDER      WOLD_RAW_PATH set; under a minute"""

import sys
from pathlib import Path

import numpy as np
from pits_gley import table
from thin_soils import LEAST, OUT, classes, rank

from wold.history.guard import BRITAIN
from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch

DRAWS = 1000
BRITAIN_ROWS, BRITAIN_COLUMNS = 1230, 660


def bottoms(path):
    """cm to the lowest depth listed, by boring; 999 where it goes on."""
    out = {}
    for q in table(path):
        low = q["LOWER_DEPTH"] if q["LOWER_DEPTH"] is not None else q["UPPER_DEPTH"]
        if low is not None:
            out[q["AUGERID"]] = max(out.get(q["AUGERID"], 0), float(low))
    return out


def main(store, folder):
    f, d, folder = fetch(BRITAIN, "open", store).fields, classes(), Path(folder)
    low = bottoms(folder / "AUGERprofile.build.jsonl")
    rows = [q for q in ((int(q["EASTING"]) // 1000, 1229 - int(q["NORTHING"]) // 1000, low[q["AUGERID"]], str(q["SUBGROUP"] or "").strip()) for q in table(folder / "AUGERsite.build.jsonl") if q["EASTING"] and low.get(q["AUGERID"], 0) > 0) if 0 <= q[0] < BRITAIN_COLUMNS and 0 <= q[1] < BRITAIN_ROWS]
    c, r, cm = (np.array([q[i] for q in rows]) for i in range(3))
    group = np.array([q[3].split(".")[0] for q in rows])
    drift, bed = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("superficial_class", "bedrock_class"))
    now = f["soil_depth"][r, c]
    on = np.isfinite(now) & np.isfinite(d[r, c]) & ~np.isin(np.array(SUPERFICIAL)[drift], OUT) & ~np.isin(group, ("", "10"))
    r, c, cm, group, drift, bed, now = (v[on] for v in (r, c, cm, group, drift, bed, now))
    new, seen = now * d[r, c] / 1.5, np.minimum(cm / 100, 1.0)
    miss = {k: np.abs(np.minimum(v, 1.0) - seen) for k, v in (("now", now), ("new", new))}
    _, small, many = np.unique(r // 20 * 1000 + c // 20, return_inverse=True, return_counts=True)
    w, block = 1.0 / many[small], np.unique(r // 100 * 100 + c // 100, return_inverse=True)[1]
    rng, blocks = np.random.default_rng(0), block.max() + 1
    draws = [np.bincount(rng.integers(blocks, size=blocks), minlength=blocks)[block] * w for _ in range(DRAWS)]
    print(f"{len(rows):,} borings, {on.sum():,} judged, in {len(many)} squares of 20 km and {blocks} of 100")
    bare, rock = drift == 0, np.array(BEDROCK)[bed]
    kinds = {"all": now > 0, "bare chalk": bare & (rock == "chalk"), "bare limestone": bare & (rock == "limestone"), "other bare rock": bare & ~np.isin(rock, ("chalk", "limestone")), "on drift": ~bare}
    kinds |= {f"bare {k}": bare & (rock == k) for k in BEDROCK if k not in ("chalk", "limestone")}
    for k, s in kinds.items():
        if s.sum() < LEAST:
            continue
        mean = lambda v, a=w, s=s: (v[s] * a[s]).sum() / a[s].sum()  # noqa: E731
        fall = [mean(miss["now"] - miss["new"], a) for a in draws if a[s].sum() > 0]
        one = min(mean(np.abs(v - seen)) for v in np.arange(0.3, 1.01, 0.05))
        print(f"{k}: {s.sum():,} borings, {len(np.unique(small[s]))} squares; under 0.5 m {mean(seen < 0.5):.0%}, reach 1 m {mean(seen >= 1):.0%}, mean {mean(seen):.2f} m, rule {mean(np.minimum(now, 1)):.2f} now, {mean(np.minimum(new, 1)):.2f} new; miss {mean(miss['now']):.3f} now, {mean(miss['new']):.3f} new, one depth {one:.3f}; falls by {np.mean(fall):.3f} ({np.quantile(fall, 0.025):+.3f} to {np.quantile(fall, 0.975):+.3f}), in {np.mean(np.array(fall) > 0):.1%} of draws")
    thin, b = group == "3", np.flatnonzero(bare)
    pick = lambda a: b[rng.choice(len(b), 4000, p=a[b] / a[b].sum())]  # noqa: E731, a sample drawn by weight stands for the weighted rank
    gap = np.array([[rank(-v[j], thin[j]) for v in (now, new)] for a in draws[:200] if a[b].sum() > 0 for j in [pick(a)]])
    print(f"group 3 on bare ground {(thin * w)[bare].sum() / w[bare].sum():.0%}: rank {gap[:, 0].mean():.3f} now, {gap[:, 1].mean():.3f} new, higher in {np.mean(gap[:, 1] > gap[:, 0]):.0%} of draws")


if __name__ == "__main__":
    main(*sys.argv[1:])
