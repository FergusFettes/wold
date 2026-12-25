"""How much of unfarmed ground is still sweet, by the water that has drained through it, today and 7,000 years ago (acid_ground.yaml).

uv run python experiments/sweet_ground.py STORE LANDIS_FOLDER     (building half; WOLD_RAW_PATH set; under a minute)
uv run python experiments/sweet_ground.py STORE map OUT.npz       (the frozen curve by square and age)
uv run python experiments/sweet_ground.py STORE sites SITES.csv   (and at places with x, y and age, years before 1950)"""

import csv
import sys
from pathlib import Path

import numpy as np
from acid_ground import WILD
from pits_gley import table
from scipy.optimize import minimize

from wold.history.climate import box
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.store import fetch, load_manifest

SWEET, START, THEN = 5.0, 11_700, 7000
FROZEN = np.array([-0.588, -0.357, -1.239])  # open ground, wood, slope: acid_ground.yaml
STEP = 500


def drained(pr, pet):
    """mm a year over what the air asks, month by month."""
    return np.maximum(np.maximum(pr - pet, 0).sum(-1), 1.0)


def curve(water, wood, sweet) -> np.ndarray:
    """Level of open ground, what wood adds, slope on the log of water: the likeliest."""
    x = np.stack([np.ones(len(water)), wood, np.log(water / 400)], 1).astype(float)
    return minimize(lambda b: np.logaddexp(0, np.where(sweet, -1, 1) * (x @ b)).sum(), np.zeros(3)).x


def share(b, water, wood=1.0):
    return 1 / (1 + np.exp(-(b[0] + b[1] * wood + b[2] * np.log(water / 400))))


def through_time(store: str, ages, b=FROZEN) -> np.ndarray:
    """The share of sweet ground under wood at each age by the frozen curve, (ages, rows, columns): water drained from START to then, over START years."""
    f, climate = fetch(BRITAIN, "open", store).fields, box(store, BRITAIN, Raw.default(download=False))
    known = np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
    mids = np.arange(START - STEP / 2, 0, -STEP)
    gone = np.cumsum([np.where(known, drained(v["pr"], v["pet"]), np.nan) * STEP / START for v in map(climate, mids)], 0)
    at = np.concatenate([[START], mids - STEP / 2])
    gone = np.concatenate([np.zeros((1, *known.shape)), gone])
    out = []
    for a in ages:
        i = min(int(np.searchsorted(-at, -a, "right")) - 1, len(at) - 2)
        w = (at[i] - a) / (at[i] - at[i + 1])
        out.append(share(b, np.maximum(gone[i] * (1 - w) + gone[i + 1] * w, 1.0)))
    return np.array(out)


def main(store: str, folder: str) -> None:
    folder, f, m = Path(folder), fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    site = {r["NSI_ID"]: r for r in table(folder / "NSIsite.build.jsonl")}
    rows = [(float(r["PH"]), site[r["NSI_ID"]]) for r in table(folder / "NSItopsoil1.build.jsonl") if r["NSI_ID"] in site and r["PH"]]
    rows = [(p, s) for p, s in rows if s["LANDUSE"] in WILD and str(s["SUBGROUP"]).split(".")[0] != "10"]
    r, c = np.array([(1229 - int(s["NORTHING"] // 1000), int(s["EASTING"] // 1000)) for _, s in rows]).T
    ok = np.isfinite(f["pr"][r, c]).all(1) & np.isfinite(f["pet"][r, c]).all(1)
    ph, wood = np.array([p for p, _ in rows])[ok], np.array([s["LANDUSE"] == "deciduous" for _, s in rows])[ok]
    r, c = r[ok], c[ok]
    water, sweet, block = drained(f["pr"][r, c], f["pet"][r, c]), ph >= SWEET, r // 100 * 100 + c // 100
    told, flat = np.empty(len(ph)), np.empty(len(ph))
    for b in np.unique(block):
        q = block != b
        told[~q] = share(curve(water[q], wood[q], sweet[q]), water[~q], wood[~q])
        flat[~q] = np.where(wood[~q], sweet[q & wood].mean(), sweet[q & ~wood].mean())
    print(f"{len(ph)} pits, {wood.sum()} of them broadleaved wood; sweet {sweet.mean():.2f}, wood {sweet[wood].mean():.2f}, foretold {told.mean():.2f}, {told[wood].mean():.2f}")
    cut = np.quantile(water, [0, 0.25, 0.5, 0.75, 1])
    for lo, hi in zip(cut, cut[1:], strict=False):
        q = (water >= lo) & (water <= hi)
        print(f"  {lo:.0f} to {hi:.0f} mm a year: {q.sum()} pits, sweet {sweet[q].mean():.2f}, foretold {told[q].mean():.2f}; wood {(q & wood).sum()}, {sweet[q & wood].mean():.2f}, {told[q & wood].mean():.2f}")
    gain, of, rng = (flat - sweet) ** 2 - (told - sweet) ** 2, [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(0)
    again = [gain[np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))])].mean() for _ in range(1000)]
    print(f"Brier {((told - sweet) ** 2).mean():.3f}, one share {((flat - sweet) ** 2).mean():.3f}; better in {np.mean(np.array(again) > 0):.0%} of draws")
    for name, q in {"sour": wood & ~sweet, "sweet": wood & sweet}.items():
        print(f"pH within {name} ground under broadleaved wood, {q.sum()} pits, each tenth from 0 to 1: {np.quantile(ph[q], np.linspace(0, 1, 11)).round(1)}")
    b = curve(water, wood, sweet)
    print(f"curve: open {b[0]:.3f}, wood {b[1]:+.3f}, slope {b[2]:.3f}")
    climate = box(store, BRITAIN, Raw.default(download=False))
    peat = np.nan_to_num(f["superficial_class"]) == m["fields"]["superficial_class"]["enum"].index("peat")
    land = np.nan_to_num(f["land_fraction"]) * np.isfinite(f["pr"]).all(-1) * np.isfinite(f["pet"]).all(-1) * ~peat
    north = (1229 - np.arange(land.shape[0]))[:, None] + 0 * np.arange(land.shape[1])
    ages = np.arange(THEN, START, 500)
    now = np.nan_to_num(drained(f["pr"], f["pet"]), nan=1.0)
    old = sum(np.nan_to_num(drained(v["pr"], v["pet"]), nan=1.0) for v in map(climate, ages)) / len(ages) * (START - THEN) / START
    for name, w in {"today": now, f"{THEN} years ago": old}.items():
        s = share(b, w)
        parts = {"Britain off peat": land, "south of 300 km": land * (north < 300), "300 to 580 km": land * ((north >= 300) & (north < 580)), "north of 580 km": land * (north >= 580)}
        print(f"{name}: sweet under wood: " + ", ".join(f"{k} {(s * a).sum() / a.sum():.2f}" for k, a in parts.items()) + f"; water drained over today's {(w * land).sum() / (now * land).sum():.2f}")


if __name__ == "__main__":
    if sys.argv[2] == "map":
        ages = np.arange(0, START, STEP)
        got = through_time(sys.argv[1], ages)
        np.savez_compressed(sys.argv[3], age=ages, sweet_share=got.astype("f4"))
        print(", ".join(f"{a}: {np.nanmean(v):.2f}" for a, v in zip(ages, got, strict=True)))
    elif sys.argv[2] == "sites":
        for q in csv.DictReader(open(sys.argv[3])):
            v, now = through_time(sys.argv[1], [float(q["age"]), 0.0])[:, 1229 - int(float(q["y"]) // 1000), int(float(q["x"]) // 1000)]
            print(f"{q.get('id', '')},{v:.3f},{now:.3f}")
    else:
        main(*sys.argv[1:3])
