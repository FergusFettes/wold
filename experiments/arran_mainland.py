"""Share of the mainland opposite Arran under each kind of tree, by century, from pollen, to sow Arran from outside (arran_mainland.yaml). Shares leave this file, counts never do.

uv run python experiments/arran_mainland.py NEOTOMA_FOLDER POLLEN_PRIORS.yaml HOLDOUT.yaml INTCAL20.14c OUT.csv     landsim's data/raw/neotoma, priors/pollen.yaml and trees/holdout.yaml"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from pyproj import Transformer

BOX, NEAR = (160, 602, 240, 690), 30  # km of the national grid: the mainland asked for; how far outside it a core may lie
CELLS = ((-5, 55), (-5, 56))  # opened for this use alone; [-6, 55] holds Arran and is never read
START, STEP, HALF = 11_700, 100, 250  # counts within 250 years of a century are pooled, as the 500-year windows of Githumbi 2022
NAMES = {"birch": "Betula", "pine": "Pinus", "hazel": "Corylus", "oak": "Quercus", "elm": "Ulmus", "alder": "Alnus", "lime": "Tilia", "ash": "Fraxinus", "beech": "Fagus", "willow": "Salix", "juniper": "Juniperus",
         "poaceae": "Poaceae", "cyperaceae": ("Cyperaceae", "Carex", "Cyperus"), "calluna": ("Calluna", "Eric", "Vaccinium", "Empetrum")}  # fmt: skip
TREES = ("birch", "pine", "hazel", "oak", "elm", "alder", "lime", "ash", "beech", "willow")
BLIND, FLOOR = ("aspen", "holly", "yew", "juniper", "rowan"), 0.001  # kinds that this pollen cannot tell, and the share of ground lent to each in every century: a guess
BEYOND = 500  # years a core is used past its oldest radiocarbon date; older samples are dated by drawing the line on
CALIBRATED, DRAWS = "Calibrated radiocarbon years BP", 1000


def cores(folder, held):
    """The chosen cores: (site, dataset, cell, km outside the box). Files of other cells are not opened."""
    to, out = Transformer.from_crs(4326, 27700, always_xy=True), []
    for r in csv.DictReader(open(folder / "datasets.csv")):
        x, y = float(r["lon"]), float(r["lat"])
        cell = (math.floor(x), math.floor(y))
        if cell not in CELLS or r["siteid"] in held:
            continue
        e, n = (v / 1000 for v in to.transform(x, y))
        off = math.hypot(max(BOX[0] - e, e - BOX[2], 0), max(BOX[1] - n, n - BOX[3], 0))
        if off <= NEAR:
            out.append((r["sitename"], r["datasetid"], cell, off))
    return out


def dated(folder, dataset, curve):
    """The oldest radiocarbon date of a core, calibrated years BP, by the middle of the curve."""
    years, c14 = np.loadtxt(curve, delimiter=",", comments="#")[:, :2].T
    unit, found = json.loads((folder / "downloads" / f"{dataset}.json").read_text())[0]["site"]["collectionunit"], []
    for c in unit.get("chronologies") or unit["dataset"].get("chronologies"):
        for d in c.get("chronology", c).get("chroncontrols") or []:
            kind, age = d.get("chroncontroltype") or "", d.get("chroncontrolage")
            if age is not None and kind.startswith("Radiocarbon"):
                found.append(age if "calibrated" in kind else float(np.median(years[(gap := np.abs(c14 - age)) <= max(15, gap.min())])))
    return max(found)


def counted(folder, dataset):
    """Ages and counts, (samples, types), of one core."""
    ages, counts = [], []
    for rec in json.loads((folder / "downloads" / f"{dataset}.json").read_text()):
        for s in rec["site"]["collectionunit"]["dataset"]["samples"]:
            age = [a["age"] for a in s.get("ages") or [] if a.get("agetype") == CALIBRATED and a["age"] is not None]
            if age:
                ages.append(age[0])
                on = [(d["variablename"], float(d["value"] or 0)) for d in s["datum"] if d["units"] == "NISP" and d["ecologicalgroup"] in ("TRSH", "UPHE")]
                counts.append([sum(v for name, v in on if name.startswith(k)) for k in NAMES.values()])
    return np.array(ages), np.array(counts)


def reveals(counts, productivity, reach):
    """Shares of ground of pollen counts, Sugita 2007's equation: counts over productivity and over how much of each pollen comes from the region, to one."""
    v = counts / (productivity * reach)
    return v / v.sum(-1, keepdims=True)


def main(folder, priors, holdout, curve, out):
    folder, p, held = Path(folder), yaml.safe_load(open(priors)), {str(s) for s in yaml.safe_load(open(holdout))["holdout_siteids"]}
    held_cells = {tuple(c) for c in yaml.safe_load(open(holdout))["cells"]}
    assert not held_cells & set(CELLS)
    m, t = p["model"], [p["taxa"][k] for k in NAMES]
    rpp, low, high, fall = (np.array([k[n] for k in t], float) for n in ("rpp", "rpp_low", "rpp_high", "fall_speed_ms"))
    b = m["prentice_coeff"] * fall / m["wind_speed_ms"]
    reach = lambda radius: np.exp(-b * radius ** m["prentice_exp"]) - np.exp(-b * m["max_radius_m"] ** m["prentice_exp"])  # noqa: E731
    chosen, rng = cores(folder, held), np.random.default_rng(0)
    data = [counted(folder, d) for _, d, _, _ in chosen]
    for i, (name, d, cell, off) in enumerate(chosen):
        (ages, counts), oldest = data[i], dated(folder, d, curve)
        on = ages <= oldest + BEYOND
        data[i] = ages[on], counts[on]
        print(f"{name}, cell {cell}, {off:.0f} km outside the box: oldest date {oldest:.0f} BP; {on.sum()} of {len(on)} samples, {ages[on].max():.0f} to {ages.min():.0f} BP")
    centuries = np.arange(START, -1, -STEP)
    pooled = np.array([[c[np.abs(a - century) <= HALF].sum(0) for a, c in data] for century in centuries])  # (centuries, cores, types)
    there = pooled.sum(-1) > 0
    of = np.array([CELLS.index(c) for _, _, c, _ in chosen])

    def ground(counts, productivity, radius, pick=None):
        got = np.full((len(centuries), len(NAMES)), np.nan)
        for i in range(len(centuries)):
            each = []
            for cell in range(len(CELLS)):
                j = np.flatnonzero(there[i] & (of == cell))
                if len(j):
                    j = j if pick is None else pick.choice(j, len(j))
                    each.append(reveals(counts[i, j], productivity, reach(radius)).mean(0))
            if each:
                got[i] = np.mean(each, 0)
        known = np.isfinite(got[:, 0])
        return np.stack([np.interp(-centuries, -centuries[known], g[known]) for g in got.T], 1)

    middle = ground(pooled, rpp, 100.0)
    draws = np.stack([ground(rng.poisson(pooled) + 1e-9, rng.triangular(low, rpp, high + 1e-9), 100.0, rng) for _ in range(DRAWS)])
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
    for radius in (50.0, 500.0):
        print(f"basins of {radius:.0f} m: no share of a century moves by over {np.abs(ground(pooled, rpp, radius) - middle)[:, :11].max():.3f}")
    kinds = list(NAMES)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bp", "kind", "share", "low", "high", "known", "cores", "cells"])
        for i, bp in enumerate(centuries):
            n = [int(there[i].sum()), len(set(of[there[i]].tolist()))]
            for k in TREES:
                j = kinds.index(k)
                w.writerow([bp, k, *(f"{max(v[i, j], 0):.5f}" for v in (middle, lo, hi)), 1, *n])
            for k in BLIND:
                w.writerow([bp, k, FLOOR, "", "", 0, *n])
    print("share of ground, %, " + ", ".join(TREES) + "; all trees; cores")
    for bp in (11500, 10500, 9500, 9000, 8500, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000, 0):
        i = int((START - bp) / STEP)
        v = [middle[i, kinds.index(k)] for k in TREES]
        print(f"{bp:6d} " + " ".join(f"{100 * x:5.1f}" for x in v) + f"  {100 * sum(v):5.1f}  {there[i].sum()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
