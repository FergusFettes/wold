"""Gleyed soil in the National Soil Inventory's pits against wold's winter water (pits_gley.yaml).

uv run python experiments/pits_gley.py STORE LINES LANDIS_FOLDER build     under a minute; LINES out/rivers/britain-280331b6.npz"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from wold.history.guard import BRITAIN
from wold.history.start import to_channel
from scipy.stats import rankdata

from wold.engine import Engine, Record, Weather
from wold.engine.site import read_cells
from wold.store import fetch, load_manifest

NEAR_CM, WINTER, YEARS = 40, [11, 0, 1, 2], 6


def table(path: Path) -> list[dict]:
    """The rows of a LandIS file; its first line is a header."""
    with open(path) as f:
        names = [q["name"] for q in json.loads(next(f))["fields"]]
        rows = [json.loads(line) for line in f]
    return [r.get("a", r) if isinstance(r, dict) else dict(zip(names, r, strict=True)) for r in rows]


def pits(folder: Path, part: str) -> list[dict]:
    more = {r["NSI_ID"]: r for r in table(folder / f"NSIfeatures.{part}.jsonl")}
    return [r | {k: v for k, v in more[r["NSI_ID"]].items() if k not in r} for r in table(folder / f"NSIsite.{part}.jsonl") if r["NSI_ID"] in more]


def ahead(score, yes) -> float:
    """The chance that one of `yes` ranks over one of the others."""
    k = np.isfinite(score)
    rank, yes = rankdata(score[k]), yes[k]
    n = yes.sum()
    return (rank[yes].sum() - n * (n + 1) / 2) / (n * (~yes).sum())


def water(p, f):
    """Mean depth to water of the winter months in the average year, m, (places, habitats), under grass."""
    c = {k: f[k].astype(float) for k in ("tas", "pr", "pet")}
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    w = Weather(*c.values(), Record(np.arange(1), *(c[k][None] for k in ("tas", "pr", "pet"))), np.zeros((1, 1), int), np.zeros(1, int), ["off"])
    for _ in range(YEARS):
        deep = e.year(w.year(0))["water_depth"][0]
    return deep[..., WINTER].mean(-1)


def main(store: str, lines: str, folder: str, part: str) -> None:
    rows, f, m = pits(Path(folder), part), fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    print(len(rows), "pits; major soil groups", {k: sum(str(r["SUBGROUP"]).split(".")[0] == k for r in rows) for k in "1 2 3 4 5 6 7 8 9 10".split()})
    why = {"peat": 0, "made or disturbed": 0, "no depth": 0, "off the store": 0}
    kept = []
    for r in rows:
        a, b = 1229 - int(r["NORTHING"] // 1000), int(r["EASTING"] // 1000)
        if str(r["SUBGROUP"]).split(".")[0] == "10":
            why["peat"] += 1
        elif r["DISTURBED"] == "Y" or str(r["SUBGROUP"]).split(".")[0] == "9":
            why["made or disturbed"] += 1
        elif r["DGLEY"] is None:
            why["no depth"] += 1
        elif not (np.isfinite(f["pr"][a, b]).all() and np.isfinite(f["pet"][a, b]).all() and np.nansum(f["site_fraction[class]"][a, b][1:]) > 0.2):
            why["off the store"] += 1
        else:
            kept.append(r | {"at": (a, b)})
    at = np.array([r["at"] for r in kept])
    p, g = read_cells(store, BRITAIN, at[:, 0], at[:, 1])
    deep, tight = water(replace(p, to_channel=to_channel(lines, at)), g), np.array([r["DSPL"] is not None and r["DSPL"] < 999 for r in kept])
    gley = np.array([r["DGLEY"] for r in kept], float)
    yes = gley <= NEAR_CM
    name = np.array([m["fields"]["texture_first"]["enum"][int(np.nan_to_num(v))] for v in g["texture_first"]])
    lime = np.isin(g["rock"], ("chalk", "limestone")) & (g["cover"] == "none_mapped")
    heavy, spare = np.isin(name, ("clay", "clay_loam")) & ~lime, (g["pr"] - g["pet"]).sum(-1)
    wet = np.nansum(p.area * (deep <= NEAR_CM / 100), 1)
    print("left out", why)
    print(f"{len(kept)} pits: gleyed within {NEAR_CM} cm {yes.mean():.0%}, at any depth {(gley < 999).mean():.0%}. A slowly permeable layer under {tight[yes].mean():.0%} of the gleyed, {tight[~yes].mean():.0%} of the others")
    both = rankdata(heavy) / len(yes) + rankdata(spare) / len(yes)
    for t, s in (("wold, share of square wet in winter", wet), ("wold, mean depth to winter water", -np.nansum(p.area * np.minimum(deep, 20), 1)), ("clay off bare lime", heavy), ("rain less evaporation", spare), ("clay and rain", both),
                 ("flatness", -g["slope"])):
        print(f"  {t:36s} {ahead(np.asarray(s, float), yes):.2f}")
    for t, s in (("wold, half the square wet", wet >= 0.5), ("wold, a tenth", wet >= 0.1), ("clay off bare lime", heavy)):
        print(f"  {t:26s} finds {s[yes].mean():.0%}, leaves alone {(~s[~yes]).mean():.0%}, right {yes[s].mean() if s.any() else np.nan:.0%}")
    typical = np.nansum(p.area * np.minimum(deep, 20), 1)
    for t, s in (("gleyed over a tight layer", yes & tight), ("gleyed, no tight layer", yes & ~tight), ("others", ~yes)):
        print(f"  {t:26s} {s.sum():5d} pits: wold's winter water {np.median(typical[s]):.1f} m down at the middle square, {np.percentile(typical[s], [25, 75]).round(1)}")

    grid, cover = np.array(g["rock"]), np.array(g["cover"])
    steep = np.array([r["SLOPE"] if r["SLOPE"] is not None else np.nan for r in kept], float)
    print(f"  slope at the pit itself, {np.isfinite(steep).sum()} pits: flatness {ahead(-steep, yes):.2f}; for the tight layer {ahead(-steep, tight):.2f}")
    print(f"  the tight layer foretold by clay off bare lime {ahead(heavy.astype(float), tight):.2f}; gleyed foretold by the pit's own tight layer {ahead(tight.astype(float), yes):.2f}")
    for t, v in (("texture named", name), ("cover", cover), ("rock", grid)):
        print(f"  tight layer by {t}:", ", ".join(f"{k} {tight[v == k].mean():.2f} ({(v == k).sum()})" for k in sorted(set(v), key=lambda k: -tight[v == k].mean()) if (v == k).sum() >= 25))
    depth = np.array([r["DSPL"] for r in kept], float)[tight]
    print(f"  where there is one it lies {np.median(depth):.0f} cm down, quarters {np.percentile(depth, [25, 75])}; gleyed within 40 cm over it {yes[tight].mean():.0%}, by rain less evaporation in thirds", [f"{yes[tight & (spare >= a) & (spare < b)].mean():.0%}" for a, b in zip([-1e9, *np.quantile(spare[tight], [1 / 3, 2 / 3])], [*np.quantile(spare[tight], [1 / 3, 2 / 3]), 1e9], strict=True)])


if __name__ == "__main__":
    main(*sys.argv[1:5])
