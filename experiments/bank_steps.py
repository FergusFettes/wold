"""What the three riverbank changes do to the trees: bank_steps.yaml has the steps and what is expected.

uv run --with-editable <weald> python experiments/bank_steps.py bank dry_riverbank --out out/e1/bank-steps [--years 800]

Cases of one store are columns of one batch, on the same draws. One file a place and run is written; one that exists is skipped."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from storage import scaled
from switches import HERE, LIMITS, SUPPLY, grow
from weald.taxa.library import load

SEEDS = 5
T95 = 2.776 / SEEDS**0.5
TAXA = ("alder", "white_willow", "ash", "oak", "elm", "lime", "beech", "birch", "pine")


def ground(plan, run, place, cases, years, alpha):
    """Stands of one place under every case of one store, each in the average year and with yearly weather."""
    tables = [c["table"] for c in cases.values()]
    spec = {"factors": dict.fromkeys(("weather", "soil", "table", "canopy")), "block": plan["block"], "patches": run["patches"],
            "min_area": run.get("min_area", plan["min_area"]), "habitats": run.get("habitats"), "areas": run.get("areas") and HERE.parent / run["areas"],
            "cases": [[w, plan["soil"], t, "off"] for t in tables for w in ("off", "simple")]}
    store = HERE.parent / plan["stores"][next(iter(cases.values()))["store"]]
    g = scaled(spec, place, store, alpha, plan["storage"])
    names, wide = [g.e.places.habitats[h] for h in g.h], 2 * SEEDS * run["patches"]
    for c, case in enumerate(cases.values()):
        for row, habitat in enumerate(names):
            for field, value in case.get(habitat, {}).items():
                g.fixed[field][row, c * wide:(c + 1) * wide] = value
    return g, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("place")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int)
    a = ap.parse_args()
    plan = yaml.safe_load((HERE / "bank_steps.yaml").read_text())
    run, years = plan["runs"][a.run], a.years or plan["years"]
    last = min(plan["last"], years // 2)
    cases = {k: v for k, v in (plan["steps"] | plan["around"]).items() if k not in run.get("leave_out", ())}
    lib = load("british15+riparian")
    alpha = 1 - np.asarray(lib.arrays(["kdrtol"])["kdrtol"])
    a.out.mkdir(parents=True, exist_ok=True)
    for supply, rain in SUPPLY.items():
        file = a.out / f"{a.run}-{a.place}-{supply}.csv"
        if file.exists():
            continue
        rows, t0 = [], time.perf_counter()
        for store in plan["stores"]:
            some = {k: v for k, v in cases.items() if v["store"] == store}
            g, names = ground(plan, run, a.place, some, years, alpha)
            ba, *_ = grow(g, lib, years, rain, "individuals", last, **LIMITS["yearly"])
            assert np.abs(g.e.residual()).max() < 1e-6
            end = ba[-last // 10:].mean(0).reshape(len(names), len(some), 2, SEEDS, run["patches"], -1).mean(4)
            area = g.e.places.area[0, g.h]
            for (h, habitat), (c, case), (w, weather), s in ((x, y, z, s) for x in enumerate(names) for y in enumerate(some)
                                                             for z in enumerate(("average", "yearly")) for s in range(SEEDS)):
                rows += [(a.place, habitat, area[h], case, weather, s, t, float(v)) for t, v in zip(lib.names, end[h, c, w, s], strict=True)]
        d = pd.DataFrame(rows, columns=["place", "habitat", "area", "case", "weather", "seed", "taxon", "ba"])
        d.to_csv(file, index=False)
        print(f"\n{a.run} {a.place}, seed {supply}, {years} years, {time.perf_counter() - t0:.0f} s")
        report(d, list(cases))


def report(d: pd.DataFrame, cases: list[str]):
    ground = d.drop_duplicates(["case", "habitat"]).groupby("case")["area"].sum()  # stores differ in their areas
    d = d.assign(ba=d["ba"] * d["area"] / d["case"].map(ground))
    v = d.pivot_table(index=["case", "weather", "seed"], columns="taxon", values="ba", aggfunc="sum")
    total = v.sum(axis=1).unstack("weather")
    loss = total["yearly"] - total["average"]
    for c in cases:
        t, x, y = total.loc[c], loss.loc[c], v.loc[(c, "yearly")].mean()
        share = (y / y.sum()).reindex(list(TAXA))
        print(f"  {c:36s} average {t['average'].mean():5.1f} +-{t['average'].std() * T95:.1f} m2/ha, yearly {t['yearly'].mean():5.1f} +-{t['yearly'].std() * T95:.1f}, "
              f"dry years {x.mean():+5.1f} +-{x.std() * T95:.1f} ({x.mean() / t['average'].mean():+.0%}); share with yearly weather: "
              + ", ".join(f"{k} {s:.0%}" for k, s in share.items() if s >= 0.02 or k in TAXA[:2]))


if __name__ == "__main__":
    main()
