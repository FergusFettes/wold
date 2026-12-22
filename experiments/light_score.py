"""Score two canopy rules on measured floor light, by rules fixed before the run.

    uv run python experiments/light_score.py STANDS.csv LEFT_OUT.csv FUNCTIONS.py --old NAME --new NAME --out RESULT.json

FUNCTIONS.py holds two functions f(taxon, basal_area_m2_ha, dbh_cm) -> share of open light, raising KeyError for a
taxon without numbers. The score is the mean absolute log of modelled over measured light, averaged within each study
and method, then over a study's methods, then over studies. The result file is never overwritten.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

SIZE, SIZE_CHECKS = (
    25.0,
    (15.0, 40.0),
)  # cm, for stands whose stem size is not in print; prior
MARGIN = 0.05  # scores this close, as a ratio, are level
TAXA = {
    "Betula pendula": "birch", "Betula pubescens": "birch", "Pinus sylvestris": "pine", "Corylus avellana": "hazel",
    "Quercus robur": "oak", "Quercus petraea": "oak", "Ulmus glabra": "elm", "Alnus glutinosa": "alder",
    "Tilia cordata": "lime", "Fraxinus excelsior": "ash", "Fagus sylvatica": "beech", "Salix caprea": "willow",
    "Juniperus communis": "juniper", "Populus tremula": "aspen", "Taxus baccata": "yew", "Ilex aquifolium": "holly",
    "Sorbus aucuparia": "rowan", "Acer pseudoplatanus": "sycamore", "Carpinus betulus": "hornbeam",
    "Prunus avium": "cherry", "Malus sylvestris": "crab_apple", "Salix alba": "white_willow",
}  # fmt: skip


def num(row, key):
    return float(row[key]) if (row.get(key) or "").strip() else None


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def prepare(rows, functions, own_sizes=None):
    """(stands to score, stands listed with the reason). Both functions must know the taxon."""
    stands, listed = [], []
    for r in rows:
        who = dict(study=r["study"], stand=r["stand"], species=r["main_species"])
        ba, stems, printed = (
            num(r, "basal_area_m2_ha"),
            num(r, "stems_ha"),
            num(r, "mean_dbh_cm"),
        )
        taxon = TAXA.get(r["main_species"])
        if ba is None and stems and printed:
            ba = stems * math.pi * (printed / 200) ** 2
        why = "no taxon" if taxon is None else "no basal area" if ba is None else None
        for f in functions if why is None else ():
            try:
                f(taxon, ba, SIZE)
            except KeyError:
                why = "a canopy has no numbers for the taxon"
        if why:
            listed.append(who | dict(why=why))
            continue
        own = (own_sizes or {}).get((r["study"], r["stand"]))
        size = own or (200 * math.sqrt(ba / stems / math.pi) if stems else printed)
        light = num(r, "light_pct")
        if light is None or not 0 < light <= 100:
            raise ValueError(f"{who}: light_pct {r['light_pct']!r}")
        stands.append(
            who
            | dict(
                taxon=taxon,
                method=r["method"],
                ba=ba,
                size=size,
                printed=printed,
                light=light / 100,
            )
        )
    return stands, listed


def ratios(stands, f, default_size, printed=False):
    out = []
    for s in stands:
        size = (s["printed"] if printed else None) or s["size"] or default_size
        share = float(f(s["taxon"], s["ba"], size))
        if not 0 < share <= 1:
            raise ValueError(
                f"{s['study']} {s['stand']}: modelled light {share}, not a share"
            )
        out.append(math.log(share / s["light"]))
    return out


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def summarise(stands, logs):
    """Error (mean absolute log ratio) and bias (mean log ratio), each averaged in the fixed order."""

    def grouped(key):
        g = defaultdict(list)
        for s, v in zip(stands, logs, strict=True):
            g[key(s)].append(v)
        return g

    def pair(v):
        return dict(n=len(v), error=mean(map(abs, v)), bias=mean(v))

    cells = {
        k: pair(v) for k, v in grouped(lambda s: (s["study"], s["method"])).items()
    }
    studies = {}
    for name in sorted({k[0] for k in cells}):
        c = [v for k, v in cells.items() if k[0] == name]
        studies[name] = dict(
            n=sum(v["n"] for v in c),
            **{q: mean(v[q] for v in c) for q in ("error", "bias")},
        )
    return dict(
        error=mean(v["error"] for v in studies.values()),
        bias=mean(v["bias"] for v in studies.values()),
        studies=studies,
        species={
            k: pair(v) for k, v in sorted(grouped(lambda s: s["species"]).items())
        },
        methods={k: pair(v) for k, v in sorted(grouped(lambda s: s["method"]).items())},
    )


def verdict(old, new):
    """'new' or 'old' if one is over 5 % better on average and not over 5 % worse in any study; else 'draw'."""

    def beats(a, b):
        return a["error"] < (1 - MARGIN) * b["error"] and all(
            a["studies"][k]["error"] <= (1 + MARGIN) * b["studies"][k]["error"]
            for k in b["studies"]
        )

    return "new" if beats(new, old) else "old" if beats(old, new) else "draw"


def score(rows, thin_rows, old, new, own_sizes=None):
    """The decision and every case behind it. Any case that disagrees makes it a draw."""
    stands, listed = prepare(rows, (old, new), own_sizes)
    studies = {s["study"] for s in stands}
    thin, _ = prepare(
        [r for r in thin_rows if r["left_out"] == "not closed"], (old, new), own_sizes
    )
    thin = [s for s in thin if s["study"] in studies]

    def case(pool, size, printed=False):
        a, b = (summarise(pool, ratios(pool, f, size, printed)) for f in (old, new))
        return dict(stands=len(pool), old=a, new=b, verdict=verdict(a, b))

    sizes = (
        (SIZE, *SIZE_CHECKS)
        if any(s["size"] is None for s in stands + thin)
        else (SIZE,)
    )
    cases = {}
    for name, pool in (("main", stands), ("thin plots back", stands + thin)):
        for size in sizes:
            cases[f"{name}, {size:g} cm where missing"] = case(pool, size)
    verdicts = {c["verdict"] for c in cases.values()}
    return dict(
        decision=verdicts.pop() if len(verdicts) == 1 else "draw",
        cases=cases,
        beside_printed_sizes=case(stands, SIZE, printed=True),
        listed=listed,
    )


def load(path, *names):
    spec = importlib.util.spec_from_file_location("light_functions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [getattr(module, n) for n in names]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stands", type=Path)
    ap.add_argument("left_out", type=Path)
    ap.add_argument("functions", type=Path)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument(
        "--sizes", type=Path, help="csv of study, stand, dbh_cm found in print"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: the test has been run")
    own = (
        {(r["study"], r["stand"]): float(r["dbh_cm"]) for r in read(a.sizes)}
        if a.sizes
        else None
    )
    result = score(
        read(a.stands), read(a.left_out), *load(a.functions, a.old, a.new), own
    )
    files = [
        p for p in (a.stands, a.left_out, a.functions, a.sizes, Path(__file__)) if p
    ]
    result["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    with open(a.out, "x") as f:
        json.dump(result, f, indent=1)
    for name, c in result["cases"].items():
        print(
            f"{name}: old {c['old']['error']:.3f}, new {c['new']['error']:.3f}, n {c['stands']}: {c['verdict']}"
        )
    print("decision:", result["decision"])


if __name__ == "__main__":
    main()
