"""One self-contained page for experiment 1, from its results.

uv run python experiments/page.py out/e1/yearly report.html --words words.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SWITCH = {"weather": "Yearly weather", "soil": "Two soil layers", "table": "Water table", "canopy": "Canopy feeds back"}
KIND = {"basal_area": "Basal area", "share": "Species shares", "species": "Number of species", "growth_stops": "Drought stops growth"}
# Soil layers are judged against the finely stepped single store, so the month's own error is not counted as theirs.
ARMS = {(soil, arm + dry): "dry" if dry else "all" for soil, arm in ((True, "converged"), (False, "monthly")) for dry in ("", ", yearly weather")}
SETUPS = [("off", "off", "Average year"), ("simple", "off", "Yearly weather"), ("simple", "limited", "Yearly weather and water table")]
TREES = {"Lime": ["lime"], "Ash": ["ash"], "Elm": ["elm"], "Pine": ["pine"], "Aspen": ["aspen"], "Alder and willows": ["alder", "willow", "white_willow"],
         "Birch": ["birch"]}


def table(root: Path) -> pd.DataFrame:
    d = pd.read_csv(root / "table.csv", keep_default_na=False, na_values={"value": [""]})
    return d[(d["soil"] == "simple") & (d["canopy"] == "off")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--words", type=Path, required=True, help="title, lede and a paragraph for each part")
    a = ap.parse_args()
    v = pd.read_csv(a.root / "bins" / "verdicts.csv")
    keep = lambda d: d[[("soil" in s.split(" x "), arm) in ARMS for s, arm in zip(d["switch"], d["arm"], strict=True)]]  # noqa: E731
    v = keep(v).copy()
    loss = (v["switch"] == "weather") & (v["kind"] == "basal_area")  # against the average year's forest, not the mean of both
    v.loc[loss, "half"] /= (1 - v.loc[loss, "effect"] / 2) ** 2
    v.loc[loss, "effect"] /= 1 - v.loc[loss, "effect"] / 2
    firm = pd.read_csv(a.root / "individuals" / "agreement.csv")
    firm = keep(firm).set_index(["arm", "supply", "switch", "place", "kind"])["firm"].to_dict()
    name = lambda s: " × ".join(SWITCH[x] if i == 0 else SWITCH[x].lower() for i, x in enumerate(s.split(" x ")))  # noqa: E731
    order = [s for s in dict.fromkeys(v["switch"]) if " x " not in s]
    order = [s for s in SWITCH if s in order] + sorted(s for s in dict.fromkeys(v["switch"]) if " x " in s)
    places = json.loads(v["place"].drop_duplicates().to_json(orient="values"))
    cells = [{"a": ARMS["soil" in r.switch.split(" x "), r.arm], "s": r.supply, "w": order.index(r.switch), "p": r.place, "k": r.kind, "o": r.outcome, "e": None if pd.isna(r.effect) else round(r.effect, 3),
              "h": None if pd.isna(r.half) else round(r.half, 3), "v": r.verdict, "f": firm.get((r.arm, r.supply, r.switch, r.place, r.kind))} for r in v.itertuples()]
    ba, share = [], []
    for trees in ("bins", "individuals"):
        d = table(a.root / trees)
        for (w, t, _), i in zip(SETUPS, range(3), strict=True):
            x = d[(d["weather"] == w) & (d["table"] == t)]
            b = x[x["outcome"] == "basal_area"].groupby(["supply", "place"])["value"]
            ba += [{"t": trees, "s": s, "p": p, "i": i, "v": [round(float(q), 1) for q in g]} for (s, p), g in b]
            m = x[x["outcome"].str.startswith("share_")].groupby(["supply", "place", "outcome"])["value"].mean().unstack()
            for (s, p), r in m.iterrows():
                parts = [round(float(sum(r.get(f"share_{k}", 0.0) for k in ks)), 3) for ks in TREES.values()]
                share.append({"t": trees, "s": s, "p": p, "i": i, "v": [*parts, round(max(1 - sum(parts), 0), 3)]})
    g = pd.read_csv(a.root / "limits" / "signals.csv")
    g = g.assign(k=g["varies"].replace("drought+degree_days+cold+warm", "all"))
    trees = [c for c in g.columns if c not in ("place", "supply", "varies", "k", "all", "interval", "growth_stops")]
    signals = [{"p": r["place"], "s": r["supply"], "k": r["k"], "e": round(r["all"], 2), "h": round(r["interval"], 2),
                "t": ", ".join(f"{t} {x:+.1f}" for t, x in r[trees].astype(float).sort_values(key=abs, ascending=False).head(3).items())} for _, r in g.iterrows()]
    run = json.loads((a.root / "bins" / "run.json").read_text())
    data = {"words": json.loads(a.words.read_text()), "switches": [name(s) for s in order], "kinds": KIND, "places": places, "cells": cells, "ba": ba, "share": share, "signals": signals,
            "setups": [s[2] for s in SETUPS], "trees": [*TREES, "Other"], "cost": run["ms_a_year_per_100_runs"], "seconds": run["seconds"],
            "sha": {"wold": run["wold"], "weald": run["weald"]}, "bars": run["spec"]["matters"]}
    a.out.write_text((HERE / "page.html").read_text().replace("__DATA__", json.dumps(data).replace("</", "<\\/")))


if __name__ == "__main__":
    main()
