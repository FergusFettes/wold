"""What grows under weald's three warmth rules (warmth.yaml), and what dry years take under each.

uv run python experiments/warmth.py out/c3/warmth"""

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import t as student

RULES = ("old", "A", "B")


def table(root: Path) -> pd.DataFrame:
    d = pd.read_csv(root / "table.csv", keep_default_na=False, na_values={"value": [""]})
    return d.set_index(["supply", "place", "outcome", "seed"])["value"].unstack()


def spread(x: pd.Series) -> str:
    return f"{x.mean():+5.1f} +-{student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5:4.1f}"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    runs = {r: table(root / r) for r in RULES}
    steady = {r: table(root / f"{r}-steady") for r in RULES if (root / f"{r}-steady" / "table.csv").exists()}
    for supply in ("always", "sparse"):
        print(f"\nseed {supply}: m2/ha (standard deviation over seeds); share of runs unsettled; shares, %")
        for place in runs["A"].index.unique("place"):
            for r, t in runs.items():
                d = t.loc[(supply, place)]
                share = d[d.index.str.startswith("share_")].mean(axis=1).sort_values(ascending=False)
                ba = d.loc["basal_area"]
                print(f"  {place:14s} {r:4s} {ba.mean():5.1f} ({ba.std():3.1f}) {d.loc['unsettled'].mean():4.1f}  "
                      + ", ".join(f"{k[6:]} {100 * v:.0f}" for k, v in share[:7].items()) + f" | lime {100 * share['share_lime']:.1f}, elm {100 * share['share_elm']:.1f}, oak {100 * share['share_oak']:.1f}")
    if steady:
        print("\nreal weather against the average year every year: change in basal area, %, mean and 95 % range over pairs of seeds")
        for supply in ("always", "sparse"):
            for place in runs["A"].index.unique("place"):
                at = (supply, place, "basal_area")
                print(f"  {supply:7s} {place:14s} " + "   ".join(f"{r} {spread(100 * (runs[r].loc[at] / steady[r].loc[at] - 1))}" for r in steady))
