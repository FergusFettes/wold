"""Each storm run less the reset run, place by place, paired by seed.

uv run python experiments/storm_compare.py out/c1/storms reset storm0 storm05 storm1"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student


def table(root: Path) -> pd.DataFrame:
    d = pd.read_csv(root / "table.csv", keep_default_na=False, na_values={"value": [""]})
    return d.set_index(["supply", "place", "outcome", "seed"])["value"].unstack()


def mean_half(x: pd.DataFrame) -> pd.DataFrame:
    n = x.notna().sum(axis=1)
    return pd.DataFrame({"mean": x.mean(axis=1), "half": x.std(axis=1, ddof=1) / np.sqrt(n) * student.ppf(0.975, n - 1)})


if __name__ == "__main__":
    root, base, *others = Path(sys.argv[1]), *sys.argv[2:]
    b = table(root / base)
    runs = {o: table(root / o) for o in others}
    for supply in b.index.unique("supply"):
        print(f"\nseed {supply}: basal area, m2/ha; change on {base}, with 95 % range over seeds; largest changes of share, points")
        for place in b.index.unique("place"):
            print(f"  {place:14s} {base} {b.loc[(supply, place, 'basal_area')].mean():5.1f}")
            for o, r in runs.items():
                d = mean_half(r - b).loc[(supply, place)]
                at = d.loc["basal_area"]
                shares = d[d.index.str.startswith("share_")]
                shares = shares[shares["mean"].abs() > shares["half"]]["mean"]
                top = shares.reindex(shares.abs().sort_values(ascending=False).index)[:4]
                print(f"    {o:8s} {r.loc[(supply, place, 'basal_area')].mean():5.1f} ({at['mean']:+5.1f} +-{at['half']:4.1f})  " + ", ".join(f"{k[6:]} {100 * v:+.0f}" for k, v in top.items()))
