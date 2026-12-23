"""What grows at Wicken and Knepp under weald's limits on wet ground (fen_wet.yaml).

uv run python experiments/fen_wet.py out/c3/wet"""

import sys
from pathlib import Path

import pandas as pd

if __name__ == "__main__":
    for place in ("fen", "clay"):
        print(f"\n{place}: m2/ha; shares, %")
        for root in sorted(Path(sys.argv[1]).iterdir()):
            if not (root / "table.csv").exists():
                continue
            t = pd.read_csv(root / "table.csv")
            d = t[t.place == place].groupby("outcome")["value"].mean()
            share = d[d.index.str.startswith("share_")].sort_values(ascending=False)
            print(f"  {root.name:20s} {d['basal_area']:5.1f}  " + ", ".join(f"{k[6:]} {100 * v:.0f}" for k, v in share[:7].items() if v >= 0.005))
