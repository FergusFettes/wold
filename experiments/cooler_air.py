"""The model's snapshots with every past summer cooler: a bound on what our air may do to trees, not a climate (early_air.yaml).

uv run python experiments/cooler_air.py SNAPSHOTS.npz DEGREES OUT.npz     DEGREES taken off May to September of every date but year 0"""

import sys
from pathlib import Path

import numpy as np


def main(path: str, degrees: str, out: str) -> None:
    if Path(out).exists():
        sys.exit(f"{out} is there already")
    v = dict(np.load(path))
    v["temperature"] = v["temperature"].copy()
    v["temperature"][1:, 4:9] -= float(degrees)
    np.savez_compressed(out, **v)


if __name__ == "__main__":
    main(*sys.argv[1:])
