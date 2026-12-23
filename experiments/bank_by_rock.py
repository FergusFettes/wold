"""Bank height over the water by the rock of the square, against the line for all rivers (floodplain_level.yaml): River Habitat Survey.

uv run --with pandas --with openpyxl python experiments/bank_by_rock.py data/raw/rhs/rhs_survey_details.zip STORE"""

import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from wold.store import fetch, load_manifest

sys.path.insert(0, str(Path(__file__).parent))
from bank_height import sites  # noqa: E402


def metres(ref: str) -> tuple[float, float]:
    """East and north of a grid reference with letters."""
    m = re.fullmatch(r"([A-HJ-Z])([A-HJ-Z])(\d+)", str(ref).replace(" ", "").upper())
    if not m or len(m[3]) % 2:
        return np.nan, np.nan
    a, b = ("ABCDEFGHJKLMNOPQRSTUVWXYZ".index(q) for q in m.groups()[:2])
    k = len(m[3]) // 2
    return ((a - 2) % 5 * 5 + b % 5) * 1e5 + int(m[3][:k]) * 10 ** (5 - k), (19 - a // 5 * 5 - b // 5) * 1e5 + int(m[3][k:]) * 10 ** (5 - k)


def main(rhs: str, store: str) -> None:
    d = sites(rhs)
    with zipfile.ZipFile(rhs) as z, z.open(z.namelist()[0]) as f:
        ref = pd.read_excel(f, sheet_name="Data", usecols=["NGR_SITE"])["NGR_SITE"]
    x, y = np.array([metres(r) for r in ref[d.index]]).T
    f, m = fetch([0, 0, 660_000, 1_230_000], "open", store).fields, load_manifest(store, "open")
    ok = (x >= 0) & (x < 660_000) & (y >= 0) & (y < 1_230_000)
    d, x, y = d[ok], x[ok], y[ok]
    code = f["bedrock_class"][(1_229_999 - y).astype(int) // 1000, x.astype(int) // 1000]
    d["rock"] = [m["fields"]["bedrock_class"]["enum"][int(c)] if np.isfinite(c) else "none" for c in code]
    names = np.random.default_rng(0).permutation(sites(rhs)["site"].unique())  # the split of bank_height.py
    half = d["site"].isin(set(names[: len(names) // 2]))
    fit = d[half]
    b, a = np.polyfit(np.log(fit["width"]), np.log(fit["bank"]), 1)
    d["over"] = np.log(d["bank"]) - a - b * np.log(d["width"])
    print(f"{len(d)} surveys; line {np.exp(a):.3f} width^{b:.3f}. Bank height over the line, middle, by rock: to fit (n), to test (n)")
    for rock, g in d.groupby("rock"):
        h = half[g.index]
        if h.sum() >= 10:
            e = g["over"]
            print(f"  {rock:26s}{np.exp(e[h].median()):5.2f} ({h.sum():3d})  {np.exp(e[~h].median()):5.2f} ({(~h).sum():3d})   middle half of all {np.exp(e.quantile(0.25)):.2f} to {np.exp(e.quantile(0.75)):.2f}")
    by = np.exp(d[half].groupby("rock")["over"].median())
    t = d[~half]
    for name, k in (("line", 1.0), ("line by rock", t["rock"].map(by).fillna(1.0))):
        miss = np.abs(t["over"] - np.log(k))
        print(f"  test, {name}: middle miss a factor of {np.exp(miss.median()):.3f}, on chalk {np.exp(miss[t['rock'] == 'chalk'].median()):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
