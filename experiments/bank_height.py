"""How high British river banks stand over the water, against channel width: River Habitat Survey (Environment Agency, OGL v3).

uv run --with pandas --with openpyxl python -I experiments/bank_height.py data/raw/rhs/rhs_survey_details.zip

Heights are from the water on the day of survey to the bank top (RHS manual, section L). Kept: both bank tops are where the
river spills out, and habitat modification class 1 or 2 of 5. The line is fitted to half the sites and tested on the rest."""

import sys
import zipfile

import numpy as np
import pandas as pd

BINS = ((0, 3), (3, 6), (6, 12), (12, 25), (25, 50), (50, 200))
LEFT, RIGHT, WIDTH, DEPTH = "LEFT_BANKTOP_HEIGHT", "RIGHT_BANKTOP_HEIGHT", "CHANNEL_BANKFULL_WIDTH", "CHANNEL_WATER_DEPTH"


def sites(path: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        d = pd.read_excel(f, sheet_name="Data")
    for c in (LEFT, RIGHT, WIDTH, DEPTH):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ok = (d[[LEFT, RIGHT, WIDTH, DEPTH]] > 0).all(axis=1) & (d[WIDTH] < 200) & (d[[LEFT, RIGHT]] < 15).all(axis=1)
    ok &= (d["LEFT_BTH_EQUALS_BFH"] == "YES") & (d["RIGHT_BTH_EQUALS_BFH"] == "YES") & d["HMS_CLASS"].isin([1, 2])
    d = d[ok]
    return pd.DataFrame({"site": d["SITE_ID"].astype(str), "width": d[WIDTH], "bank": d[[LEFT, RIGHT]].mean(axis=1), "depth": d[DEPTH]})


def main():
    d = sites(sys.argv[1])
    names = np.random.default_rng(0).permutation(d["site"].unique())
    half = d["site"].isin(set(names[: len(names) // 2]))  # by site, as some were surveyed twice
    fit, test = d[half], d[~half]
    b, a = np.polyfit(np.log(fit["width"]), np.log(fit["bank"]), 1)
    print(f"bank over water = {np.exp(a):.3f} width^{b:.3f} m, from {len(fit)} surveys; spread about it, log sd {np.std(np.log(fit['bank']) - a - b * np.log(fit['width'])):.2f}")
    b2, a2 = np.polyfit(np.log(fit["width"]), np.log(fit["bank"] + fit["depth"]), 1)
    print(f"bankfull depth  = {np.exp(a2):.3f} width^{b2:.3f} m")
    print(f"tested on {len(test)} others; Nixon: 0.545 Q^(1/3) at Q = (width / 3.33)^2, water at mean flow, a fifth of Q")
    for lo, hi in BINS:
        k = test[(test["width"] >= lo) & (test["width"] < hi)]
        rule = np.exp(a) * k["width"] ** b
        nixon = 0.545 * (k["width"] / 3.33) ** (2 / 3) * (1 - 5**-0.6)
        near = lambda r, k=k: ((k["bank"] / r > 0.5) & (k["bank"] / r < 2)).mean()  # noqa: E731
        print(f"  width {lo:3d}-{hi:<3d} m, n {len(k):4d}: seen {k['bank'].median():.2f} ({k['bank'].quantile(0.1):.2f} to {k['bank'].quantile(0.9):.2f}), "
              f"line {rule.median():.2f}, within a factor of 2 {near(rule):.0%}; Nixon {nixon.median():.2f}, {near(nixon):.0%}")


if __name__ == "__main__":
    main()
