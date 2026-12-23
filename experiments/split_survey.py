"""Deals River Habitat Survey sites (Environment Agency, OGL v3) by 10 km square, before width or depth is scored.

uv run --with pandas --with openpyxl python experiments/split_survey.py ../../worldtree/personal/wold/data/raw/rhs/rhs_survey_details.zip

Kept: the least modified channels (habitat modification class 1 or 2 of 5), one survey a site, the latest. bank_height.py split some
of these sites in half earlier. Those it was fitted to stay out of `test` and `sealed`, and those it was tested on stay out of `build`.
Sealed sites go to a file of their own, without values: add --release to fill them in, for a release only."""

import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from bank_height import sites as earlier

from wold.cards import deal
from wold.sources.terrain import os_square

ROOT = Path(__file__).parents[1]
SPLIT = "river survey"


def place(ngr: str) -> tuple[float, float]:
    e, n = ngr[2:7], ngr[7:12]
    x, y = os_square(ngr[:2] + e[0] + n[0])
    return x + int(e[1:]), y + int(n[1:])


with zipfile.ZipFile(sys.argv[1]) as z, z.open(z.namelist()[0]) as f:
    d = pd.read_excel(f, sheet_name="Data")
for c in ("CHANNEL_BANKFULL_WIDTH", "CHANNEL_WATER_WIDTH", "CHANNEL_WATER_DEPTH"):
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["site"] = d["SITE_ID"].astype(str)
d["date"] = pd.to_datetime(d["SURVEY_DATE"], format="%d/%m/%Y", errors="coerce")
ok = d["HMS_CLASS"].isin([1, 2]) & d["date"].notna() & d["NGR_SITE"].astype(str).str.fullmatch(r"[A-Z]{2}\d{10}")
ok &= (d[["CHANNEL_BANKFULL_WIDTH", "CHANNEL_WATER_WIDTH", "CHANNEL_WATER_DEPTH"]] > 0).all(axis=1)
d = d[ok].sort_values("date").drop_duplicates("site", keep="last")
xy = np.array([place(s) for s in d["NGR_SITE"]])
square = [f"{int(x // 10_000)}_{int(y // 10_000)}" for x, y in xy]
part = deal(set(square), SPLIT)
old = earlier(sys.argv[1])
names = np.random.default_rng(0).permutation(old["site"].unique())
fitted, tested = set(names[: len(names) // 2]), set(names[len(names) // 2 :])
out = pd.DataFrame({"part": [part[s] for s in square], "site": d["site"].values, "x": xy[:, 0].astype(int), "y": xy[:, 1].astype(int), "month": d["date"].dt.month.values,
                    "bankfull_m": d["CHANNEL_BANKFULL_WIDTH"].values, "width_m": d["CHANNEL_WATER_WIDTH"].values, "depth_m": d["CHANNEL_WATER_DEPTH"].values,
                    "at": d["LOCATION_OF_MEASUREMENT"].astype(str).str.strip().str.lower().values})
clash = np.where(out["part"] == "build", out["site"].isin(tested), out["site"].isin(fitted))
print(len(out), "sites;", int(clash.sum()), "left out, as the earlier split has them on the other side")
out = out[~clash]
print(Counter(part.values()), "squares;", Counter(out["part"]), "sites; measured at", Counter(out["at"]))
out[out["part"] != "sealed"].to_csv(ROOT / "checks/data/river_survey.csv", index=False)
sealed = out[out["part"] == "sealed"]
if "--release" not in sys.argv:
    sealed = sealed.assign(bankfull_m="", width_m="", depth_m="", at="")
sealed.to_csv(ROOT / "checks/data/river_survey_sealed.csv", index=False)
