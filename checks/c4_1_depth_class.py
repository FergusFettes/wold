"""4.1 Soil depth as a class, shallow (rock within 1 m), gleyed, or deep, from WoSIS British profiles' WRB or FAO
names, against wold's soil depth at the profile's cell. Each class is scored on its own."""

import csv
import os
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import site

CHECK = dict(
    id="4.1", mark="right class 2 in 3, in each class", data=["checks/data/wosis_gb_*.csv"],
    licence="WoSIS 2023-12 (ISRIC): GB-SCT-NSIS1, EU-FOREGS, EU-GEMAS, WD-ISIS CC BY 4.0; WD-WISE, WD-eSOTER CC BY 3.0; "
            "EU-SPADE CC BY-NC 4.0: scored here only, never an input, not to be shipped",
    kind="split", parts=["build", "test", "sealed"],
    expected="deep right 0.85-0.95, shallow right 0.10-0.30, gleyed not predicted (0); FAIL. Peat (added after the class choice, before any run): right 0.4-0.7",
    levels=["standard"], minutes=5,
)
STORE = Path(os.environ.get("WOLD_GB_STORE", Path(__file__).resolve().parents[1] / "out/gb-7b9c022/natural"))
SHALLOW_M = 1.0
MIN_N = 10  # no score for a class with fewer profiles  # WRB Leptic: continuous rock starting within 100 cm
SHALLOW = ("leptosol", "leptic", "lithic", "lithosol", "ranker", "rendzina")
GLEYED = ("gleysol", "stagnosol", "planosol", "gleyic", "stagnic")
PEAT = ("histosol",)


def soil_class(r):
    names = " ".join(r[k] for k in ("wrb_reference_soil_group", "wrb_prefix_qualifiers", "wrb_suffix_qualifiers",
                                    "wrb_principal_qualifiers", "wrb_supplementary_qualifiers", "fao_major_group",
                                    "fao_soil_unit")).lower()
    if not names.strip():
        return None
    for c, words in (("peat", PEAT), ("shallow", SHALLOW), ("gleyed", GLEYED)):
        if any(w in names for w in words):
            return c
    return "deep"


def run(level, data):
    if not (STORE / "open" / "manifest.json").exists():
        raise FileNotFoundError(str(STORE / "open" / "manifest.json"))
    part = {r["site_id"]: r["part"] for r in csv.DictReader(open(data.file("wosis_gb_split.csv")))}
    rows = [r for r in csv.DictReader(open(data.file("wosis_gb_profiles.csv"))) if part.get(r["site_id"]) == data.part]
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    seen, pts = [], []
    for r in rows:
        c = soil_class(r)
        if c is None:  # unnamed profiles are left out, never counted as deep
            continue
        x, y = to.transform(float(r["longitude"]), float(r["latitude"]))
        seen.append(c)
        pts.append((r["profile_id"], x, y))
    keep, depth, peat = [], [], []
    for k, p in enumerate(pts):
        try:
            pl, f = site.read([STORE], [p])
        except ValueError:  # no land in the cell
            continue
        keep.append(k)
        depth.append(float(np.average(pl.soil_depth[0], weights=pl.area[0])))
        peat.append(f["cover"][0] == "peat")
    seen = np.array(seen)[keep]
    pred = np.where(peat, "peat", np.where(np.array(depth) < SHALLOW_M, "shallow", "deep"))
    classes = ("shallow", "gleyed", "peat", "deep")
    right = {c: float(np.mean(pred[seen == c] == c)) if (seen == c).sum() >= MIN_N else None for c in classes}
    common = max(classes, key=lambda c: (seen == c).sum())
    overall, base = float(np.mean(pred == seen)), float(np.mean(seen == common))
    v = min(x for x in right.values() if x is not None)
    verdict = "beats" if overall > base else "does not beat"
    return dict(value=v, unit="worst class right (classes of 10 or more)", better="higher", baseline=0.0, passed=v >= 2 / 3, partial=True,
                n=len(seen), parts=right | {f"n_{c}": int((seen == c).sum()) for c in classes} | {"right": overall, "right_commonest": base},
                note=f"overall {verdict} always the commonest class ({overall:.2f} against {base:.2f}); wold has no gleyed layer yet; peat is wold's peat cover")
