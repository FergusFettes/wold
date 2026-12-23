"""4.2 Topsoil texture group (coarse, medium, fine) and stoniness, from WoSIS British profiles (0-30 cm, layer-weighted),
against the texture wold gives the profile cell's largest habitat. wold has no stones, so stony ground is reported apart."""

import csv
from collections import defaultdict

import numpy as np
from pyproj import Transformer

from wold.engine import site

from c4_1_depth_class import STORE

CHECK = dict(
    id="4.2", mark="right class 2 in 3, in each class", data=["checks/data/wosis_gb_*.csv"],
    licence="WoSIS 2023-12 (ISRIC): CC BY 3.0/4.0 sets; EU-SPADE CC BY-NC 4.0: scored here only, never an input, not to be shipped",
    kind="split", parts=["build", "test", "sealed"],
    expected="coarse right 0.2-0.4, medium 0.3-0.5, fine 0.4-0.6; worst 0.2-0.35; FAIL. Stony share (>15 % stones) 0.2-0.4, all missed",
    levels=["standard"], minutes=5,
)
TOP_CM = 30
STONY = 15.0
COARSE = {"sand", "loamy_sand", "sandy_loam"}
FINE = {"clay_loam", "silty_clay_loam", "sandy_clay_loam", "clay", "silty_clay", "sandy_clay"}


def usda(clay, sand, silt):
    """USDA texture class from percentages."""
    if silt + 1.5 * clay < 15:
        return "sand"
    if silt + 2 * clay < 30:
        return "loamy_sand"
    if clay >= 40:
        return "clay" if silt < 40 and sand <= 45 else "silty_clay" if silt >= 40 else "sandy_clay"
    if clay >= 35 and sand > 45:
        return "sandy_clay"
    if clay >= 27:
        return "silty_clay_loam" if sand <= 20 else "clay_loam" if sand <= 45 else "sandy_clay_loam"
    if clay >= 20 and sand > 45 and silt < 28:
        return "sandy_clay_loam"
    if silt >= 80 and clay < 12:
        return "silt"
    if silt >= 50:
        return "silt_loam"
    if clay >= 7 and silt >= 28 and sand <= 52:
        return "loam"
    return "sandy_loam"


def group(t):
    return "coarse" if t in COARSE else "fine" if t in FINE else "medium"


def topsoil(path, ids):
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for r in csv.DictReader(open(path)):
        if r["profile_id"] not in ids or not r["value_avg"]:
            continue
        lo, hi = float(r["upper_depth"] or 0), min(float(r["lower_depth"] or 0), TOP_CM)
        if hi > lo:
            a = acc[r["profile_id"]][r["property"]]
            a[0] += float(r["value_avg"]) * (hi - lo)
            a[1] += hi - lo
    return {p: {k: s / w for k, (s, w) in v.items()} for p, v in acc.items()}


def run(level, data):
    if not (STORE / "open" / "manifest.json").exists():
        raise FileNotFoundError(str(STORE / "open" / "manifest.json"))
    part = {r["site_id"]: r["part"] for r in csv.DictReader(open(data.file("wosis_gb_split.csv")))}
    prof = {r["profile_id"]: r for r in csv.DictReader(open(data.file("wosis_gb_profiles.csv"))) if part.get(r["site_id"]) == data.part}
    top = topsoil(data.file("wosis_gb_layers.csv"), prof.keys())
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    seen, pred, stones = [], [], []
    for pid, t in top.items():
        x, y = to.transform(float(prof[pid]["longitude"]), float(prof[pid]["latitude"]))
        try:
            pl, _ = site.read([STORE], [(pid, x, y)])
        except ValueError:
            continue
        if "cfvo" in t:
            stones.append(t["cfvo"] >= STONY)
        if all(k in t for k in ("clay", "sand", "silt")):
            s = t["clay"] + t["sand"] + t["silt"]
            seen.append(group(usda(*(100 * t[k] / s for k in ("clay", "sand", "silt")))))
            pred.append(group(pl.texture[0][int(np.argmax(pl.area[0]))]))
    seen, pred = np.array(seen), np.array(pred)
    right = {c: float(np.mean(pred[seen == c] == c)) if (seen == c).any() else float("nan") for c in ("coarse", "medium", "fine")}
    common = max(right, key=lambda c: (seen == c).sum())
    v = min(x for x in right.values() if x == x)
    return dict(value=v, unit="worst class right", better="higher", baseline=min(1.0 if c == common else 0.0 for c in right),
                passed=v >= 2 / 3, partial=True, n=len(seen),
                parts=right | {f"n_{c}": int((seen == c).sum()) for c in right} | {"stony_share": float(np.mean(stones)) if stones else float("nan"), "n_stones": len(stones)},
                note="wold has no stones; stony (>=15 % by volume in 0-30 cm) is always missed")
