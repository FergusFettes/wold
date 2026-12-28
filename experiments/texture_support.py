"""Which public build profiles can judge a kilometre map? uv run python experiments/texture_support.py"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from pyproj import Transformer

CHECKS = Path(__file__).resolve().parents[1] / "checks"
sys.path.insert(0, str(CHECKS))
from c4_2_texture import TOP_CM, group, topsoil, usda  # noqa: E402

FRACTIONS = ("clay", "sand", "silt")


def complete(rows, depth=TOP_CM):
    """Each fraction measured once throughout the topsoil, without gaps or overlaps."""
    spans = defaultdict(list)
    for row in rows:
        if row["property"] not in FRACTIONS or not row["value_avg"]:
            continue
        if not row["upper_depth"] or not row["lower_depth"]:
            return False
        lo = float(row["upper_depth"])
        hi = min(float(row["lower_depth"]), depth)
        if lo < hi:
            spans[row["property"]].append((lo, hi))
    for key in FRACTIONS:
        end = 0
        for lo, hi in sorted(spans[key]):
            if lo != end:
                return False
            end = hi
        if end != depth:
            return False
    return True


def read(name):
    with (CHECKS / "data" / f"wosis_gb_{name}.csv").open() as stream:
        yield from csv.DictReader(stream)


def build_profiles():
    build = {r["site_id"] for r in read("split") if r["part"] == "build"}
    profiles = {r["profile_id"]: r for r in read("profiles") if r["site_id"] in build}
    layers = defaultdict(list)
    for r in read("layers"):
        if r["profile_id"] in profiles:
            layers[r["profile_id"]].append(r)
    for pid, rows in layers.items():
        yield profiles[pid], rows


def stages_for(label, full, x, y):
    stages = ["classified"]
    if full:
        stages.append("full")
    if label == "Circa 100 m":
        stages.append("located")
        inside = all(100 < v % 1000 < 900 for v in (x, y))
        if inside:
            stages.append("clear")
        if "full" in stages:
            stages.append("both")
            if inside:
                stages.append("inside")

    return stages


def main():
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    counts = defaultdict(list)
    for p, rows in build_profiles():
        pid = p["profile_id"]
        t = topsoil(rows, {pid}).get(pid, {})
        if not all(k in t for k in FRACTIONS):
            continue
        total = sum(t[k] for k in FRACTIONS)
        kind = group(usda(*(100 * t[k] / total for k in FRACTIONS)))
        x, y = to.transform(float(p["longitude"]), float(p["latitude"]))
        stages = stages_for(p["positional_uncertainty"], complete(rows), x, y)
        for stage in stages:
            for survey in ("all", p["dataset_code"]):
                counts[stage, survey, kind].append((int(x // 20000), int(y // 20000)))
    print("profiles / distinct 20 km squares, coarse medium fine")
    for stage in ("classified", "full", "located", "clear", "both", "inside"):
        for survey in sorted({s for _, s, _ in counts}):
            cells = [counts[stage, survey, k] for k in ("coarse", "medium", "fine")]
            print(stage, survey, *(f"{len(c)}/{len(set(c))}" for c in cells))


if __name__ == "__main__":
    main()
