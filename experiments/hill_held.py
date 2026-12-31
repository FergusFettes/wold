"""How often hill soil over rock has a pan, a tight layer or a peaty top, how deep, and by what slope, rain and flow of the rock (hill_held.yaml).

uv run python experiments/hill_held.py STORE LANDIS_FOLDER      building pits and borings, England and Wales; a minute"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pits_gley import table
from sweet_ground import drained

from wold.history.guard import BRITAIN
from wold.sources.ground import BEDROCK, transmissivity
from wold.store import fetch

ROCKS = {"sandstone": ("sandstone", "conglomerate_breccia"), "granite, gneiss": ("felsic_igneous", "gneiss_migmatite", "metamorphic_psammite_quartzite"),
         "basalt, schist, ash": ("mafic_igneous", "metamorphic_pelite_schist", "volcaniclastic"), "mudstone, siltstone, slate": ("mudstone_shale", "siltstone_heterolithic"), "coal rock": ("coal_bearing",)}  # fmt: skip
SLOPES, HILL_M, FEW = (0, 3, 6, 11, 90), 200, 8


def kind(group: str) -> str:
    """What holds the water, by the subgroups of Avery's classification."""
    if group.startswith("10."):
        return "peat"
    if group in ("6.51", "6.52"):
        return "thin iron pan"
    if group.startswith("6.5") or group == "6.41":  # 6.41, a gley podzol closed by humus and not by iron
        return "wet over podzol"
    if group.startswith(("7.", "8.")):
        return "tight or wet subsoil"
    return "free" if group[:2] in ("3.", "5.", "6.", "4.") else ""


def steep(q: dict) -> int | None:
    """The slope told at a pit or boring, degrees; 90 and words stand for none told."""
    v = str(q["SLOPE"])
    return int(v) if v.isdigit() and int(v) < 60 else None


def told(name: str, rows: list, by: dict) -> None:
    """Shares of each kind of holding, with the range over 20 km squares drawn again, for each part named in `by`."""
    k, block = np.array([q["kind"] for q in rows]), np.array([q["block"] for q in rows])
    for part, use in by.items():
        if use.sum() < FEW:
            continue
        held = (k != "free")[use]
        of, rng = [np.flatnonzero(block[use] == b) for b in np.unique(block[use])], np.random.default_rng(0)
        lo, hi = np.percentile([held[np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))])].mean() for _ in range(300)], [5, 95])
        shares = ", ".join(f"{v} {np.mean(k[use] == v):.2f}" for v in ("thin iron pan", "wet over podzol", "tight or wet subsoil", "peat"))
        print(f"  {name}, {part}: {use.sum()} in {len(of)} squares; held {held.mean():.2f} ({lo:.2f} to {hi:.2f}): {shares}")


def main(store: str, folder: str) -> None:
    f, folder = fetch(BRITAIN, "open", store).fields, Path(folder)
    flow = transmissivity({k: np.nan_to_num(f[k]).astype(int) for k in ("bedrock_class", "superficial_class")})
    bare = np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1) & (f["superficial_class"] == 0)
    features = {q["NSI_ID"]: q for q in table(folder / "NSIfeatures.build.jsonl")}
    pan = defaultdict(lambda: 999)
    for q in table(folder / "AUGERprofile.build.jsonl"):
        if "Bf" in str(q["HORIZON_NOTATION"]) and q["UPPER_DEPTH"] is not None:
            pan[q["AUGERID"]] = min(pan[q["AUGERID"]], q["UPPER_DEPTH"])
    for name, key, rows in (("pits", "NSI_ID", table(folder / "NSIsite.build.jsonl")), ("borings", "AUGERID", table(folder / "AUGERsite.build.jsonl"))):
        keep = []
        for q in rows:
            what = kind(str(q["SUBGROUP"]))
            if not what or not q["EASTING"] or steep(q) is None:
                continue
            r, c = 1229 - int(q["NORTHING"] // 1000), int(q["EASTING"] // 1000)
            if not (0 <= r < bare.shape[0] and 0 <= c < bare.shape[1] and bare[r, c]):
                continue
            rock = next((n for n, v in ROCKS.items() if BEDROCK[int(f["bedrock_class"][r, c])] in v), None)
            if rock:
                keep.append({"kind": what, "rock": rock, "slope": steep(q), "high": f["elevation"][r, c] >= HILL_M, "water": float(drained(f["pr"][r, c][None], f["pet"][r, c][None])[0]), "flow": flow[r, c] * np.tan(np.radians(steep(q))) / 280 * 365_250,
                             "block": r // 20 * 1000 + c // 20, "use": q["LANDUSE"], "deep": features.get(q[key], {}).get("DSPL") if name == "pits" else pan[q[key]]})  # fmt: skip
        high, slope, water, rock = (np.array([q[v] for q in keep]) for v in ("high", "slope", "water", "rock"))
        print(f"{name}: {len(keep)} on rock with no drift mapped, {high.sum()} of them over {HILL_M} m")
        told(name, keep, {"below": ~high, "over": high})
        for g in ROCKS:
            told(f"{name} over {HILL_M} m", keep, {g: high & (rock == g)})
        for g in ("sandstone", "granite, gneiss", "mudstone, siltstone, slate"):
            told(f"{name}, {g}, by slope", keep, {f"{lo} to {hi - 1} degrees": high & (rock == g) & (slope >= lo) & (slope < hi) for lo, hi in zip(SLOPES, SLOPES[1:], strict=False)})
            told(f"{name}, {g}, by water drained", keep, {f"{lo} to {hi} mm": high & (rock == g) & (water >= lo) & (water < hi) for lo, hi in ((0, 500), (500, 1000), (1000, 1500), (1500, 4000))})
        sheds = np.array([q["flow"] for q in keep]) >= water
        told(f"{name} over {HILL_M} m", keep, {"rock can carry the spare rain 140 m to a burn, so no bog can start there now": high & sheds, "rock cannot": high & ~sheds})
        deep = np.array([999 if q["deep"] is None else q["deep"] for q in keep], float)
        for what in ("thin iron pan", "wet over podzol", "tight or wet subsoil"):
            d = deep[high & (np.array([q["kind"] for q in keep]) == what) & (deep < 999)]
            if len(d) >= FEW:
                print(f"  depth to the {'tight layer' if name == 'pits' else 'pan'}, {what}: {len(d)}, quarters {np.percentile(d, [25, 50, 75]).round()} cm")


if __name__ == "__main__":
    main(*sys.argv[1:3])
