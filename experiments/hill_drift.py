"""How many tight hill soils on rock with no drift mapped lie on drift by the makers' own words (hill_held.yaml).

uv run python experiments/hill_drift.py STORE LANDIS_FOLDER      building pits and borings, England and Wales; seconds"""

import re
import sys
from pathlib import Path

import numpy as np
from hill_held import HILL_M, kind
from pits_gley import table

from wold.history.guard import BRITAIN, before
from wold.store import fetch

WORDS = (("drift", r"drift|till|head\b"), ("river mud, peat", r"alluvium|peat|colluvium"), ("rock or its own waste", r"sandstone|siltstone|mudstone|shale|slate|crystalline|lithoskeletal|granite|igneous|clay|sand|limestone|rock|gravel"))


def under(says: str) -> str:
    return next((name for name, v in WORDS if re.search(v, says)), "not told")


def main(store: str, folder: str) -> None:
    f, old, folder = fetch(BRITAIN, "open", store).fields, before(store), Path(folder)
    bare = (np.nan_to_num(old["superficial_class"]) == 0) & (f["elevation"] >= HILL_M) & np.isfinite(f["pr"]).all(-1)
    says = {str(q["SERIESNAME"]).upper(): str(q["MODDEFN"] or "").lower() for q in table(folder / "SOILSERIES.all.jsonl")}
    for name, file, key in (("pits", "NSIsite", "SERIESNAME"), ("borings", "AUGERsite", "SERIES_NAME")):
        rows = []
        for q in table(folder / f"{file}.build.jsonl"):
            what = kind(str(q["SUBGROUP"]))
            if what and q["EASTING"] and str(q["SLOPE"] or "").isdigit():
                r, c = 1229 - int(q["NORTHING"] // 1000), int(q["EASTING"] // 1000)
                if 0 <= c < bare.shape[1] and bare[r, c]:
                    rows.append((what, under(says.get(str(q[key]).upper(), "")), int(q["SLOPE"])))
        what, lies, slope = (np.array(v) for v in zip(*rows, strict=True))
        print(f"{name}: {len(rows)} over {HILL_M} m where no drift is mapped")
        for k in ("tight or wet subsoil", "thin iron pan", "wet over podzol", "free"):
            on = what == k
            print(f"  {k}, {on.sum()}: " + ", ".join(f"{v} {np.mean(lies[on] == v):.2f}" for v in ("drift", "rock or its own waste", "river mud, peat", "not told")))
        known, held = lies != "not told", (what != "free") & (what != "peat")
        for v in ("drift", "rock or its own waste"):
            on = lies == v
            print(f"  of those on {v}, {on.sum()}: held {held[on].mean():.2f}; under 11 degrees {held[on & (slope < 11)].mean():.2f}, over {held[on & (slope >= 11)].mean():.2f}")
        print(f"  kind told for {known.mean():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
