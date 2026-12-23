"""Which soils are gleyed, against what wold knows of the ground (gleyed.yaml).

uv run python experiments/gleyed_build.py STORE build"""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.store import fetch, load_manifest

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from c4_1_depth_class import soil_class  # noqa: E402

DATA = Path(__file__).parents[1] / "checks/data"


def sites(store: str, part: str) -> dict:
    """Class of each named profile, and the ground of its square kilometre. Peat is left out, as wold names it apart."""
    parts = {r["site_id"]: r["part"] for r in csv.DictReader(open(DATA / "wosis_gb_split.csv"))}
    rows = [r for r in csv.DictReader(open(DATA / "wosis_gb_profiles.csv")) if parts.get(r["site_id"]) == part]
    kind = np.array([soil_class(r) or "" for r in rows])
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform([float(r["longitude"]) for r in rows], [float(r["latitude"]) for r in rows])
    f, m = fetch([0, 0, 660_000, 1_230_000], "open", store).fields, load_manifest(store, "open")
    r, c = 1229 - (np.array(y) // 1000).astype(int), (np.array(x) // 1000).astype(int)
    ok = (kind != "") & (kind != "peat") & (r >= 0) & (r < 1230) & (c >= 0) & (c < 660)
    ok[ok] = np.isfinite(f["elevation"][r[ok], c[ok]])
    r, c = r[ok], c[ok]
    out = {k: np.asarray(f[k][r, c], float) for k in ("slope", "elevation", "gleyed_share", "texture_first", "clay_named", "superficial_class", "bedrock_class", "base_status")}
    pr, pet = f["pr"][r, c], f["pet"][r, c]
    winter = [0, 1, 2, 9, 10, 11]
    names = {k: m["fields"][k]["enum"] for k in ("texture_first", "superficial_class", "bedrock_class")}
    return out | {"gleyed": kind[ok] == "gleyed", "spare": (pr - pet).sum(-1), "winter": (pr - pet)[:, winter].sum(-1), "scotland": y_north(y, ok), "names": names}


def y_north(y, ok):
    return np.array(y)[ok] > 580_000


def main(store: str, part: str) -> None:
    s = sites(store, part)
    g = s["gleyed"]
    print(len(g), "sites,", int(g.sum()), "gleyed; north of 580 km", int(s["scotland"].sum()), "of which gleyed", int((g & s["scotland"]).sum()))
    known = np.isfinite(s["gleyed_share"])
    print("gleyed_share known at", int(known.sum()), "| gleyed where share is half or more", g[known & (s["gleyed_share"] >= 0.5)].mean().round(2), int((known & (s["gleyed_share"] >= 0.5)).sum()), "| less", g[known & (s["gleyed_share"] < 0.5)].mean().round(2))
    for k in ("texture_first", "superficial_class", "bedrock_class"):
        print(k)
        for v in np.unique(s[k][np.isfinite(s[k])]):
            q = s[k] == v
            if q.sum() >= 5:
                print(f"   {s['names'][k][int(v)]:30s}{q.sum():4d} gleyed {g[q].mean():.2f}")
    for k in ("slope", "elevation", "spare", "winter", "clay_named", "base_status"):
        e = np.unique(np.nanpercentile(s[k], [0, 25, 50, 75, 100]))
        print(f"{k:12s}", " ".join(f"{a:.3g}-{b:.3g}: {g[(s[k] >= a) & (s[k] <= b)].mean():.2f}" for a, b in zip(e[:-1], e[1:], strict=True)))


if __name__ == "__main__":
    main(*sys.argv[1:])
