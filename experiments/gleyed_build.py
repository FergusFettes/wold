"""Which soils are gleyed, against what wold knows of the ground (gleyed.yaml).

uv run python experiments/gleyed_build.py STORE build"""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import hutton_soils250k
from wold.store import fetch, load_manifest

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from c4_1_depth_class import soil_class  # noqa: E402

HALF = 0.5  # prior: gleyed where most of the map unit is
DATA = Path(__file__).parents[1] / "checks/data"


def sites(store: str, part: str) -> dict:
    """Class of each named profile, and the ground of its square kilometre. Peat is left out, as wold names it apart."""
    parts = {r["site_id"]: r["part"] for r in csv.DictReader(open(DATA / "wosis_gb_split.csv"))}
    spade = Path("data/raw/wosis_spade/wosis_gb_profiles.csv")  # CC BY-NC, not in git
    rows = [r for f in (DATA / "wosis_gb_profiles.csv", spade) for r in csv.DictReader(open(f)) if parts.get(r["site_id"]) == part]
    kind = np.array([soil_class(r) or "" for r in rows])
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform([float(r["longitude"]) for r in rows], [float(r["latitude"]) for r in rows])
    f, m = fetch([0, 0, 660_000, 1_230_000], "open", store).fields, load_manifest(store, "open")
    r, c = 1229 - (np.array(y) // 1000).astype(int), (np.array(x) // 1000).astype(int)
    ok = (kind != "") & (kind != "peat") & (r >= 0) & (r < 1230) & (c >= 0) & (c < 660)
    ok[ok] = np.isfinite(f["elevation"][r[ok], c[ok]])
    r, c = r[ok], c[ok]
    grid = Grid("EPSG:27700", 1000, 0, 520_000, 470_000, 1_230_000)  # Scotland, and a strip of England where it is empty
    share = np.full(len(r), np.nan)
    north = (r < 710) & (c < 470)
    share[north] = hutton_soils250k(Raw.default(download=False), grid)["gleyed_share"][r[north], c[north]]
    out = {k: np.asarray(f[k][r, c], float) for k in ("slope", "elevation", "texture_first", "clay_named", "superficial_class", "bedrock_class", "base_status")}
    pr, pet = f["pr"][r, c], f["pet"][r, c]
    winter = [0, 1, 2, 9, 10, 11]
    names = {k: m["fields"][k]["enum"] for k in ("texture_first", "superficial_class", "bedrock_class")}
    return out | {"share": share, "gleyed": kind[ok] == "gleyed", "spare": (pr - pet).sum(-1), "winter": (pr - pet)[:, winter].sum(-1), "scotland": np.array(y)[ok] > 580_000, "names": names}


def rules(s: dict) -> dict[str, np.ndarray]:
    """Gleyed or not, by each rule. Heavy: clay or clay loam named first. Lime: chalk or limestone with nothing mapped on it. Cover: till or river mud."""
    name = {k: np.array([s["names"][k][int(np.nan_to_num(v))] for v in s[k]]) for k in s["names"]}
    heavy, bare = np.isin(name["texture_first"], ("clay", "clay_loam")), name["superficial_class"] == "none_mapped"
    lime = np.isin(name["bedrock_class"], ("chalk", "limestone")) & bare
    cover = np.isin(name["superficial_class"], ("till", "alluvium"))
    a, b, mapped = heavy & ~lime, (heavy | cover) & ~lime, np.isfinite(s["share"])
    out = {"heavy, not bare lime": a, "heavy or cover, not bare lime": b}
    return out | {f"{k}; Scotland by its map": np.where(mapped, s["share"] >= HALF, v) for k, v in out.items()}


def score(g: np.ndarray, said: np.ndarray) -> str:
    return f"finds {said[g].mean():.2f} of {g.sum()} gleyed, leaves alone {(~said[~g]).mean():.2f} of {(~g).sum()} others, right when it says so {g[said].mean() if said.any() else np.nan:.2f}"


def main(store: str, part: str) -> None:
    s = sites(store, part)
    g = s["gleyed"]
    for k, said in rules(s).items():
        print(f"{k:55s}", score(g, said))
    for k, q in {"Scotland, by its map": np.isfinite(s["share"]), "elsewhere": ~np.isfinite(s["share"])}.items():
        if q.any():
            print(f"   {k}: {q.sum()} sites;", *(f"{n}: {score(g[q], v[q])}\n      " for n, v in rules(s).items() if g[q].any()))
    if part != "build":
        return
    print(len(g), "sites,", int(g.sum()), "gleyed; north of 580 km", int(s["scotland"].sum()), "of which gleyed", int((g & s["scotland"]).sum()))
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
