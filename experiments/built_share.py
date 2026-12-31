"""How much of each gauge's basin is buildings, from a map we may keep, and which gauges lie below towns by it (experiments/without_towns.yaml, `a list to keep`). No flow.

uv run python experiments/built_share.py roofs     # buildings by 1 km square, from OS VectorMap District (OGL v3). WOLD_RAW_PATH set
uv run python experiments/built_share.py list      # the cut, set on the build gauges against the archive's share, and checks/data/below_towns.csv. WOLD_GB_STORE set"""

import csv
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "checks"), str(Path(__file__).parent)]
import engine_rivers as er  # noqa: E402

ROOFS, LIST = ROOT / "out/dutch/without_towns/roofs.npy", ROOT / "checks/data/below_towns.csv"
SHAPE, DRY_MM = (1230, 660), 800.0


def tile(job) -> np.ndarray:
    """Buildings' area, m2, in each 1 km square of Britain, north first, each building in the square of its middle."""
    import pyogrio
    import shapely

    path, name = job
    out = np.zeros(SHAPE)
    _, _, shapes, _ = pyogrio.raw.read(f"/vsizip/{path}/{name}", columns=[])
    g = shapely.from_wkb(shapes)
    x, y = shapely.get_coordinates(shapely.centroid(g)).T
    np.add.at(out, ((SHAPE[0] - 1 - y // 1000).astype(int), (x // 1000).astype(int)), shapely.area(g))
    return out


def roofs() -> None:
    from wold.sources import Raw
    from wold.sources.ground import VMD

    path = Raw.default(download=False).get("os_vmd", VMD)
    with zipfile.ZipFile(path) as z:
        jobs = sorted(((i.file_size, i.filename) for i in z.infolist() if i.filename.endswith("_Building.shp")), reverse=True)
    with ProcessPoolExecutor(4) as ex:
        out = sum(ex.map(tile, [(path, n) for _, n in jobs]))
    ROOFS.parent.mkdir(parents=True, exist_ok=True)
    np.save(ROOFS, out.astype("f4"))
    print(f"{len(jobs)} tiles, {out.sum() / 1e6:.0f} km2 of buildings; most in a square {out.max() / 1e6:.2f}")


def basins() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Gauges of build and test, buildings' share of the basin, and its rain, mm a year."""
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    d, f = np.load(er.BASINS), fetch(BRITAIN, "open", er.STORE).fields
    at, km2 = er.squares(d, f), d["km2"].astype(float)
    roof, pr = np.where(at >= 0, np.load(ROOFS).ravel()[at] / 1e6, 0), d["pr"].astype(float).sum(1)
    ok = np.isfinite(pr)
    return [str(int(i)) for i in d["id"]], km2 @ roof / (km2 @ (at >= 0)), km2[:, ok] @ pr[ok] / km2[:, ok].sum(1)


def set_cut(roof, town, line=0.10) -> tuple[float, int]:
    """The cut on buildings that sorts gauges most like the archive's share at `line`, the middle one if many do, and how many it sorts otherwise."""
    v = np.sort(roof)
    cuts = (v[1:] + v[:-1]) / 2
    wrong = np.array([((roof >= c) != (town >= line)).sum() for c in cuts])
    best = np.flatnonzero(wrong == wrong.min())
    return float(cuts[best[len(best) // 2]]), int(wrong.min())


def table() -> None:
    from one_table import NOTES

    ids, roof, rain = basins()
    notes = json.loads(NOTES.read_text())
    town = np.array([np.nan if (v := notes.get(i, {}).get("lcm2015-built-up-areas")) is None else float(v) for i in ids])
    on = np.isfinite(town)
    rank = lambda v: v.argsort().argsort()  # noqa: E731
    print(f"{on.sum()} build gauges with both shares; likeness of rank {np.corrcoef(rank(roof[on]), rank(town[on]))[0, 1]:.2f}; roofs over built-up, summed {roof[on].sum() / town[on].sum():.2f}")
    for line in (0.05, 0.10, 0.20):
        c, wrong = set_cut(roof[on], town[on], line)
        print(f"  for {line:.0%} built up: buildings {c:.4f}, {wrong} sorted otherwise ({((roof[on] >= c) & (town[on] < line)).sum()} of them only by roofs)")
    cut = round(set_cut(roof[on], town[on])[0], 3)
    part = {r["id"]: r["part"] for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open())}
    with LIST.open("w") as f:
        f.write("part,id,below_towns,dry\n")
        f.writelines(f"{part[i]},{i},{int(b >= cut)},{int(r < DRY_MM)}\n" for i, b, r in sorted(zip(ids, roof, rain, strict=True), key=lambda v: (part[v[0]], int(v[0]))))
    build = np.array([part[i] == "build" for i in ids])
    print(f"cut {cut}: below towns {(build & (roof >= cut)).sum()} of {build.sum()} build gauges, {(~build & (roof >= cut)).sum()} of {(~build).sum()} test; dry without towns {(build & (roof < cut) & (rain < DRY_MM)).sum()} and {(~build & (roof < cut) & (rain < DRY_MM)).sum()}")


if __name__ == "__main__":
    {"roofs": roofs, "list": table}[sys.argv[1]]()
