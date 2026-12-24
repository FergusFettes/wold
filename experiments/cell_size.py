"""The same ground cut into cells of 50 m, 100 m, 250 m and 1 km: how much water the year moves, and how wet the floodplain is (cell_size.yaml).

uv run python experiments/cell_size.py FOLDER [NAMES SIZES]     FOLDER holds NAME-1000m, NAME-50m and so on; names and sizes with commas between, 1000 first. At most 8 km a side"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold.engine import Engine
from wold.engine.site import read_cells
from wold.store import fetch, load_manifest


def main(folder: str, names: str = "humber,lake_district", sizes: str = "1000,250,100") -> None:
    for name in names.split(","):
        whole = {}
        for res in map(int, sizes.split(",")):
            store = Path(folder) / f"{name}-{res}m"
            m = load_manifest(store, "open")
            b = m["bounds"]
            x0, y0 = (-(-v // 1000) * 1000 for v in b[:2])
            box = [x0, y0, min(x0 + 8000, b[2] // 1000 * 1000), min(y0 + 8000, b[3] // 1000 * 1000)]
            f = fetch(box, "open", store).fields
            share = f["site_fraction[class]"]
            soil = [not c["treeless"] for c in m["classes"]]
            r, c = np.nonzero((share[..., soil].sum(-1) > 0) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["pet"].sum(-1)))
            p, g = read_cells(store, box, r, c)
            land = share[r, c][:, soil].sum(-1)
            for how, q in {"width of the square": p, "width of the cell": replace(p, plain_m=None)}.items():
                if res == 1000 and how == "width of the cell":
                    continue
                e = Engine(q, ["simple"], ["limited"], ["off"], cover="grass", bog=False, steps={"simple": 4}, level="mean")
                k = {v: g[v][None].astype(float) for v in ("tas", "pr", "pet")}
                for _ in range(8):
                    e.year(k)
                books = e.books.copy()
                y = e.year(k)
                flow = dict(zip(("rain", "intercepted", "evaporated", "stream"), ((e.books - books)[0] * land[:, None]).sum(0) / land.sum(), strict=False))
                h = p.habitats.index("floodplain")
                w = p.area[:, h] * land
                deep = (np.where(w[:, None] > 0, np.nan_to_num(y["water_depth"][0, :, h]), 0) * w[:, None]).sum(0) / w.sum()
                line = [flow["rain"], flow["evaporated"], flow["stream"], deep[5:8].mean(), deep[[11, 0, 1]].mean()]
                whole["base"] = whole.get("base", line)
                print(f"{name:14s} {res:5d} m, {how:20s} {len(r):6,d} cells, floodplain {w.sum() / land.sum():.0%}: rain {line[0]:.0f}, evaporated {line[1]:.0f}, to streams {line[2]:.0f} mm ({line[2] / whole['base'][2] - 1:+.1%}); floodplain water {line[3]:.2f} m down in summer, {line[4]:.2f} in winter")


if __name__ == "__main__":
    main(*sys.argv[1:])
