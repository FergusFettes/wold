"""Heights over the stream per class and cell: OS Terrain 50 at 50 m against EA lidar at 10 m, where lidar is on disk.

uv run python experiments/height_terrain.py     (WOLD_RAW_PATH set)"""

import numpy as np

from wold import habitat
from wold.cut import habitats, plan_sources
from wold.grid import Grid
from wold.sources import Raw

raw = Raw.default(download=False)
boxes = {
    "fen edge (TL18-28)": (512000, 281000, 528000, 289000),
    "Humber (SE82)": (481000, 421000, 489000, 429000),
    "Kennet chalk (SU17)": (411000, 171000, 419000, 179000),
}
names = habitat.NAMES
for name, b in boxes.items():
    g = Grid("EPSG:27700", 1000, *b)
    _, plan = plan_sources(g, None, None)
    raw.reach = g

    # runoff stays at its fallback: it sets channel width, not height
    H = {t: habitats(raw, g, plan, "mosaic", t, water_mode="natural")[0] for t in ("os_terrain50", "ea_lidar")}
    a, l = H["os_terrain50"], H["ea_lidar"]  # noqa: E741
    print(f"\n{name}: {g.shape[0] * g.shape[1]} cells")
    for k in range(1, 6):
        fa, fl = a["site_fraction"][..., k], l["site_fraction"][..., k]
        m = 0.005 if k == 1 else 0.05
        on = (fa >= m) & (fl >= m)
        ha, hl = a["height_over_stream"][..., k][on], l["height_over_stream"][..., k][on]
        if not on.sum():
            continue
        d = hl - ha
        qd = np.quantile(d, [0.1, 0.5, 0.9])
        print(
            f"  {names[k]:13} n {on.sum():3d}  area 50m {fa.mean():.3f} 10m {fl.mean():.3f}  median height 50m {np.median(ha):5.2f} 10m {np.median(hl):5.2f}  10m less 50m: p10 {qd[0]:+.2f} median {qd[1]:+.2f} p90 {qd[2]:+.2f}"
        )
