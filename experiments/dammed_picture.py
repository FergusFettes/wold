"""One picture of the lakes that dams changed: each as it was before its dam, on the reservoir of today (dammed_lakes.yaml).

uv run --with matplotlib python experiments/dammed_picture.py STORE OUT.png     a minute; WOLD_RAW_PATH set. STORE is a national store, for the coast"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from wold.grid import Grid  # noqa: E402
from wold.sources import Raw  # noqa: E402
from wold.sources.ground import DAMMED, LAKE_BOX_M, LAKE_NEAR_M, VMD, _dammed, _lake_before, _vmd_of  # noqa: E402
from wold.store import fetch  # noqa: E402

RIVER_M = 30.0  # water under twice this wide is taken for a river
INK, SOFT, FAINT, NOW, THEN = "#191919", "#666666", "#e9e7e2", "#a9cdf5", "#14508f"
PAIRS = {"Loch Loyne, east": "Loch Loyne", "Loch Loyne, west": "Loch Loyne", "Loch Mullardoch": "Mullardoch, Lungard", "Loch Lungard": "Mullardoch, Lungard",
         "Loch an Daimh": "an Daimh, Giorra", "Loch Giorra": "an Daimh, Giorra"}  # fmt: skip


def today(vmd: Path, x: float, y: float):
    """The whole water that lies at a point on today's map, joined over the edges of its squares."""
    r = LAKE_BOX_M
    water = np.asarray(_vmd_of(vmd, Grid("EPSG:27700", 1000.0, *(1000 * round(c / 1000) for c in (x - r, y - r, x + r, y + r))), "SurfaceWater_Area").geometry.values)
    tree = shapely.STRtree(water)
    near = tree.query(shapely.Point(x, y), predicate="dwithin", distance=LAKE_NEAR_M)
    mine, new = set(), {int(near[np.argmax(shapely.area(water[near]))])}
    while new:
        mine |= new
        new = set(tree.query(water[list(new)], predicate="intersects")[1].tolist()) - mine
    return shapely.union_all(water[sorted(mine)])


def fill(ax, shape, colour, z):
    for p in shapely.get_parts(shape):
        codes = [shapely.get_coordinates(ring) for ring in (p.exterior, *p.interiors)]
        path = matplotlib.path.Path.make_compound_path(*[matplotlib.path.Path(c, closed=True) for c in codes])
        ax.add_patch(matplotlib.patches.PathPatch(path, facecolor=colour, edgecolor="none", zorder=z))


def main(store: str, out: str) -> None:
    vmd, lakes = Raw.default(download=False).get("os_vmd", VMD), {}
    for name, v in _dammed().items():
        shape, code = _lake_before(vmd, name)
        q = lakes.setdefault(PAIRS.get(name, name), {"then": [], "code": code, "at": v["at"], "now": today(vmd, *v["at"])})
        q["then"].append(shape)
        q["now"] = shapely.union_all([q["now"], today(vmd, *v["at"])])
    for q in lakes.values():
        q["then"] = shapely.union_all(q["then"])
        still = [p for p in shapely.get_parts(q["now"].buffer(-RIVER_M).buffer(RIVER_M)) if p.intersects(q["then"].buffer(-RIVER_M))]
        q["now"] = shapely.union_all([*still, q["then"]]) if q["code"] == 2 else q["then"]  # without the rivers and the lochs they join
        q["km2"] = q["then"].area / 1e6, q["now"].area / 1e6
    order = sorted(lakes, key=lambda k: -lakes[k]["km2"][1] / lakes[k]["km2"][0])
    was, now = (sum(q["km2"][i] for q in lakes.values()) for i in (0, 1))
    print(f"{len(lakes)} reservoirs, {was:.0f} km2 before, {now:.0f} today")
    for k in order:
        print(f"  {k:26} {lakes[k]['km2'][0]:6.2f} {lakes[k]['km2'][1]:6.2f} {DAMMED[lakes[k]['code']]}")

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "text.color": INK})
    fig = plt.figure(figsize=(17, 11.6), dpi=150, facecolor="white")
    fig.text(0.02, 0.965, "The lakes that dams changed: before the dam, and today", fontsize=23, weight="bold", va="center")
    fig.text(0.02, 0.932, f"{was:.0f} km² of lake then, {now:.0f} km² of reservoir now. The last map of the ground had dry land in nearly all of it; the new one has the dark lakes.", fontsize=13.5, color=SOFT, va="center")
    fig.legend(handles=[Patch(color=THEN, label="Lake before its dam"), Patch(color=NOW, label="Land the reservoir has covered since")], loc="upper left", bbox_to_anchor=(0.015, 0.917), ncol=1, frameon=False, fontsize=13)

    b = (120_000, 480_000, 420_000, 980_000)
    land = np.nan_to_num(fetch(b, "open", store, groups=("static",)).fields["land_fraction"]) >= 0.5
    ax = fig.add_axes((0.01, 0.07, 0.245, 0.77), anchor="N")
    ax.imshow(np.where(land, 1.0, np.nan), extent=(b[0], b[2], b[1], b[3]), cmap=matplotlib.colors.ListedColormap([FAINT]), interpolation="nearest")
    ax.set_axis_off()
    placed = []
    for i, k in enumerate(order, 1):
        fill(ax, lakes[k]["now"], THEN, 3)
        c = np.array(shapely.get_coordinates(lakes[k]["now"].centroid)[0])
        spots = [c + np.array([np.cos(a), np.sin(a)]) * d for d in (11_000, 16_000, 22_000, 29_000, 37_000) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        others = [np.array(shapely.get_coordinates(q["now"].centroid)[0]) for q in lakes.values()]
        spot = next((s for s in spots if all(np.hypot(*(s - p)) > 14_500 for p in placed) and all(np.hypot(*(s - o)) > 8500 for o in others)), spots[0])
        placed.append(spot)
        ax.plot(*zip(c, spot, strict=True), color=SOFT, lw=0.7, zorder=2)
        ax.text(*spot, str(i), fontsize=10.5, ha="center", va="center", zorder=5, bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"})

    cols, rows = 6, 4
    left, bottom, width, height = 0.265, 0.06, 0.725, 0.855
    for i, k in enumerate(order):
        r, c = divmod(i, cols)
        ax = fig.add_axes((left + c * width / cols, bottom + (rows - 1 - r) * height / rows, width / cols * 0.92, height / rows * 0.74))
        q = lakes[k]
        fill(ax, q["now"], NOW, 1)
        fill(ax, q["then"], THEN, 2)
        x0, y0, x1, y1 = shapely.union_all([q["now"], q["then"]]).bounds
        half = max((x1 - x0) / 2, (y1 - y0) / 2 * 1.02) * 1.06
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.set(xlim=(mx - half, mx + half), ylim=(my - half * 1.02, my + half * 1.02), aspect="equal")
        ax.set_axis_off()
        bar = max(v for v in (1, 2, 5, 10) if v * 1000 <= 0.8 * half) if half > 1250 else 0.5
        low = my - half * 1.0
        right = mx + half if not q["now"].intersects(shapely.box(mx + half - bar * 1000, low, mx + half, low + half * 0.15)) else mx - half + bar * 1000
        ax.plot([right - bar * 1000, right], [low, low], color=INK, lw=1.6, solid_capstyle="butt", clip_on=False)
        ax.text(right - bar * 500, low + half * 0.045, f"{bar:g} km", ha="center", va="bottom", fontsize=9, color=SOFT)
        star = {1: "*", 3: "†"}.get(q["code"], "")
        ax.set_title(f"{i + 1}  {k.removeprefix('Loch ')}{star}", fontsize=12.5, weight="bold", loc="left", pad=19)
        ax.text(0, 1.03, f"{q['km2'][0]:.1f} to {q['km2'][1]:.1f} km²", transform=ax.transAxes, fontsize=11, color=SOFT, va="bottom")
    fig.text(0.02, 0.022, "Sorted by how much each grew. Each picture has its own scale. Sizes before the dam: Murray and Pullar's survey, 1902 to 1904, and for Haweswater one of 1894, good to about a quarter. The survey gives the size only: the shore is\n"
             "a guess, drawn in from today's.  * Held nine tenths of today's reservoir, so drawn as today.  † Thirlmere's size before its dam was not found, so drawn as today.  Today's water: contains OS data © Crown copyright and database right 2026.", fontsize=9.5, color=SOFT, va="center", linespacing=1.5)  # fmt: skip
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
