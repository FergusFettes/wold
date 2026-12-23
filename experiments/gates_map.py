"""Where ways gather in Strathspey and the Cairngorms, January beside July, for a timid, a working and a bold wader.

uv run python experiments/gates_map.py work MONTH WADER          one of the six, to out/gates/<month>_<wader>.npz
uv run --with matplotlib python experiments/gates_map.py draw out/gates.png [WAITS.json]

People on foot, starts at the lowest dry spot of each 5 km square, 10 km of land counted around the map. The wading limits are all assumed.
Written before the runs. January closes much more of the Spey than July. Working wader: in July gate 1 stays near Newtonmore, in January it moves some km upstream
and pairs with no way at all go from about a third to a half. The detour for those who use the first gate is 1 to 3 km in July and twice that in January. Timid: gate 1
leaves the map by its west edge in January. Bold: the Spey opens nearly to the north edge in July, few pairs are cut off, and passes, not fords, lead. The two named passes
stay under 5 % of ways in all six.

What came. No pair is cut off in July for any wader, nor in January for the bold; 40 % are in January for the working and the timid alike. Gate 1 is not near Newtonmore: for the working wader it is the Gaick pass in July (1.1 km further) and the Dee above Braemar, on the
map's edge, in January (1.7 km). Gates move with the wading limit more than anything else, so none but one can be named: the way through Rothiemurchus by Loch an Eilein, near 290,807, is among the five in five maps of six. The Lairig Ghru takes 4 to 9.5 % of ways, over 5 % in
three. January for the bold and July for the working wader are the same map but for 2 cells: water half as deep again, and limits half as high again."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from gates_data import BOX, CLIMB, STEEP, ground, lowest  # noqa: E402

# Open OS files hold no pass summits. Positions as Wikipedia gives them, to about 200 m.
PASSES = [("Lairig Ghru", 297_300, 801_200), ("Lairig an Laoigh", 303_529, 800_399)]
MARGIN, RES = 10_000, 50
MONTHS = {"January": 0, "July": 6}
WADERS = {"timid": (0.4, 0.3), "working": (0.6, 0.5), "bold": (0.9, 1.0)}  # m deep, and m deep times m/s
BIG = (BOX[0] - MARGIN, BOX[1] - MARGIN, BOX[2] + MARGIN, BOX[3] + MARGIN)
where = lambda rc: np.c_[BIG[0] + (rc[:, 1] + 0.5) * RES, BIG[3] - (rc[:, 0] + 0.5) * RES]  # noqa: E731


def work(month, wader):
    from wold import gates
    from wold.sources import Raw

    cost, z = ground(Raw.default(download=False), BIG, RES, MONTHS[month], wade=WADERS[wader])
    p = lowest(cost, z, RES)
    walk = dict(z=z, climb=CLIMB, steep=STEEP, directions=32)
    t = gates.traffic(cost, RES, p, **walk)
    y, x = BIG[3] - (np.arange(z.shape[0]) + 0.5) * RES, BIG[0] + (np.arange(z.shape[1]) + 0.5) * RES
    inside = ((y > BOX[1]) & (y < BOX[3]))[:, None] & ((x > BOX[0]) & (x < BOX[2]))
    g = gates.gates(cost, RES, p, top=6, seen=t, within=inside, look=40, **walk)
    far = np.array([gates.spread(cost, RES, i, np.nan_to_num(z), gates.gait(CLIMB, STEEP, 32), np.empty(0, np.int64))[0][p] for i in p])
    Path("out/gates").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"out/gates/{month}_{wader}.npz", t=t, z=z, shut=~np.isfinite(cost), cut=1 - np.isfinite(far).mean(), kind=[k.kind for k in g], point=[k.point for k in g],
                        share=[k.share for k in g], detour=[k.detour for k in g], lost=[k.lost for k in g], stretch=np.concatenate([np.c_[np.full(len(k.stretch), i), k.stretch] for i, k in enumerate(g)]))
    print(month, wader, f"pairs with no way {1 - np.isfinite(far).mean():.0%}")
    for i, k in enumerate(g):
        e, n = where(np.array([k.point]))[0]
        print(f"  {i + 1} {k.kind} {e:.0f} {n:.0f}: {k.share:.0%} of ways, {k.detour:.0f} m further for those, cuts off {k.lost:.1%}")


def draw(path, waits=None):
    """waits: a file of {month: {wader: a line on how long one waits at the great river}}"""
    told = json.loads(Path(waits).read_text()) if waits else {}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import (
        LightSource,
        LinearSegmentedColormap,
        ListedColormap,
        LogNorm,
    )
    from scipy.ndimage import maximum_filter

    ink, soft, paper, orange = "#0b0b0b", "#52514e", "#fcfcfb", "#eb6834"
    blue = LinearSegmentedColormap.from_list("b", ["#9ec5f4", "#256abf", "#0d366b"])
    m = MARGIN // RES
    core, ext = (slice(m, -m), slice(m, -m)), [v / 1000 for v in (BOX[0], BOX[2], BOX[1], BOX[3])]
    fig, axes = plt.subplots(2, 3, figsize=(16, 12.8), dpi=130, facecolor=paper, sharex=True, sharey=True, layout="constrained")
    for row, month in zip(axes, MONTHS, strict=True):
        for ax, (wader, (deep, push)) in zip(row, WADERS.items(), strict=True):
            d = np.load(f"out/gates/{month}_{wader}.npz")
            t = d["t"]
            ax.imshow(LightSource(315, 45).hillshade(d["z"], vert_exag=2, dx=RES, dy=RES)[core], cmap="gray", vmin=-0.6, vmax=1.15, extent=ext, interpolation="bilinear")
            ax.imshow(np.where(d["shut"][core], 1.0, np.nan), cmap=ListedColormap(["#52514e"]), extent=ext, interpolation="nearest")
            im = ax.imshow(np.where(t[core] > 0.004, maximum_filter(t, 2)[core], np.nan), cmap=blue, norm=LogNorm(0.004, 0.4), extent=ext, interpolation="nearest")
            line, at = where(d["stretch"][:, 1:]) / 1000, where(d["point"]) / 1000
            for k, (x, y) in enumerate(at):  # a gate whose middle lies off the map is marked where it comes onto it
                if not (ext[0] < x < ext[1] and ext[2] < y < ext[3]):
                    s = line[d["stretch"][:, 0] == k]
                    s = s[(s[:, 0] > ext[0] + 0.7) & (s[:, 0] < ext[1] - 0.7) & (s[:, 1] > ext[2] + 0.7) & (s[:, 1] < ext[3] - 0.7)]
                    at[k] = s[np.hypot(*(s - (x, y)).T).argmin()]
            ax.scatter(*line.T, s=6, marker="s", c=orange, linewidths=0, zorder=4)
            ax.scatter(*at.T, s=130, c=orange, edgecolors=paper, linewidths=1.6, zorder=5, clip_on=False)
            for k, (x, y) in enumerate(at):
                ax.annotate(str(k + 1), (x, y), ha="center", va="center", fontsize=8, color=ink, weight="bold", zorder=6)
            for name, x, y in PASSES:
                c, r = int((x - BIG[0]) // RES), int((BIG[3] - y) // RES)
                ax.plot(x / 1000, y / 1000, "^", ms=6, mfc=paper, mec=ink, mew=1.1, zorder=7)
                ax.annotate(f"{name} {t[r - 4:r + 5, c - 4:c + 5].max():.1%}", (x / 1000, y / 1000), xytext=(0, 8 if "Ghru" in name else -15), textcoords="offset points", ha="center", fontsize=7.5, color=ink,
                            bbox={"fc": paper, "ec": "none", "alpha": 0.8, "pad": 1}, zorder=7)
            ax.set_xlim(ext[:2])
            ax.set_ylim(ext[2:])
            ax.tick_params(colors=soft, labelsize=8)
            wait = told.get(month, {}).get(wader, "").strip().replace(", middle day", ",\nmiddle day")
            ax.set_title(f"{month}, {wader} wader (to {deep} m, {push} m²/s)", loc="left", fontsize=10.5, color=ink, pad=54 if wait else 30)
            ax.text(0, 1.01, f"gate 1: {d['share'][0]:.0%} of ways, {d['detour'][0] / 1000:.1f} km further if shut\nat mean flow no way for {float(d['cut']):.0%} of pairs" + (f"\n{wait}" if wait else ""), transform=ax.transAxes, va="bottom", fontsize=8.5, color=soft)
    bar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="share of all ways that pass")
    bar.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}" if v >= 0.01 else f"{v:.1%}")
    bar.ax.yaxis.set_minor_formatter("")
    fig.suptitle("Where ways on foot gather, Strathspey and the Cairngorms", x=0.01, ha="left", fontsize=15, color=ink)
    fig.supxlabel("Orange: the six gates that cost most when shut, 1 first, each along the stretch on which it can be shut (its number moved inward if its middle is off the map).\nDark grey: water too deep or fast for that wader at the month's mean flow, or open water; most rivers open on low days, see the wait. Triangles: named passes, with their share of ways.\n"
                  "Cheapest walks between the lowest dry spots of 5 km squares, to 10 km outside the map; climb, steepness, peat and wading counted. All wading limits are assumed. No bridges or boats. Axes: km on the national grid.\n"
                  "Contains OS data © Crown copyright 2026. Contains British Geological Survey materials © UKRI. HadUK-Grid © Met Office.", fontsize=8, color=soft, x=0.01, ha="left")
    fig.savefig(path)


if __name__ == "__main__":
    {"work": work, "draw": draw}[sys.argv[1]](*sys.argv[2:])
