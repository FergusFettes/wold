"""Figures of the methods report. The numbers drawn stand in the report's tables or come from the files that Appendix D names; each figure's numbers are written beside it as CSV.

uv run --with matplotlib python scripts/figures.py OUT_FOLDER_OF_WOLD     (OUT holds peat-nation-68f4a91, gb-68f4a91 and rivers; a minute.
Names of figures after the folder draw those alone. The coast and the valley read raw maps: WOLD_RAW_PATH)"""

import csv
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import wold
from wold import habitat
from wold.cut import Box, Rules, _pixel_grid, _pixels, plan_sources
from wold.grid import Grid
from wold.history.coast import coast as coasts
from wold.rivers import Network
from wold.sources import Raw

ROOT = Path(__file__).parents[1]
STORE, LINES = "gb-68f4a91/natural", "rivers/britain-recorded-3f8ee24f.npz"
BRITAIN = (0, 0, 660_000, 1_230_000)
BLUES = ["#ecebe6", "#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]
TO = ROOT / "paper/figures"
INK, SOFT, GRID, BLUE, ORANGE = "#1f1f1d", "#6b6a65", "#e4e3de", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight"})


def keep(fig, name: str, head: list[str], rows: list) -> None:
    TO.mkdir(exist_ok=True)
    fig.savefig(TO / f"{name}.png", metadata={"Software": None})
    plt.close(fig)
    with (TO / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([head, *rows])


def scores() -> None:
    """Checks whose score, mark and simplest rule are one number each, of the same unit."""
    rows = {k: r for k, r in yaml.safe_load((ROOT / "checks/freeze.yaml").read_text()).items()}
    first = lambda v: None if v is None else float(re.search(r"[\d.]+", str(v)).group())  # noqa: E731
    shares = {"1.1": "Height of low ground within 1 m", "3.1": "Yearly flow within a factor of 2", "3.13": "Rivers in the right place", "3.3": "River width within 1.5", "3.4": "Summer depth within 1.5", "4.5a": "Rooting depth within 1.5", "2.4": "Wells in the right class of depth", "2.2": "Mapped peat found"}
    errors = {"3.2": "Winter over summer flow", "2.5": "Depth of peat", "1.2": "Slope of low ground", "3.7": "Days over the bank", "5.4": "Gusts on low ground, worst"}
    out = []
    for ks, unit in ((shares, "share"), (errors, "times out")):
        for k, name in ks.items():
            r = rows[k]
            score, mark, plain = first(re.sub("^finds ", "", r["score"])), {"3.7": 1.186, "2.4": 75}.get(k) or first(r["mark"]), first(r["simplest"])
            if k == "5.4":  # told as per cent out
                score, mark, plain = (round(1 + v / 100, 3) for v in (score, mark, plain))
            out.append([k, name, unit, score, mark, plain, r["verdict"]])
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.9), height_ratios=[8, 5], layout="constrained")
    for ax, unit, title in zip(axes, ("share", "times out"), ("Share of places correct, %: higher is better", "Typical error, times too high or too low: lower is better"), strict=True):
        part = [r for r in out if r[2] == unit][::-1]
        for y, (_, _, _, score, mark, plain, verdict) in enumerate(part):
            if plain is not None:
                ax.plot([plain, score], [y, y], color=GRID, lw=2, zorder=1)
                ax.plot(plain, y, "o", ms=8, mfc="white", mec=SOFT, mew=1.6, zorder=2)
            ax.plot([mark, mark], [y - 0.32, y + 0.32], color=INK, lw=2, zorder=2)
            ax.plot(score, y, "o" if verdict == "pass" else "X", ms=9, color=BLUE if verdict == "pass" else ORANGE, mec="white", mew=1, zorder=3)
        ax.set_yticks(range(len(part)), [r[1] for r in part])
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(part) - 0.4)
    axes[0].set_xlim(0, 102)
    axes[1].set_xlim(1, 2.05)
    keys = [plt.Line2D([], [], ls="", marker="o", ms=9, color=BLUE, mec="white", label="wold, passes"), plt.Line2D([], [], ls="", marker="X", ms=9, color=ORANGE, mec="white", label="wold, fails"),
            plt.Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=SOFT, mew=1.6, label="simplest rule"), plt.Line2D([], [], ls="", marker="|", ms=12, mew=2, color=INK, label="pass mark")]
    fig.legend(handles=keys, loc="outside lower center", ncols=4, frameon=False)
    keep(fig, "scores", ["check", "what", "unit", "score", "mark", "simplest rule", "verdict"], out)


def dropped() -> None:
    names = {"no-table": "the water table", "average-year": "year-to-year weather", "no-peat": "grown peat", "floodplain-drains": "water held in floodplains", "todays-climate": "the climate of the time", "no-rivers": "limit on river supply", "steps-1": "three of four steps a month", "no-sea": "sea holding up rivers", "steps-2": "two of four steps a month"}
    r = yaml.safe_load((ROOT / "experiments/water_drops.yaml").read_text())["result"]
    rows = sorted(([n, r[k][6], round(100 * (1 - r[k][0]))] for k, n in names.items()), key=lambda v: v[1])
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True, layout="constrained")
    for ax, i, color, title in ((axes[0], 1, BLUE, "Ground that changes without it, %"), (axes[1], 2, SOFT, "Time saved without it, %")):
        v = [max(x[i], 0) for x in rows]
        ax.barh(range(len(rows)), v, height=0.62, color=color)
        for y, x in enumerate(v):
            ax.text(x + 1, y, f"{x:.0f}" if x >= 10 or x == 0 else f"{x:.1f}" if i == 1 else f"{x:.0f}", va="center", color=INK, fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlim(0, 75)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [x[0] for x in rows])
    keep(fig, "parts-dropped", ["left out", "ground moved, %", "time saved, %"], rows)


def bogs(out: Path) -> None:
    """Bog at three dates by the usual rules, from the national run."""
    z = np.load(out / "peat-nation-68f4a91/nation-washes-3.0-lakes.npz")
    at, age, bog = z["at"], z["age"], z["bog"][:, 0]
    shape = at.max(0) + 1
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 4.6), layout="constrained")
    rows = []
    ramp = matplotlib.colors.ListedColormap(["#ecebe6", "#b7d3f6", "#6da7ec", "#2a78d6", "#104281"])
    steps = [0, 0.1, 0.5, 1, 2, 20]
    for ax, when in zip(axes, (9000, 6000, 0), strict=True):
        v = bog[np.flatnonzero(age == when)[0]] / 100  # kept in cm
        m = np.full(shape, np.nan)
        m[tuple(at.T)] = v
        im = ax.imshow(m, cmap=ramp, norm=matplotlib.colors.BoundaryNorm(steps, 5), interpolation="nearest")
        share = 100 * (v >= 0.1).mean()
        ax.set_title(f"{when:,} BP" if when else "today", loc="left", fontsize=9.5)
        ax.text(0.0, -0.02, f"bog on {share:.0f} % of squares", transform=ax.transAxes, va="top", color=SOFT, fontsize=8.5)
        ax.axis("off")
        rows.append([when, round(share, 1), round(float(np.median(v[v >= 0.1])), 2)])
    b = fig.colorbar(im, ax=axes, location="bottom", shrink=0.6, aspect=35, spacing="uniform", ticks=[0.05, 0.3, 0.75, 1.5, 11])
    b.ax.set_xticklabels(["none", "0.1 to 0.5", "0.5 to 1", "1 to 2", "over 2 m of peat"])
    b.ax.tick_params(length=0)
    b.outline.set_visible(False)
    keep(fig, "bogs-through-time", ["years before 1950", "bog, % of squares", "middle depth of bog, m"], rows)


def spread() -> None:
    age = [11, 9, 7, 5, 0]
    usual, without = [17.4, 27.5, 28.8, 29.2, 30.5], [16.5, 23.0, 25.0, 28.5, 29.2]
    fig, ax = plt.subplots(figsize=(6.4, 3), layout="constrained")
    for v, c, name in ((usual, BLUE, "standard bog rules"), (without, ORANGE, "standard rules, without the\nseven borrowed dates")):
        ax.plot(age, v, "-o", color=c, lw=2, ms=6, mec="white", label=name.replace("\n", " "))
    ax.plot([6, 0], [8.3, 15.4], "D", ms=8, color=INK, mec="white", label="second set of bog rules")
    ax.plot([0], [17.6], "_", ms=16, mew=2.5, color=SOFT, label="mapped peat today, same squares as the second set")
    ax.invert_xaxis()
    ax.set_ylim(0, 34)
    ax.set_xticks(age, [f"{a},000" if a else "today" for a in age])
    ax.set_xlabel("years ago")
    ax.set_title("Bog, % of squares", loc="left", fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for x, y, text, color in ((10.9, 31.5, "standard bog rules", BLUE), (8.7, 20.6, "without the seven borrowed dates", ORANGE), (5.7, 8.0, "second set of bog rules", INK), (0.35, 18.6, "mapped peat today", SOFT)):
        ax.text(x, y, text, color=INK, fontsize=8.5, va="center", ha="right" if color == SOFT else "left")
    keep(fig, "bog-spread", ["thousand years ago", "standard bog rules, %", "without the seven borrowed dates, %", "second set of bog rules, %", "mapped peat, %"],
         [(a, u, w, "", "") for a, u, w in zip(age[:-1], usual, without, strict=False)] + [(6, "", "", 8.3, ""), (0, usual[-1], without[-1], 15.4, 17.6)])


def nation(out: Path) -> dict:
    return wold.fetch(BRITAIN, root=out / STORE).fields


def habitats(out: Path) -> None:
    """Shares of each square in three groups of habitats."""
    f = nation(out)
    share, land = f["site_fraction[class]"], np.nan_to_num(f["land_fraction"]) >= 0.5
    groups = {"Riverbank, floodplain and valley floor": slice(1, 4), "Lower and middle slope": slice(4, 6), "Upper slope and steep ground": slice(6, 8)}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 4.9), layout="constrained")
    ramp, rows = matplotlib.colors.ListedColormap(BLUES), []
    for ax, (name, k) in zip(axes, groups.items(), strict=True):
        v = np.where(land, 100 * np.nansum(share[..., k], -1), np.nan)
        im = ax.imshow(v, cmap=ramp, norm=matplotlib.colors.BoundaryNorm([0, 10, 25, 50, 75, 100], 5), interpolation="nearest")
        ax.set_title(name.replace("and ", "and\n", 1), loc="left", fontsize=9)
        ax.text(0, -0.02, f"{np.nanmean(v):.0f} % of the land", transform=ax.transAxes, va="top", color=SOFT, fontsize=8.5)
        ax.axis("off")
        rows.append([name, round(float(np.nanmean(v)), 2), *np.nanpercentile(v, [10, 50, 90]).round(1)])
    b = fig.colorbar(im, ax=axes, location="bottom", shrink=0.6, aspect=35, spacing="uniform", ticks=[5, 17, 37, 62, 87])
    b.ax.set_xticklabels(["under 10", "10 to 25", "25 to 50", "50 to 75", "over 75 %"])
    b.ax.tick_params(length=0)
    b.outline.set_visible(False)
    keep(fig, "habitats", ["habitats", "share of squares half land or more, %", "tenth lowest", "middle", "tenth highest"], rows)


def lines(out: Path) -> None:
    """River lines by mean flow."""
    n = Network.load(out / LINES)
    steps, wide = [1, 5, 20, 80, np.inf], [0.35, 0.8, 1.5, 2.6]
    names = ["1 to 5", "5 to 20", "20 to 80", "over 80 m³/s"]
    fig, ax = plt.subplots(figsize=(5.2, 7), layout="constrained")
    land = np.nan_to_num(nation(out)["land_fraction"]) >= 0.5
    ax.imshow(np.where(land, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap(["#ecebe6"]), extent=(0, 660, 0, 1230), interpolation="nearest")
    rows = []
    for lo, hi, w, c, name in zip(steps, steps[1:], wide, ["#8dbbef", "#5598e7", "#2a78d6", "#104281"], names, strict=False):
        k = np.flatnonzero((n.mean >= lo) & (n.mean < hi) & (n.down >= 0))
        a, b = np.c_[n.x[k], n.y[k]] / 1000, np.c_[n.x[n.down[k]], n.y[n.down[k]]] / 1000
        ax.add_collection(LineCollection(np.stack([a, b], 1), colors=c, linewidths=w, capstyle="round", label=name, rasterized=True))
        rows.append([name.replace(" m³/s", ""), len(k), round(float(np.hypot(*(a - b).T).sum()))])
    ax.legend(title="Mean flow", loc="upper left", frameon=False, alignment="left")
    ax.set(xlim=(0, 660), ylim=(0, 1230), aspect="equal")
    ax.axis("off")
    keep(fig, "rivers", ["mean flow, m3/s", "pixels of 50 m", "length, km"], rows)


def shores(out: Path) -> None:
    """Land that the sea has taken since, by the rule of history.coast."""
    f = nation(out)
    c = coasts(Raw.default(download=False), f["land_fraction"], f["elevation"], BRITAIN)
    today, rows = ~c.sea(0), []
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 4), layout="constrained")
    for ax, age in zip(axes, (11_000, 9_000, 8_000, 5_000), strict=True):
        dry = ~c.sea(age)
        m = np.where(dry & today, 1.0, np.where(dry, 2.0, np.nan))
        ax.imshow(m, cmap=matplotlib.colors.ListedColormap(["#c9c7bf", "#c8842b"]), vmin=0.5, vmax=2.5, interpolation="nearest")
        share = (dry & c.britain).sum() / (today & c.britain).sum()
        ax.set_title(f"{age:,} years ago", loc="left", fontsize=9.5)
        ax.text(0, -0.02, f"Britain {share:.2f} times today's", transform=ax.transAxes, va="top", color=SOFT, fontsize=8.5)
        for side in ax.spines.values():
            side.set_visible(True)
        ax.set(xticks=[], yticks=[])
        rows.append([age, int((dry & c.britain).sum()), round(float(share), 3)])
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#c9c7bf", label="land then and now"), plt.Rectangle((0, 0), 1, 1, color="#c8842b", label="land then, sea now")], loc="outside lower center", ncols=2, frameon=False)
    keep(fig, "coast", ["years ago", "land nearer to Britain than its neighbours, km2", "times today's"], rows)


KINDS = {"water": "#4a7fb5", "riverbank": "#1b9e77", "floodplain": "#7fc8a9", "valley floor": "#c7dd8c", "lower slope": "#f0dc82", "mid slope": "#dba55a", "upper slope": "#a8683a", "steep": "#6b6b6b"}  # as scripts/picture.py
VALLEY, ACROSS = (391_000, 487_000, 399_000, 495_000), 395_025


def valley(out: Path) -> None:
    """Wensleydale on 50 m pixels as the national cut sorts them, in plan and along one line from south to north."""
    raw, grid, reach = Raw.default(download=False), Grid("EPSG:27700", 1000, *VALLEY), 30_000
    wide = wold.fetch((VALLEY[0] - reach, VALLEY[1] - reach, VALLEY[2] + reach, VALLEY[3] + reach), root=out / STORE).fields
    _, plan = plan_sources(grid, None, None)
    fine, f, halo = _pixel_grid(grid, "os_terrain50", reach)
    box = Box(grid, fine, f, halo, plan, "os_terrain50", habitat.runoff(wide["pr"], wide["pet"]))
    px, given, core, _ = _pixels(raw, box, Rules(water="wild"), None)
    z = given["z"][core]
    kind = np.where(px.water >= 0.5, 0, np.where(px.bank > 0, 1, px.kind))
    colours, names = matplotlib.colors.ListedColormap(list(KINDS.values())), list(KINDS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.5), width_ratios=[1, 1.35], layout="constrained")
    a.imshow(kind, cmap=colours, vmin=-0.5, vmax=7.5, extent=(0, 8, 0, 8), interpolation="nearest")
    col = int((ACROSS - VALLEY[0]) // 50)
    a.axvline(col * 0.05 + 0.025, color=INK, lw=1, ls="--")
    a.set(xlabel="km east", ylabel="km north")
    a.set_title("From above", loc="left", fontsize=9.5)
    h, k, km = z[::-1, col], kind[::-1, col], np.arange(len(z)) * 0.05 + 0.025
    b.bar(km, h - 150, bottom=150, width=0.052, color=[list(KINDS.values())[i] for i in k])
    b.plot(km, h, color=INK, lw=1)
    b.set(xlim=(0, 8), ylim=(150, None), xlabel="km north along the dashed line")
    b.set_title("Height, m", loc="left", fontsize=9.5)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in KINDS.items()], loc="outside lower center", ncols=4, frameon=False)
    keep(fig, "valley", ["km north", "height, m", "height over the river's water, m", "slope, degrees", "habitat"], [[round(float(q), 3), round(float(e), 1), round(float(o), 1), round(float(s), 1), names[i]] for q, e, o, s, i in zip(km, h, px.height[::-1, col], px.slope[::-1, col], k, strict=True)])


if __name__ == "__main__":
    folder, asked = Path(sys.argv[1]), sys.argv[2:]
    draw = {"scores": scores, "dropped": dropped, "bogs": lambda: bogs(folder), "spread": spread, "habitats": lambda: habitats(folder), "rivers": lambda: lines(folder), "coast": lambda: shores(folder), "valley": lambda: valley(folder)}
    for name in asked or draw:
        draw[name]()
