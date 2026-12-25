"""Figures of the methods report. The numbers drawn stand in the report's tables or come from the files that Appendix D names; each figure's numbers are written beside it as CSV.

uv run --with matplotlib python scripts/figures.py OUT_FOLDER_OF_WOLD     (OUT holds peat-nation-68f4a91; seconds)"""

import csv
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]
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
    shares = {"1.1": "Height of low ground within 1 m", "3.1": "Yearly flow within a factor of 2", "3.13": "Rivers in the right place", "3.3": "River width within 1.5", "3.4": "Summer depth within 1.5", "4.5a": "Rooting depth within 1.5", "2.2": "Mapped peat found"}
    errors = {"3.2": "Winter over summer flow", "2.5": "Depth of peat", "1.2": "Slope of low ground", "3.7": "Days over the bank"}
    out = []
    for ks, unit in ((shares, "share"), (errors, "times out")):
        for k, name in ks.items():
            r = rows[k]
            mark = 1.186 if k == "3.7" else first(r["mark"])
            out.append([k, name, unit, first(re.sub("^finds ", "", r["score"])), mark, first(r["simplest"]), r["verdict"]])
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.2), height_ratios=[7, 4], layout="constrained")
    for ax, unit, title in zip(axes, ("share", "times out"), ("Share of places right, %: higher is better", "Times too high or too low, middle place: lower is better"), strict=True):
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
            plt.Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=SOFT, mew=1.6, label="simplest rule"), plt.Line2D([], [], ls="", marker="|", ms=12, mew=2, color=INK, label="mark asked for")]
    fig.legend(handles=keys, loc="outside lower center", ncols=4, frameon=False)
    keep(fig, "scores", ["check", "what", "unit", "score", "mark", "simplest rule", "verdict"], out)


def dropped() -> None:
    names = {"no-table": "the water table", "average-year": "year-to-year weather", "no-peat": "grown peat", "floodplain-drains": "water held in floodplains", "todays-climate": "the climate of the time", "no-rivers": "rivers as a limit", "steps-1": "three of four steps a month", "no-sea": "the sea behind rivers", "steps-2": "two of four steps a month"}
    r = yaml.safe_load((ROOT / "experiments/water_drops.yaml").read_text())["result"]
    rows = sorted(([n, r[k][6], round(100 * (1 - r[k][0]))] for k, n in names.items()), key=lambda v: v[1])
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True, layout="constrained")
    for ax, i, color, title in ((axes[0], 1, BLUE, "Ground moved without it, %"), (axes[1], 2, SOFT, "Time saved without it, %")):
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
    for v, c, name in ((usual, BLUE, "usual bogs"), (without, ORANGE, "usual bogs, without the\nseven borrowed dates")):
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
    for x, y, text, color in ((10.9, 31.5, "usual bogs", BLUE), (8.7, 20.6, "without the seven borrowed dates", ORANGE), (5.7, 8.0, "second set of bog rules", INK), (0.35, 18.6, "mapped peat today", SOFT)):
        ax.text(x, y, text, color=INK, fontsize=8.5, va="center", ha="right" if color == SOFT else "left")
    keep(fig, "bog-spread", ["thousand years ago", "usual bogs, %", "without the seven borrowed dates, %"], list(zip(age, usual, without, strict=True)))


if __name__ == "__main__":
    scores()
    dropped()
    bogs(Path(sys.argv[1]))
    spread()
