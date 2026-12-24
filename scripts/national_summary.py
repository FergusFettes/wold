"""Area per habitat class, and classes per 10 km square, for a cut of Britain.

    uv run --with matplotlib scripts/national_summary.py out/gb/present out/gb/natural
"""

import json
import sys
from pathlib import Path

import numpy as np

import wold


def squares(f, land, n=10):
    """Share of each class over the land cells of every n x n square with at least half its cells on land."""
    ny, nx = land.shape[0] // n, land.shape[1] // n
    f, w = f[: ny * n, : nx * n], land[: ny * n, : nx * n]

    def cut(a):
        return a.reshape(ny, n, nx, n, -1).sum((1, 3))

    cells = cut(w[..., None].astype(float))
    share = cut(np.where(w[..., None], f, 0)) / np.maximum(cells, 1)
    return np.where(cells >= n * n / 2, share, np.nan)


def main(paths):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, fig, ax = {}, *plt.subplots(2, len(paths), figsize=(6 * len(paths), 13), height_ratios=[3, 1], squeeze=False)
    for i, p in enumerate(paths):
        m = json.loads((Path(p) / "open/manifest.json").read_text())
        t = wold.fetch(m["bounds"], "open", p, groups=("static", "habitat"))
        names, f = [c["name"] for c in t.classes], t.fields["site_fraction[class]"].astype(float)
        land = t.fields["land_fraction"] >= 0.5
        s = squares(f, land)
        ok = np.isfinite(s[..., 0])
        count = np.where(ok, (s > 0.01).sum(-1), np.nan)
        eff = np.exp(-(np.where(s > 0, s * np.log(np.where(s > 0, s, 1)), 0)).sum(-1))
        km2 = np.where(land[..., None], f, 0).sum((0, 1)) * (m["res"] / 1000) ** 2
        rows[m["water"]] = {
            "land_cells": int(land.sum()), "area_km2": dict(zip(names, km2.round(0).tolist(), strict=True)),
            "area_pct": dict(zip(names, (100 * km2 / land.sum()).round(2).tolist(), strict=True)),
            "classes_per_cell": round(float((f > 0.01).sum(-1)[land].mean()), 2),
            "squares": int(ok.sum()), "classes_per_square": {int(k): int((count == k).sum()) for k in range(1, 9)},
            "any_area_per_square": round(float((s > 0).sum(-1)[ok].mean()), 2),
            "effective_p10_50_90": np.percentile(eff[ok], [10, 50, 90]).round(2).tolist()}
        im = ax[0, i].imshow(count, cmap=plt.get_cmap("viridis", 7), vmin=1.5, vmax=8.5)
        ax[0, i].set(title=f"{m['water']} water: classes over 1 % of each 10 km square", xticks=[], yticks=[])
        fig.colorbar(im, ax=ax[0, i], ticks=range(2, 9), shrink=0.6)
        ax[1, i].bar(range(1, 9), [rows[m["water"]]["classes_per_square"][k] for k in range(1, 9)], color="#35608d")
        ax[1, i].set(xlabel="classes over 1 %", ylabel="10 km squares")
    fig.tight_layout()
    out = Path(paths[0]).parent
    fig.savefig(out / "classes_per_10km.png", dpi=80)
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
