"""A first look at a store: heights, the commonest habitat of each cell, and the depth to water through an average year.

uv run --with matplotlib python scripts/picture.py STORE OUT.png"""

import sys

import matplotlib
import numpy as np

import wold

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

MONTHS = "JFMAMJJASOND"
DEEPEST_M = 3.0  # no root reaches further
COLOUR = {"water": "#4a7fb5", "riverbank": "#1b9e77", "floodplain": "#7fc8a9", "valley floor": "#c7dd8c", "lower slope": "#f0dc82", "mid slope": "#dba55a", "upper slope": "#a8683a", "steep": "#6b6b6b"}


def main(root: str, out: str) -> None:
    m = wold.load_manifest(root, "open")
    tile = wold.fetch(m["bounds"], root=root)
    f, names = tile.fields, [c["name"].replace("_", " ") for c in tile.classes]
    share = np.nan_to_num(f["site_fraction[class]"])
    land = np.isfinite(f["pr"]).all(-1) & (share[..., 1:].sum(-1) > 0) & np.isfinite(f["elevation"])
    places, fields = wold.read_cells(root, m["bounds"], *np.nonzero(land))
    engine = wold.Engine(places, ["simple"], ["simple"], ["on"])
    climate = {k: np.asarray(fields[k], float)[None] for k in ("tas", "pr", "pet")}
    for _ in range(10):  # until the water no longer remembers how it began
        year = engine.year(climate)
    west, south, east, north = (v / 1000 for v in m["bounds"])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    here = {"extent": (west, east, south, north), "interpolation": "nearest"}
    fig.colorbar(a.imshow(f["elevation"], cmap="cividis", **here), ax=a, label="m")
    a.set_title("Height of the land")
    kinds = ListedColormap([COLOUR[n] for n in names])
    most = np.where(share.sum(-1) > 0, share.argmax(-1), np.nan)
    bar = fig.colorbar(b.imshow(most, cmap=kinds, vmin=-0.5, vmax=len(names) - 0.5, **here), ax=b, ticks=range(len(names)))
    bar.ax.set_yticklabels(names)
    b.set_title("The habitat that takes most of each cell")
    for h, name in enumerate(places.habitats):
        deep, name = year["water_depth"][0, :, h], name.replace("_", " ")
        if np.isfinite(deep).any() and np.nanmin(np.nanmedian(deep, 0)) < DEEPEST_M:
            c.plot(range(12), np.nanmedian(deep, 0), color=COLOUR[name], lw=2.5, label=name)
    c.set(title="Water under the ground, by habitat", ylabel="m below the surface", xticks=range(12), xticklabels=list(MONTHS), ylim=(DEEPEST_M, -0.1))
    c.legend(frameon=False)
    for ax in (a, b):
        ax.set(xlabel="km east", ylabel="km north")
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
