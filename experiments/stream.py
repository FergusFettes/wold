"""The stream beside each place for the water table level `limited`: how much of the land it reaches, and what it carries each month."""

from pathlib import Path

import numpy as np
from cut_off import CONTEXT
from height_bands import pixels
from scipy import ndimage

from wold import habitat
from wold.engine import Engine, Places, Record, Weather
from wold.store import fetch, load_manifest

NATION = Path("out/gb/natural")
CACHE = Path("out/streams")
DEEP_M, SEASON_D = 5.0, 183.0  # prior: ground the water spreads through, and for how long
REACH = {"limited": 1.0, "limited_half": 0.5, "limited_double": 2.0}  # levels of the experiments, as multiples of the reach


def streams(raw, store, q):
    """Distance (m) of each land pixel in the cell to the nearest channel, its land share, and the largest flow of those channels (mm km2 a year)."""
    seen, route = [], habitat.route
    habitat.route = lambda *a, **k: seen.append(route(*a, **k)) or seen[-1]
    try:
        _, land, kind = pixels(raw, store.parent, *q)
    finally:
        habitat.route = route
    m, rt = load_manifest(store, "open"), seen[0]
    f = round(m["res"] / 50)
    halo = (rt.channel.shape[0] - m["shape"][0] * f) // 2
    d, at = ndimage.distance_transform_edt(~rt.channel, return_indices=True)
    r, c = halo + int((m["bounds"][3] - q[2]) // m["res"]) * f, halo + int((q[1] - m["bounds"][0]) // m["res"]) * f
    s = slice(r, r + f), slice(c, c + f)
    return 50 * d[s].ravel(), land, kind, rt.flow[tuple(at)][s].max()


def runoff(store, name, record, j):
    """Monthly runoff of the box round a place, over its mean year: (years + 1, 12). The last row is the average year's."""
    m = load_manifest(store, "open")
    x0, y0, x1, y1 = CONTEXT.get(name, m["bounds"])
    n = load_manifest(NATION, "open")["bounds"]
    x0, y0, x1, y1 = max(x0, n[0]), max(y0, n[1]), min(x1, n[2]), min(y1, n[3])
    t = fetch([x0, y0, x1, y1], "open", NATION).fields
    land = np.argwhere(np.isfinite(t["pr"]).all(-1) & np.isfinite(t["pet"]).all(-1) & (t["land_fraction"] > 0.5))
    pick = land[np.unique(np.linspace(0, len(land) - 1, 100).round().astype(int))]
    c = {k: t[k][pick[:, 0], pick[:, 1]].astype(float) for k in ("tas", "pr", "pet")}
    N, years = len(pick), len(record.years)
    one = np.ones((N, 1))
    same = Record(record.years, *(np.repeat(getattr(record, k)[:, [j]], N, 1) for k in ("tas", "pr", "pet")))
    w = Weather(c["tas"], c["pr"], c["pet"], same, np.arange(years)[None], np.zeros(2, int), ["simple", "off"])
    e = Engine(Places([str(i) for i in range(N)], ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((N, 1), "silt_loam")), ["fine"] * 2, ["simple"] * 2, ["off"] * 2, cover="grass")
    out = np.zeros((2, years, 12))
    for y in range(-3, years):  # three years to settle
        year = w.year(max(y, 0))
        for month in range(12):
            before = e.books[..., 3].copy()
            e.month(*(year[k][..., month] for k in ("tas", "pr", "pet")))
            if y >= 0:
                out[:, y, month] = (e.books[..., 3] - before).mean(1)
    return np.concatenate([out[0], out[1, -1:]]) / out[0].sum(1).mean()


def beside(raw, store, q, record, j):
    """A place's streams, cut once and kept: distances (m), land shares, and flow over the cell's land in mm, (years + 1, 12)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    saved = CACHE / f"{q[0]}.npz"
    if not saved.exists():
        d, a, k, flow = streams(raw, store, q)
        np.savez(saved, d=d, a=a, k=k, flow=flow)
    z = np.load(saved)
    return z["d"], z["a"], float(z["flow"]) * runoff(store, q[0], record, j)


def near(e: Engine, distances: list, land: list, times: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Share of each place's land its stream feeds: the mean of exp(-distance / L), L = sqrt(K D t / yield). And L, m."""
    k = (e._hyd[..., 0] * e.places.area).sum(-1) / 1000
    reach = times * np.sqrt(k * DEEP_M * SEASON_D / e._yield)
    return np.array([(np.exp(-d / max(x, 1e-6)) * a).sum() / a.sum() for d, a, x in zip(distances, land, reach, strict=True)]), reach
