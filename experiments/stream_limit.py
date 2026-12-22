"""A stream that lends without limit against one that lends what it carries, to the land it reaches: the drought index at the twelve places. No trees.

uv run python experiments/stream_limit.py out/e1-water out/gaps/streams     (WOLD_RAW_PATH set; Newark and Glen Affric with their context)

Carried: the yearly runoff drained by the largest channel that is nearest to any of the cell's pixels, as the cutter routes it, dealt to months and
years as runoff from grass over the box the river is routed in: a hundred cells of it, each with its own average climate and the place's recorded weather. Reach: the share of the land the stream feeds is the mean of exp(-distance to a channel / L) over the cell's 50 m
pixels, and L = sqrt(K D t / yield), how far a change of level spreads in t through D m of the place's ground (half a year and 5 m, both prior).

Fixed before the first run:
- changed places: the fen, the coast, Newark and Thursley; the mean drought index of their low ground falls by 0.05 or more. Knepp and Bradfield
  change by less than 0.02, the other six not at all;
- the fade does nearly all of it. What the stream carries binds only at the fen and the coast, in dry summers;
- the riverbank changes nowhere, as its water comes first."""

import csv
import sys
from pathlib import Path

import numpy as np
from cut_off import CONTEXT
from height_bands import pixels
from holds import sourced
from pyproj import Transformer
from scipy import ndimage

from wold import habitat
from wold.engine import Engine, Places, Record, Weather
from wold.engine.core import FLUXES
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate
from wold.store import fetch, load_manifest

NATION = Path("out/gb/natural")
DEEP_M, SEASON_D = 5.0, 183.0  # prior
CASES = {"no limit": (np.inf, None), "carried": (1.0, None), "fades": (np.inf, "L"), "both": (1.0, "L"), "both, L/2": (1.0, "L/2"), "both, 2L": (1.0, "2L"), "nothing lent": (0.0, "0")}


def streams(raw, root, q):
    """Distance (m) of each land pixel in the cell to the nearest channel, its land share, and the largest flow of those channels (mm km2 a year)."""
    seen, route = [], habitat.route
    habitat.route = lambda *a, **k: seen.append(route(*a, **k)) or seen[-1]
    try:
        _, land, kind = pixels(raw, root, *q)
    finally:
        habitat.route = route
    m, rt = load_manifest(root / q[0], "open"), seen[0]
    f = round(m["res"] / 50)
    halo = (rt.channel.shape[0] - m["shape"][0] * f) // 2
    d, at = ndimage.distance_transform_edt(~rt.channel, return_indices=True)
    r, c = halo + int((m["bounds"][3] - q[2]) // m["res"]) * f, halo + int((q[1] - m["bounds"][0]) // m["res"]) * f
    s = slice(r, r + f), slice(c, c + f)
    return 50 * d[s].ravel(), land, kind, rt.flow[tuple(at)][s].max()


def runoff(root, name, record, j):
    """Monthly runoff of the box round a place over its mean year, (years, 12)."""
    m = load_manifest(root / name, "open")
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
    w = Weather(c["tas"], c["pr"], c["pet"], same, np.arange(years)[None], np.zeros(1, int), ["simple"])
    e = Engine(Places([str(i) for i in range(N)], ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((N, 1), "silt_loam")), ["fine"], ["simple"], ["off"], cover="grass")
    out = np.zeros((years, 12))
    for y in range(-3, years):  # three years to settle
        year = w.year(max(y, 0))
        for month in range(12):
            before = e.books[0, :, 3].copy()
            e.month(*(year[k][..., month] for k in ("tas", "pr", "pet")))
            if y >= 0:
                out[y, month] = (e.books[0, :, 3] - before).mean()
    return out / out.sum(1).mean()


def main():
    stores, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    raw = Raw.default(download=False)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    p, f = read([(Path("out/e1-river") if q[0] in CONTEXT else stores) / q[0] for q in points], points)
    J = len(points)
    dist, land, carried = [], [], np.zeros(J)
    for j, q in enumerate(points):
        saved = out / f"{q[0]}.npz"
        if not saved.exists():
            d, a, k, flow = streams(raw, Path("out/e1-river") if q[0] in CONTEXT else stores, q)
            np.savez(saved, d=d, a=a, k=k, flow=flow)
        z = np.load(saved)
        dist.append(z["d"])
        land.append(z["a"])
        carried[j] = z["flow"]
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    years = len(record.years)
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(years)[None], np.zeros(1, int), ["simple"])

    def engine(place, level, cover="forest"):
        e = Engine(place, ["detailed"], [level], ["off"], cover=cover)
        for j in range(J):
            top, sub = sourced(p, f, j)
            e.cap_top[j], e.cap[j] = top, top + sub
        e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
        e.start = e.stored()
        return e

    shape = np.zeros((years, 12, J))
    for j, q in enumerate(points):
        shape[..., j] = runoff(Path("out/e1-river") if q[0] in CONTEXT else stores, q[0], record, j)
    k_day, sy = (np.array([(engine(p, "off")._hyd[j, :, 0] * p.area[j]).sum() for j in range(J)]) / 1000, engine(p, "off")._yield)
    L = np.sqrt(k_day * DEEP_M * SEASON_D / sy)
    share = {n: np.array([(np.exp(-dist[j] / max(x[j], 1e-6)) * land[j]).sum() / land[j].sum() for j in range(J)]) for n, x in (("L", L), ("L/2", L / 2), ("2L", 2 * L), ("0", 0 * L))}
    print("the stream: largest flow in the cell over the cell's own land, mm a year; L; land it feeds; low flow (driest month in 20 years, mm)")
    for j, n in enumerate(p.names):
        near = (np.minimum(dist[j], 1e5) * land[j]).sum() / land[j].sum()
        print(f"  {n:14s} {carried[j]:12.0f} {L[j]:6.0f} m {share['L'][j]:5.0%} ({share['L/2'][j]:.0%} to {share['2L'][j]:.0%}), mean distance {near:5.0f} m; {np.quantile(shape[..., j].min(1), .05) * carried[j]:10.1f}")
    got = {}
    for case, (limit, near) in CASES.items():
        q = Places(p.names, p.habitats, p.area, p.soil_depth, p.height, p.wetness, p.texture, near=None if near is None else share[near])
        e = engine(q, "river" if case == "no limit" else "limited")
        ix, wet, lent, level = [], [], 0.0, []
        for y in range(years):
            flow = np.full((1, J, 12), np.inf) if limit == np.inf else limit * (shape[y] * carried).T[None]
            before = e.books.copy()
            o = e.year(w.year(y) | {"flow": flow}, keep=True)
            ix.append(o["index"][0])
            wet.append(o["wetness"][0])
            level.append(o["months"]["table"][0].min(-1) / (1000 * e._yield))
            lent = lent + np.maximum(-(e.books - before)[0, :, FLUXES.index("stream")], 0)
        assert np.abs(e.residual()).max() < 1e-6
        got[case] = np.stack(ix), np.stack(wet), lent / years, np.mean(level, 0)
    base = got["no limit"][0]
    print("\nmean drought index over the habitats (riverbank apart), its change, and the share of area-years too dry for alder (index 0.92 or less) and for oak and ash (0.75)")
    bank = p.habitats.index("riverbank")
    a = np.where(np.arange(len(p.habitats)) == bank, 0, p.area)
    a = a / a.sum(1, keepdims=True)
    print(f"{'place':14s}" + "".join(f"{c:>21s}" for c in CASES))
    mean = lambda x: (x.mean(0) * a).sum(1)  # noqa: E731
    for j, n in enumerate(p.names):
        print(f"{n:14s}" + "".join(f"{mean(got[c][0])[j]:8.3f} {mean(got[c][0] <= .92)[j]:5.0%} {mean(got[c][0] <= .75)[j]:5.0%} " for c in CASES))
    print("\nby habitat, no limit -> both: height, index, too dry for alder, for oak and ash, roots in water (those that move by 0.01 or 1 point)")
    for j, n in enumerate(p.names):
        for h, name in enumerate(p.habitats):
            if p.area[j, h] <= 0:
                continue
            x, y = base[:, j, h], got["both"][0][:, j, h]
            v = [x.mean(), y.mean(), (x <= .92).mean(), (y <= .92).mean(), (x <= .75).mean(), (y <= .75).mean()]
            if max(abs(v[1] - v[0]), abs(v[3] - v[2]), abs(v[5] - v[4])) >= 0.01:
                print(f"  {n:14s}{name:13s}{p.area[j, h]:4.0%} {p.height[j, h]:5.1f} m  {v[0]:.3f} -> {v[1]:.3f}  {v[2]:4.0%} -> {v[3]:4.0%}  {v[4]:4.0%} -> {v[5]:4.0%}  "
                      f"{got['no limit'][1][:, j, h].mean():.2f} -> {got['both'][1][:, j, h].mean():.2f}")
    print("\nnet years' lending, mm a year; the water table's yearly low over the stream, m: no limit, carried, fades, both, nothing")
    for j, n in enumerate(p.names):
        print(f"  {n:14s}" + " ".join(f"{got[c][2][j]:5.0f}" for c in ("no limit", "carried", "fades", "both", "nothing lent")) + "   |" + " ".join(f"{got[c][3][j]:6.2f}" for c in ("no limit", "carried", "fades", "both", "nothing lent")))


if __name__ == "__main__":
    main()
