"""England's hills judged on deep peat alone, as Wales is: the England Peat Map's depth on the building squares it calls peaty (peat_deep.yaml).

uv run --with lerc python experiments/peat_deep.py fetch STORE COUNTRIES.geojson                             writes peat_deep.npz beside this file; the tiles are thrown away
uv run python experiments/peat_deep.py score IN.npz STORE WAYS.npz COUNTRIES.geojson WORKING.npz=OUT.npz ...     pairs as hill_side.py `score`; `grown` in place of `score` reads no depth

Only squares of the peat map's building part are kept, less those in 10 km squares whose depth probes are sealed. A square under 20 % peaty is taken as having no half of deep peat."""

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hill_side
import numpy as np
import pan_nation
import peat_sample
import pit_layer
import tight_leak
from finer_peat import right

from wold.history import peat

URL = "https://tiledimageservices.arcgis.com/JJzESW51TqeY9uat/arcgis/rest/services/peaty_soil_depth_v1/ImageServer/tile/8/{}/{}"
LEFT, TOP, CELL, TILE = 75_000, 665_000, 10, 256  # the service's own grid, British National Grid
DEEP, CUTS, PEATY = 0.4, (0.1, 0.3, 0.4, 0.5), 20
OUT = Path(__file__).with_suffix(".npz")
PROBES = Path(__file__).parents[1] / "checks/data/peat_depth.npz"


def shut(at):
    """Squares in the 10 km squares whose probes are sealed (peat_probes.py)."""
    d = np.load(PROBES)
    r, c = at.T
    return np.isin([f"{x // 10}_{(1229 - y) // 10}" for y, x in zip(r, c, strict=True)], np.unique(d["square"][d["part"] == 3]))


def england(at, countries):
    south = ~pan_nation.scotland(countries, at)
    wales = pit_layer.welsh(countries, at, south)
    return south & ~wales, wales


def fetch(store, countries):
    import lerc

    at, m = np.load(peat_sample.PICKED)["at"], np.load(pan_nation.PEAT)
    r, c = at.T
    assert (m["part"][r, c] == 1).all()
    want = np.flatnonzero(england(at, countries)[0] & ~shut(at) & (m["percent"][r, c] >= PEATY))
    first = (c[want] * 1000 - LEFT) // CELL, (TOP - (1230 - r[want]) * 1000) // CELL  # column and row of each square's north-west cell
    tiles = sorted({((y + j) // TILE, (x + i) // TILE) for x, y in zip(*first, strict=True) for i in (0, 99) for j in (0, 99)})

    def one(tile):
        with urllib.request.urlopen(URL.format(*tile), timeout=60) as got:
            code, v, on = lerc.decode(got.read())[:3]
        assert code == 0 and v.shape == (TILE, TILE)
        return np.where(np.ones_like(v, bool) if on is None else on.astype(bool), v, np.nan).astype("f4")

    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(tiles, pool.map(one, tiles), strict=True))
    share, middle, any_ = np.zeros((len(want), len(CUTS))), np.full(len(want), np.nan), np.zeros(len(want))
    top = max(float(np.nanmax(v)) for v in got.values() if np.isfinite(v).any())
    scale = 100 if top > 30 else 1  # the service does not say cm or m; the report's depths go to some 10 m
    for n, (x, y) in enumerate(zip(*first, strict=True)):
        i, j = np.meshgrid(np.arange(x, x + 100), np.arange(y, y + 100))
        v = np.empty((100, 100))
        for a, b in {(p, q) for p, q in zip((j // TILE).ravel(), (i // TILE).ravel(), strict=True)}:
            on = (j // TILE == a) & (i // TILE == b)
            v[on] = got[a, b][j[on] % TILE, i[on] % TILE] / scale
        has = np.isfinite(v) & (v > 0)
        any_[n], share[n] = has.mean(), [has.mean(), *((has & (v > d + 1e-4)).mean() for d in CUTS[1:])]
        middle[n] = np.median(v[has]) if has.any() else np.nan
    np.savez_compressed(OUT, at=at[want], share=share.astype("f4"), peaty=any_.astype("f4"), middle=middle.astype("f4"), cuts=CUTS, units_per_m=scale)
    percent = m["percent"][r, c][want]
    print(f"{len(tiles)} tiles, {len(want)} squares, tile depths divided by {scale} for m; peaty share here less the peat map's, points: middle {np.median(100 * any_ - percent):.1f}, 5 to 95 % {np.percentile(100 * any_ - percent, [5, 95]).round(1).tolist()}")


ARMS = ("tight shut, rest free", hill_side.CHOSEN, "all ground leaks 0.2")


def score(path, store, ways, countries, *pairs, depth=True):
    g, m = pit_layer.Ground(path, store, ways, countries), np.load(pan_nation.PEAT)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all()
    peaty, high, ok = (m["percent"][r, c] >= 50).astype(float), g.high[:, 0], ~shut(g.at)
    eng, wales = (v & ok for v in england(g.at, countries))
    regions = {"England": eng, "England's hills": eng & high, "England's low ground": eng & ~high, "Wales": wales, "England and Wales": eng | wales, "all": ok}
    deep = {}
    if depth:
        z = np.load(OUT)
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        row = np.array([where.get(tuple(v), -1) for v in g.at])
        assert (row[eng & (peaty > 0)] >= 0).all()
        for k, d in enumerate(CUTS[1:], 1):
            deep[d] = np.where(regions["England"], (row >= 0) & (z["share"][row, k] >= 0.5), peaty).astype(float)
        print("squares, mapped peaty, mapped deep at over", {n: (int(on.sum()), int(peaty[on].sum()), {d: int(v[on].sum()) for d, v in deep.items()}) for n, on in regions.items()})
    with np.load(path) as v:
        rain = v["k_pr"][np.load(peat_sample.PICKED)["square"]].sum(1)
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(tight_leak.DRAWS)]
    lead = lambda b, t, i, by: float(np.subtract(*right(b[i], t[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    for pair in pairs:
        fast, slow = (np.load(v) for v in pair.split("="))
        assert (fast["at"] == g.at).all() and (slow["at"] == g.at).all()
        peat_m = {"6 m a day": fast["bog"][:, -1], "slower hills": np.where(high[:, None], np.nan_to_num(slow["bog"]), fast["bog"][:, -1])}
        for speed, v in peat_m.items():
            by_cut = {d: pit_layer.arms(g, (v >= d).astype(float)) for d in (peat.BOG_M, *CUTS[1:])}
            for name in ARMS:
                print(f"{pair.split('=')[1].split('/')[-1]}, {speed}, {name}")
                for d, t in {peat.BOG_M: peaty, **deep}.items():
                    b, text = by_cut[d][name], []
                    for region, here in regions.items():
                        i = np.flatnonzero(here)
                        text.append(f"{region} {b[i].sum():.0f} for {t[i].sum():.0f}, right {right(b[i], t[i], g.wet[i])[0]:.0f}, lead {lead(b, t, i, g.wet):+.1f}, over drained {lead(b, t, i, g.drained):+.1f}")
                        if d == DEEP and name == hill_side.CHOSEN and region in ("England", "England's hills", "England and Wales"):
                            two = np.array([lead(b, t, w[here[w]], g.wet) for w in draws])
                            text[-1] += f" {np.nanpercentile(two, [5, 95]).round(1).tolist()}"
                    print(f"  peat of {d} m or more, both: " + "; ".join(text), flush=True)
        if not depth:
            continue
        b, a, hill = by_cut[DEEP][hill_side.CHOSEN], by_cut[peat.BOG_M][hill_side.CHOSEN], regions["England's hills"]
        for lo, hi in ((0, 900), (900, 1100), (1100, 1300), (1300, 1600), (1600, 9999)):
            on = hill & (rain >= lo) & (rain < hi)
            print(f"  England's hills, {lo} to {hi} mm: {on.sum()} squares; any peat {a[on].sum():.0f} for {peaty[on].sum():.0f}, over {DEEP} m {b[on].sum():.0f} for {deep[DEEP][on].sum():.0f}")
        ground = {peat.BOG_M: np.where(row >= 0, z["peaty"][row], m["percent"][r, c] / 100), **{d: np.where(row >= 0, z["share"][row, k], 0) for k, d in enumerate(CUTS[1:], 1)}}
        print("  England's hills by ground and not by half squares, squares' worth grown for mapped (deep ground in squares under 20 % peaty is not counted):", "; ".join(f"{d} m {by_cut[d][hill_side.CHOSEN][hill].sum():.0f} for {v[hill].sum():.0f}, under 1,300 mm {by_cut[d][hill_side.CHOSEN][hill & (rain < 1300)].sum():.0f} for {v[hill & (rain < 1300)].sum():.0f}" for d, v in ground.items()), "| peaty ground in squares not fetched", round(float(m["percent"][r, c][hill & (row < 0)].sum() / 100), 1))
        of_map = z["middle"][row]
        for text, on in {"no bog grown": a < 0.05, "some": (a >= 0.05) & (a < 0.5), "half or more": a >= 0.5}.items():
            on = on & hill & (peaty > 0)
            print(f"  peaty squares on England's hills, {text}: {on.sum()}, mapped depth in the middle {np.percentile(of_map[on], [25, 50, 75]).round(2).tolist() if on.any() else '-'} m")


def dry(path, store, ways, countries, *files):
    """Looked at after: England's hills under 1,300 mm of rain, where most of the lack is. What would grow if every fifth lay on one soil. `files` name=OUT.npz of pan_nation.py or hill_side.py."""
    g, z, m = pit_layer.Ground(path, store, ways, countries), np.load(OUT), np.load(pan_nation.PEAT)
    s = np.load(peat_sample.PICKED)["square"]
    with np.load(path) as v:
        rain, spare, thorn = v["k_pr"][s].sum(1), (v["k_pr"][s] - v["k_sun"][s]).sum(1), (v["k_pr"][s] - v["k_pet"][s]).sum(1)
    where = {tuple(v): n for n, v in enumerate(z["at"])}
    row, high, ok = np.array([where.get(tuple(v), -1) for v in g.at]), g.high[:, 0], ~shut(g.at)
    deep = (row >= 0) & (z["share"][row, CUTS.index(DEEP)] >= 0.5)
    eng = england(g.at, countries)[0] & ok & high
    scots = g.regions["Scotland"] & ok & high
    peaty = m["percent"][g.at[:, 0], g.at[:, 1]] >= 50
    slope = np.degrees(np.arctan(g.tan))
    sets = {"England, dry, deep peat": eng & (rain < 1300) & deep, "England, dry, not deep": eng & (rain < 1300) & ~deep, "England, wet, deep peat": eng & (rain >= 1300) & deep, "Scotland, dry, mapped": scots & (rain < 1300) & peaty, "Scotland, dry, not": scots & (rain < 1300) & ~peaty}
    for k, on in sets.items():
        print(f"{k}: {on.sum()} squares; middle rain {np.median(rain[on]):.0f}, less evaporation by the sun {np.median(spare[on]):.0f}, by warmth {np.median(thorn[on]):.0f}, slope {np.median(slope[on]):.1f}, tight by rock {100 * (g.tight[1] & g.there)[on].sum() / g.there[on].sum():.0f} % of fifths")
    for f in files:
        name, file = f.split("=")
        bog = np.load(file)["bog"]
        bog = np.nan_to_num(bog[:, -1] if bog.ndim == 4 else bog)
        for soil, v in zip(pan_nation.SOILS, bog, strict=True):
            b = {d: ((v >= d) * g.there).mean(1) * g.free for d in (peat.BOG_M, DEEP)}
            print(f"{name}, all on {soil}: % of ground with bog, and over {DEEP} m:", "; ".join(f"{k} {100 * b[peat.BOG_M][on].mean():.0f}, {100 * b[DEEP][on].mean():.0f}" for k, on in sets.items()))


if __name__ == "__main__":
    {"dry": dry, "fetch": fetch, "score": score, "grown": lambda *a: score(*a, depth=False)}[sys.argv[1]](*sys.argv[2:])
