"""The wet clay hills of England and Wales grown again with the soils the soil map finds there (wet_clay.yaml). Building squares only; sums alone are printed.

By SCRIPT=wet_clay_grow.py, as bases_mark.py, then WHAT:
grow     every arm, two draws, three seeds, on four processes, kept in out/leak-rivals/clay
score    deep peat on the clay squares beside the nations' maps"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

KEPT = Path(__file__).parents[1] / "out/leak-rivals/clay"
DRAWS, CORES, LEAST_MM = ("d0031", "d0083"), 4, 100
ARMS = {"as now": None, "loam": "loam", "yield alone": 0.07, "named": "named"}
BANDS, RANGES = ((600, 1000), (1000, 1500), (1500, 9000)), {"England": ((11, 35), (30, 62)), "Wales": ((0, 5), (3, 6))}
NAMED = None


def start(ranged, prepared, named):
    global NAMED
    sys.path.insert(0, ranged)
    import error_bars as eb

    eb.load(prepared)
    NAMED = named


def part(job):
    """One bit of an arm, and the most its books are out, mm."""
    import error_bars as eb
    import whole_range as wr

    from wold.engine import core

    arm, u, i, k, seed = job
    g, was, worst = eb.GROUND, core.TEXTURES["clay"], [0.0]
    old, residual = g["texture"], eb.Engine.residual

    def told(self):
        out = residual(self)
        worst[0] = max(worst[0], float(np.abs(out).max()))
        return out

    eb.Engine.residual = told
    try:
        if isinstance(ARMS[arm], float):
            core.TEXTURES["clay"] = (*was[:3], ARMS[arm])
        elif arm != "as now":
            new = old.astype("U12")
            new[i] = NAMED[i] if arm == "named" else ARMS[arm]
            g["texture"] = new
        return wr.one(("s", u, "", (i, k), seed)), worst[0]
    finally:
        g["texture"], core.TEXTURES["clay"], eb.Engine.residual = old, was, residual


def rows(g, scots):
    """Every fifth of England's and Wales's squares that wold calls clay over hard rock, with any water to spare."""
    on = (g["texture"] == "clay") & (g["kind"] == 5) & ((g["pr"] - g["sun"]).sum(1) > LEAST_MM) & ~scots
    return np.nonzero(g["there"] & on[:, None])


def grow(ranged, prepared, store, countries, whole, last):
    sys.path.insert(0, ranged)
    import pan_nation

    from wold.engine.params import COARSE_RAIN_MM
    from wold.history.guard import BRITAIN
    from wold.sources.ground import SOIL_TEXTURE
    from wold.store import fetch

    with np.load(prepared) as z:
        g = {k: z[k] for k in z.files if k != "change"}
    f, (r, c) = fetch(BRITAIN, "open", store).fields, g["at"].T
    first, coarse = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("texture_first", "texture_coarsest"))
    named = np.array(SOIL_TEXTURE)[np.where(g["pr"].sum(1) > COARSE_RAIN_MM, coarse, first)]
    named = np.where(named == "unknown", "loam", named)
    i, k = rows(g, pan_nation.scotland(countries, g["at"]))
    print(f"{len(i)} fifths of {len(np.unique(i))} squares")
    KEPT.mkdir(parents=True, exist_ok=True)
    bits = np.array_split(np.arange(len(i)), 12)
    with ProcessPoolExecutor(CORES, initializer=start, initargs=(ranged, prepared, named)) as pool:
        for name in DRAWS:
            u = np.load(next(p for p in (Path(last) / f"{name}.npz", Path(whole) / f"{name}.npz") if p.exists()))["u"]
            for arm in ARMS:
                for seed in range(3):
                    path = KEPT / f"full-{name}.{arm.replace(' ', '_')}-{seed}.npz"
                    if path.exists():
                        continue
                    t = time.time()
                    with np.load(Path(last) / f"full-{name}-{seed}.npz") as z:
                        new = {a: z[a].copy() for a in z.files}
                    got, out = zip(*pool.map(part, [(arm, u, i[b], k[b], seed) for b in bits]), strict=True)
                    for a in new:
                        v = np.concatenate([q[a] for q in got])
                        if arm == "as now" and a == "deep":
                            print(f"  the same as saved within {np.abs(v - new[a][i, k]).max():.1e} m")
                        new[a][i, k] = v
                    np.savez_compressed(path, **new)
                    print(f"  {path.stem}: {time.time() - t:.0f} s, books out by {max(out):.1e} mm at most", flush=True)


def score(ranged, *paths):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    s, g, n = ws.setting(*paths)[1:4]
    spare, clay = (g["pr"] - g["sun"])[n].sum(1), s.known & (g["texture"][n] == "clay") & (g["kind"][n] == 5)
    for name in DRAWS:
        for arm in ARMS:
            good, first = [], None
            print(f"{name}, {arm}")
            for nation, on in (("England", s.england), ("Wales", s.wales)):
                for j, (lo, hi) in enumerate(BANDS):
                    q = clay & on & (spare >= lo) & (spare < hi)
                    v = []
                    for seed in range(3):
                        with np.load(KEPT / f"full-{name}.{arm.replace(' ', '_')}-{seed}.npz") as z:
                            b = z["deep"][n]
                        first = b if seed == 0 else first
                        v.append((100 * ((b >= 0.4).mean(1) * s.free)[q].mean(), 100 * (b >= 0.1).mean(1)[q].mean()))
                    deep, any_ = np.array(v).T
                    told = f"  {nation}, {lo} to {hi} mm, {q.sum()} squares: mapped {100 * s.deep[q].mean():.0f}, deep {deep.mean():.1f} ({deep.min():.1f} to {deep.max():.1f}), any bog {any_.mean():.0f}"
                    if j < 2:
                        a, b = RANGES[nation][j]
                        good.append(a <= deep.mean() <= b)
                        told += f"; range {a} to {b}: {'in' if good[-1] else 'OUT'}"
                    print(told)
            for nation, on in (("England", s.england), ("Wales", s.wales)):
                for text, q in (("cool enough for bog", g["tas"][n].max(1) <= 14.5), ("too warm", g["tas"][n].max(1) > 14.5)):
                    q = q & clay & on & (spare >= 1000) & (spare < 1500)
                    print(f"    {nation}, 1000 to 1500 mm, {text}, {q.sum()} squares: mapped {100 * s.deep[q].mean():.0f}, seed 0 deep {100 * ((first >= 0.4).mean(1) * s.free)[q].mean():.0f}")
            print(f"  {'PASSES' if all(good) else 'FAILS'} ({sum(good)} of 4)")


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last, what):
    if what == "grow":
        grow(ranged, prepared, store, countries, whole, last)
    else:
        score(ranged, prepared, rivals, out, store, countries, tenths)


if __name__ == "__main__":
    main(*sys.argv[1:])
