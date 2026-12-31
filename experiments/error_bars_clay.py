"""The clay's share of error_bars.yaml: how far the unknowns spread wold's wet days at 57 undrained places, which of them does it, and what the wells leave. Building wells, in copyright: no single place's value is told.

PATHS = WELLS STORE UNITS LINES as wet_layer.py. WOLD_RAW_PATH set, NUMBA_NUM_THREADS=1.
uv run python experiments/error_bars_clay.py grow PATHS OUT.npz N CORES      no well's days read
uv run python experiments/error_bars_clay.py read PATHS OUT.npz"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))
import wet_days as wd  # noqa: E402
import wet_layer as wl  # noqa: E402

INPUTS = {"leak": (0.05, 10.0, True), "depth": (0.25, 0.8, False), "ditch to ditch": (5.0, 500.0, True), "side": (0.09, 6.0, True), "thirst": (0.8, 1.2, False), "rain": (0.97, 1.08, False)}
SIDE = None


def values(u):
    return {k: lo * (hi / lo) ** x if ratio else lo + (hi - lo) * x for (k, (lo, hi, ratio)), x in zip(INPUTS.items(), np.asarray(u).T, strict=True)}


class Wells:
    def __init__(self, paths):
        wells, *rest = paths
        self.rows = [r for r in wd.wells(wells, True) if r["land_use"] != "wood" and r["kind"] != "wood"]
        self.s = wd.Side(self.rows, *rest)
        self.on = np.array([r["remark"] == "" for r in self.rows])
        self.at = np.array([self.s.at.index(r["place"]) for r in self.rows])
        self.here = np.unique(self.at[self.on])
        self.unit, self.square = wl.unit(self.s.drift, self.s.rock), self.s.square[self.here]
        self.layer = np.isin(self.unit[self.here], wl.TIGHT) & ~np.isin(self.s.land[self.here], ("riverbank", "floodplain"))

    def mean(self, v):
        return np.stack([v[self.on & (self.at == i)].mean(0) for i in self.here])

    def told(self, v):
        s, p, g = self.s, self.s.p, self.s.g
        try:
            q = wl.layered(p, self.unit, v["leak"], v["depth"])
            s.p = replace(q, slab_length=np.full(q.area.shape, v["ditch to ditch"]), slab_k=np.full(q.area.shape, v["side"]))
            s.g = g | {"pet": g["pet"] * v["thirst"], "pr": g["pr"] * v["rain"]}
            return self.mean(s.of(self.rows, s.days(**wl.HOW)[0]))
        finally:
            s.p, s.g = p, g


def start(paths):
    global SIDE
    SIDE = Wells(paths)


def one(u):
    return SIDE.told({k: float(x[0]) for k, x in values(u[None]).items()})


def design(n):
    """Saltelli's rows: two sets of draws, then the first with each input in turn from the second. Every row is an even draw by itself."""
    m = len(INPUTS)
    ab = qmc.Sobol(2 * m, seed=21).random(int(n))
    return np.concatenate([ab[:, :m], ab[:, m:], *(np.where(np.arange(m) == j, ab[:, m:], ab[:, :m]) for j in range(m))])


def grow(paths, out, n, cores):
    t, u = time.time(), design(n)
    with ProcessPoolExecutor(int(cores), initializer=start, initargs=(paths,)) as pool:
        y = np.stack(list(pool.map(one, u, chunksize=4)))
    np.savez_compressed(out, u=u, y=y)
    print(f"{len(u)} draws in {time.time() - t:.0f} s; mean days within 40 and 70 cm, 5 to 95 %: {np.percentile(y.mean(1), [5, 50, 95], 0).round().T.tolist()}")


def read(paths, out):
    w, z = Wells(paths), np.load(out)
    u, y, names = z["u"], z["y"], list(INPUTS)
    seen = w.mean(np.array([[float(r["days_within_40cm"]), float(r["days_within_70cm"])] for r in w.rows]))
    n, on, rng = len(u) // (len(names) + 2), w.layer, np.random.default_rng(0)
    print(f"{len(w.here)} places, {on.sum()} of them on the layer. Wells: {seen.mean(0).round()} days, on the layer {seen[on].mean(0).round()}")
    miss, days = np.abs(y - seen).mean(1), y.mean(1)
    for text, v in {"mean days": days, "mean miss": miss, "mean days on the layer": y[:, on].mean(1)}.items():
        for j, line in enumerate((40, 70)):
            a, b, m = v[:n, j], v[n : 2 * n, j], v[2 * n :, j].reshape(-1, n)
            of = lambda q: ((a[q] - m[:, q]) ** 2).mean(1) / 2 / np.var(np.r_[a[q], b[q]])  # noqa: B023, E731
            lo, hi = np.quantile([of(rng.integers(n, size=n)) for _ in range(300)], (0.05, 0.95), 0)
            first = (b * (m - a)).mean(1) / np.var(np.r_[a, b])
            print(f"  {text} within {line} cm: 5, 50, 95 %: {np.percentile(v[:, j], [5, 50, 95]).round()}; variance, first and total: " + "; ".join(f"{k} {first[i]:.2f}, {of(slice(None))[i]:.2f} ({lo[i]:.2f} to {hi[i]:.2f})" for i, k in enumerate(names)))
    best = miss.mean(1).argmin()
    amount = (np.abs(days - seen.mean(0)) <= 20).all(1)
    ok = amount & (miss.mean(1) <= miss.mean(1)[best] + 10)
    v = values(u)
    show = lambda k, q: "{:.2f}, {:.2f}, {:.2f}".format(*np.quantile(v[k][q], (0.05, 0.5, 0.95)))  # noqa: E731
    print(f"best draw misses by {miss[best].round()} days: " + ", ".join(f"{k} {v[k][best]:.2f}" for k in names))
    for text, q in {"mean days alone": amount, "days and miss": ok}.items():
        print(f"  {text}: {q.mean():.1%} left; 5, 50, 95 %: " + "; ".join(f"{k} {show(k, q)}" for k in names))
        r = np.corrcoef(u[q].T)
        print("    likeness between inputs: " + "; ".join(f"{names[i]} with {names[j]} {r[i, j]:+.2f}" for i in range(len(names)) for j in range(i) if abs(r[i, j]) > 0.15))
    for lo, hi in ((0.05, 0.3), (0.3, 1), (1, 3), (3, 10)):
        q = (v["leak"] >= lo) & (v["leak"] < hi)
        near = q & (miss.mean(1) <= miss.mean(1)[q].min() + 3)
        print(f"  leak {lo} to {hi}: {ok[q].mean():.0%} meet the marks; least mean miss {miss[q].mean(1).min():.0f} days, with ditch to ditch {np.median(v['ditch to ditch'][near]):.0f} m, side {np.median(v['side'][near]):.2f}")


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "grow":
        grow(a[:4], *a[4:])
    else:
        read(a[:4], a[4])
