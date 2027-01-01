"""The marks of whole_range.yaml judged together (its `joint`, set after round 9 was seen), and the chance of a score as high if the marks were right and their errors apart."""

import numpy as np

TWO = {"England": (1.4, 3.4), "Wales": (2.5, 4.5), "Scotland": (14.0, 28.0), "slope": (0.39, 0.87), "thinning": (0.10, 0.29)}
FLOOR = {"place": (0.0, 1.9), "dates": (60.0, 5.6)}  # floor, and the points that stand for half a width
NONE = 9.0  # squared misfit of what cannot be worked out, as there is no bog


def parts(v, ratio=None):
    """Squared misfit of each mark. `v`: value by mark, in its own unit. `ratio`: for a half, its own map over the whole map, by mark."""
    out = {}
    for k, (lo, hi) in TWO.items():
        r = (ratio or {}).get(k, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(np.asarray(v[k], float)) - np.log(lo * hi) / 2 - np.log(r)) / (np.log(hi / lo) / 2 / 1.645)
        out[k] = np.where(np.isfinite(z), z**2, NONE)
    for k, (lo, half) in FLOOR.items():
        z = np.minimum(np.asarray(v[k], float) - lo, 0) / (half / 1.645)
        out[k] = np.where(np.isfinite(z), z**2, NONE)
    return out


def score(v, ratio=None):
    return np.sum(list(parts(v, ratio).values()), 0)


def simulated(more=0, n=1_000_000):
    z = np.random.default_rng(912).normal(size=(n, len(TWO) + len(FLOOR) + more))
    return np.sort((z[:, : len(TWO)] ** 2).sum(1) + (np.minimum(z[:, len(TWO) :], 0) ** 2).sum(1))


def chance(x, made):
    return 1 - np.searchsorted(made, x) / len(made)
