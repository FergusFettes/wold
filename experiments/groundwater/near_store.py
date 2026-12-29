"""Water split at one line into near and far: how wrong can tomorrow still be? Synthetic; see near_store.yaml.

    uv run python experiments/groundwater/near_store.py [checks|pairs|bound|many]     all of them without a word
"""

import sys

import numpy as np
from clay_band import K0, LENGTH, uniform
from same_clock import D, Hill
from scipy.optimize import brentq, linprog, minimize_scalar
from scipy.special import erfc, erfcinv

REACH = np.sqrt(D)  # m, one diffusion length in a day
SPLITS = (0.5, 1.0, 2.0)  # boundary in diffusion lengths
HALVES = (1.0, 0.25)  # m, half widths of the pulses
GRIDS = (400, 800, 1600)


def kernel(x, t=1.0):
    """Share of water put at x that has left after t days: erfc and its images in the stream and the divide."""
    s = np.sqrt(4 * D * t)
    return sum((-1) ** m * (erfc((2 * m * LENGTH + x) / s) + erfc((2 * (m + 1) * LENGTH - x) / s)) for m in range(20))


def pulse(edges, centre, half):
    u = np.clip((edges - centre) / half, -1, 1)
    return np.diff(u + np.sin(np.pi * u) / np.pi) / 2


def split_bound(r, t=1.0):
    """Most that two starts with the same near and far water can differ, in shares of the water: all of it in the worse store, at that store's two ends."""
    return max(1 - kernel(r, t), kernel(r, t) - kernel(LENGTH, t))


def where(p, t=1.0):
    return brentq(lambda x: kernel(x, t) - p, 0, LENGTH, xtol=1e-12)


def checks():
    mass = low = 0.0
    seen = {}
    for n in GRIDS:
        h = Hill(uniform(K0), n)
        for half in HALVES:
            for c in SPLITS:
                r = c * REACH
                assert np.isclose(h.edges, r).any()
                inside = h.edges[1:] <= r + 1e-9
                shares = [pulse(h.edges, x, half) for x in (half, r - half, r + half, LENGTH - half)]
                assert max(abs(shares[k][inside].sum() - (k < 2)) for k in range(4)) < 1e-12
                for k, share in enumerate(shares):
                    for t in (0, 0.01, 0.1, 1, 10, 100, 1000):
                        left = h.left(share, t)
                        mass, low = max(mass, abs(left.sum() + h.out(share, t) - 1)), min(low, left.min())
                    seen[n, half, c, k] = h.out(share, 1.0)
        p, mid = h.reach(1.0), (h.edges[1:] + h.edges[:-1]) / 2
        print(f"  {n:5} cells: kernel off the images by at most {np.abs(p - kernel(mid)).max():.1e}")
    for a, b in ((400, 800), (800, 1600)):
        print(f"  {a} to {b} cells: pulses' drained shares move by at most {max(abs(seen[b, *k] - seen[a, *k]) for (n, *k) in seen if n == a):.1e}")
    print(f"  water made or lost, at most {mass:.1e} of the start; lowest cell {low:.1e}, unclipped")
    assert mass < 1e-7 and low > -1e-12

    # The bounds against a linear programme over every pair of starts on 100 cells.
    h = Hill(uniform(K0), 100)
    p, mid = h.reach(1.0), (h.edges[1:] + h.edges[:-1]) / 2
    for r in (5.0, 9.5, 20.0):
        i = np.searchsorted(h.edges, r)
        near = (mid < r).astype(float)
        print(f"  split at {r:4} m, 100 cells: programme {programme(p, [near, 1 - near]):.6f}, two ends {max(p[0] - p[i - 1], p[i] - p[-1]):.6f}")
        far = [near, 1 - near, near * mid, (1 - near) * mid]
        print(f"       with each store's centre: programme {programme(p, far):.6f}, chord {max(chord(p[:i], mid[:i]), chord(p[i:], mid[i:])):.6f}")


def programme(p, kept):
    n = p.size
    same = np.array([np.r_[k, -k] for k in kept])
    total = np.r_[np.ones(n), np.zeros(n)]
    got = linprog(-np.r_[p, -p], A_eq=np.vstack([same, total]), b_eq=np.r_[np.zeros(len(kept)), 1], method="highs")
    assert got.success
    return -got.fun


def chord(p, x):
    """The kernel is convex, so with water and centre known the ends of a store and a single point differ most."""
    return np.max(p[0] + (p[-1] - p[0]) * (x - x[0]) / (x[-1] - x[0]) - p)


def pairs():
    print("share drained in a day by a pulse at the stream, just inside, just outside, at the divide; gap inside, gap outside; what the kernel allows")
    h = Hill(uniform(K0), 1600)
    for c in SPLITS:
        r = c * REACH
        for half in HALVES:
            q = [h.out(pulse(h.edges, x, half), 1.0) for x in (half, r - half, r + half, LENGTH - half)]
            print(f"  split {r:4.0f} m, half width {half:4}  ", " ".join(f"{x:.4f}" for x in q), f"  {q[0] - q[1]:.4f} {q[2] - q[3]:.4f}  | {1 - kernel(r):.4f} {kernel(r) - kernel(LENGTH):.4f}")


def bound():
    z = 2 * erfcinv(0.5)
    print(f"semi-infinite: boundary at {z:.5f} diffusion lengths, {z * REACH:.4f} m; pairs differ by up to 0.5, so the best guess errs by 0.25")
    print("days; best boundary m, by the level and by search; most two starts can differ; error of the best guess; and with the split left at the one-day place")
    fixed = where((1 + kernel(LENGTH)) / 2)
    for t in (0.25, 1.0, 5.0, 10.0):
        level = where((1 + kernel(LENGTH, t)) / 2, t)
        found = minimize_scalar(lambda r, t=t: split_bound(r, t), bounds=(0.01, LENGTH - 0.01), method="bounded", options={"xatol": 1e-9})
        print(f"  {t:5} {level:8.4f} {found.x:8.4f} {split_bound(level, t):.5f} {split_bound(level, t) / 2:.5f} {split_bound(fixed, t) / 2:.5f}")
    for n in GRIDS:
        h = Hill(uniform(K0), n)
        p = np.r_[1, h.reach(1.0)]
        face = (p[1:-1] + p[2:]) / 2
        worst = np.maximum(1 - face, face - p[-1])
        i = worst.argmin()
        print(f"  {n:5} cells, boundary on a face: best at {h.edges[i + 1]:.4f} m, differ by {worst[i]:.5f}")


def count_centres(most):
    """Fewest stores, each with its water and centre kept, so that no pair differs by more than this. Each is made as long as it may be."""
    at, cuts = 0.0, []
    while True:
        def gap(end, at=at):
            x = np.linspace(at, end, 4001)
            return chord(kernel(x), x) - most

        if gap(LENGTH) <= 0:
            return len(cuts) + 1, cuts
        at = brentq(gap, at + 1e-6, LENGTH, xtol=1e-10)
        cuts.append(at)


def many():
    end = kernel(LENGTH)
    print(f"kernel at the divide {end:.3e}. Stores cut at equal steps of the kernel: stores, most a pair differs, best guess's error; boundaries m")
    for n in (1, 2, 3, 5, 9, 10, 11, 19, 20):
        cuts = [where(1 - i * (1 - end) / n) for i in range(1, n)]
        print(f"  {n:3} {(1 - end) / n:.5f} {(1 - end) / (2 * n):.5f}  ", " ".join(f"{x:.2f}" for x in cuts))
    ratio = 1.1 / 0.9
    print(f"within 10 % of what drains, whatever the start: {int(np.ceil(np.log(1 / end) / np.log(ratio)))} stores on this strip, no number on an endless one")
    print("water and centre of each store kept: most a pair may differ; stores; boundaries m")
    x = np.linspace(0, LENGTH, 200001)
    print(f"  one store differs by up to {chord(kernel(x), x):.4f}")
    def ends(r):
        low, high = np.linspace(0, r, 20001), np.linspace(r, LENGTH, 20001)
        return chord(kernel(low), low), chord(kernel(high), high)

    r = brentq(lambda r: ends(r)[0] - ends(r)[1], 5, 40, xtol=1e-10)
    print(f"  two stores, best boundary {r:.2f} m, differ by up to {max(ends(r)):.4f}; on the diffusion length, 10 m, {max(ends(10.0)):.4f}")
    for most in (0.10, 0.05):
        n, cuts = count_centres(most)
        print(f"  {most:.2f} {n}  ", " ".join(f"{c:.2f}" for c in cuts))
    print(f"  the kernel's least second difference is {np.diff(kernel(np.linspace(0, LENGTH, 2001)), 2).min():.1e}")


if __name__ == "__main__":
    ways = {"checks": checks, "pairs": pairs, "bound": bound, "many": many}
    for word in sys.argv[1:] or ways:
        ways[word]()
