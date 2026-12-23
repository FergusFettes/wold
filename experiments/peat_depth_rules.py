"""Three rules for the depth of peat (peat_depth.yaml).

uv run python experiments/peat_depth_rules.py STORE build|test"""

import sys

import numpy as np
from peat_depth_build import ground
from peat_probes import OUT, middle, weights
from scipy.spatial import cKDTree

THIN, LOW, FADES = 0.1, 10, np.r_[2, 3, 4, 6, 8, 12, 20, 40]


def kinds(g) -> np.ndarray:
    return np.where(g["elevation"] < LOW, 0, np.where(g["mapped"], 1, 2))


def ratio(z, says, short):
    r = np.exp(np.abs(np.log(says / z)))
    return np.where(short & (says >= z), 1.0, r)


def fit(rule, z, w, g):
    kind, most = kinds(g), np.array([middle(z, w)] * 3)
    if rule == "A":
        return most, None
    fades = FADES if rule == "C" else [None]
    best = None
    for s in fades:
        shape = fade(s, g, kind)
        numbers = np.array([middle((z / shape)[kind == k], w[kind == k]) if (kind == k).any() else most[k] for k in range(3)])
        miss = middle(np.abs(np.log(numbers[kind] * shape / z)), w)
        if best is None or miss < best[0]:
            best = miss, numbers, s
    return best[1:]


def fade(s, g, kind):
    return np.ones(len(kind)) if s is None else np.where(kind == 0, 1.0, np.exp(-g["slope"] / s))


def say(numbers, s, g):
    return numbers[kinds(g)] * fade(s, g, kinds(g))


def main(store: str, part: str) -> None:
    d = np.load(OUT)

    def take(k):
        on = (d["part"] == k) & (d["depth"] >= THIN)
        return d["depth"][on], weights(d, on), ground(store, d["x"][on], d["y"][on]), ~d["bottom"][on], d["square"][on], np.c_[d["x"], d["y"]][on]

    z, w, g, short, sq, p = build = take(1)
    pick = lambda g, q: {k: v[q] for k, v in g.items()}  # noqa: E731
    if part == "test":
        z, w, g, short, sq, p = take(2)
    print(part, len(z), "probes,", len(set(sq)), "squares of 10 km,", round(w.sum()), "of 1 km; kinds low, hill peat, rest:", np.round(np.bincount(kinds(g), w, 3), 1))
    for rule in "ABC" if part == "build" else "AB":
        numbers, s = fit(rule, build[0], build[1], build[2])
        if part == "test":
            says = say(numbers, s, g)
        else:
            says = np.empty(len(z))
            for q in set(sq):
                says[sq == q] = say(*fit(rule, z[sq != q], w[sq != q], pick(g, sq != q)), pick(g, sq == q))
        r, e = ratio(z, says, short), np.where(short & (says >= z), 0, np.abs(says - z))
        by = " ".join(f"{middle(r[kinds(g) == k], w[kinds(g) == k]):.2f}" if (kinds(g) == k).any() else "-" for k in range(3))
        print(f"{rule} numbers {np.round(numbers, 2)} fade {s}: ratio {middle(r, w):.2f}, error {middle(e, w):.2f} m, within a factor of 2 {np.average(r < 2, weights=w):.2f}; ratio by kind {by}")
    pairs = cKDTree(p[~short]).query_pairs(1000, output_type="ndarray")
    a, b = z[~short][pairs[:, 0]], z[~short][pairs[:, 1]]
    far = np.hypot(*(p[~short][pairs[:, 0]] - p[~short][pairs[:, 1]]).T) >= 200
    _, which, n = np.unique(sq[~short][pairs[far, 0]], return_inverse=True, return_counts=True)
    print(f"two probes 200 m to 1 km apart, {len(n)} squares: ratio {middle(np.exp(np.abs(np.log(a / b)))[far], 1 / n[which]):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
