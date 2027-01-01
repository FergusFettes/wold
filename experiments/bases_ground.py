"""Why so few of the 14 places hold a bog in wold: their own squares, as counts (bases_mark.yaml). Building bases only.

By SCRIPT=bases_ground.py, as bases_mark.py."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from bases_mark import OWN, TEN


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last):
    with np.load(prepared) as z:
        g = {k: z[k] for k in ("base", "base_place", "elevation", "slope", "kind", "free", "pr", "sun", "tas", "texture", "way", "tan")}
    sq, place = g["base"][:, OWN], np.unique(g["base_place"], return_inverse=True)[1]
    n = place.max() + 1
    print(f"{len(sq)} bases on {len(np.unique(sq))} squares; slope field {g['slope'].dtype}, kinds {dict(Counter(g['kind'][sq].tolist()))}")
    held, low = np.zeros((len(TEN), 3, n)), np.array([g["elevation"][sq][place == p].mean() < 50 for p in range(n)])
    near = held.copy()
    for a, k in enumerate(TEN):
        for j in range(3):
            with np.load(Path(last) / f"{k}-{j}.npz") as z:
                s = z["start"] > 0
            b = (s[np.maximum(sq, 0)].any(1)) & (sq >= 0)
            b9 = (s[np.maximum(g["base"], 0)].any(2) & (g["base"] >= 0)).any(1)
            held[a, j], near[a, j] = ([v[place == p].any() for p in range(n)] for v in (b, b9))
    share = held.mean((0, 1))
    print(f"places with bog on their own squares: in every run {(share == 1).sum()}, in none {(share == 0).sum()}, in some {((share > 0) & (share < 1)).sum()}; in the nine squares round them, middle run {np.median(near.sum(2)):.0f}")

    def own(f):
        return np.array([np.mean(f[sq][place == p]) for p in range(n)])

    cols = {"height": own(g["elevation"]), "slope, degrees": np.degrees(np.arctan(own(g["tan"]))), "rain": own(g["pr"].sum(1)), "rain less evaporation": own(g["pr"].sum(1) - g["sun"].sum(1)), "warmth": own(g["tas"].mean(1)), "carry (way / slope, km)": own(g["way"] / g["tan"]) / 1000, "drained ground share": own(g["free"]), "way to water, m": own(g["way"])}
    for name, pick in (("bog in half the runs or more", share >= 0.5), ("fewer", share < 0.5)):
        print(f"{name}: {pick.sum()} places, {(pick & low).sum()} under 50 m; " + "; ".join(f"{k} {np.median(v[pick]):.2f}" for k, v in cols.items()))
        print("   kinds of ground:", dict(Counter(g["kind"][sq][np.isin(place, np.flatnonzero(pick))].tolist())), "texture", dict(Counter(g["texture"][sq][np.isin(place, np.flatnonzero(pick))].tolist())))

    base = np.array([[r[sq].tolist() for r in g["slope"].T]])[0] if g["slope"].ndim > 1 else None
    if base is not None:
        print("slope of the fifths, flattest to steepest, places with bog and without:", *(np.round([np.median(v[np.isin(place, np.flatnonzero(pick))]) for v in base], 2) for pick in (share >= 0.5, share < 0.5)))

    with np.load(prepared) as z:
        every, rock = z["sampled"], z["kind"] == 5
    spare = g["pr"].sum(1) - g["sun"].sum(1)
    with np.load(Path(last) / "full-d0031-0.npz") as z, np.load(Path(last) / "full-d0083-0.npz") as y:
        bogs = {"d0031": z["start"] > 0, "d0083": y["start"] > 0}
    for lo, hi in ((600, 1000), (1000, 1500), (1500, 9000)):
        for t in ("clay", "clay_loam", "loam", "sandy_loam"):
            on = every & rock & (spare >= lo) & (spare < hi) & (g["texture"] == t)
            if on.sum() >= 20:
                print(f"hard rock, {lo} to {hi} mm to spare, {t}: {on.sum()} squares, slope {np.degrees(np.arctan(np.median(g['tan'][on]))):.1f}, ground with bog", ", ".join(f"{k} {v[on].mean():.0%}" for k, v in bogs.items()))


def widths(rivals):
    """Years over which the cores of one base began, if evenly, pooled; no base is told."""
    import csv

    import peat_dates

    with open(Path(rivals) / "checks/data/peat_bases_split.csv") as f:
        build = {(q["lon"], q["lat"]) for q in csv.DictReader(f) if q["part"] == "build"}
    cores = {}
    with open(peat_dates.file("peat-dates/gallego-sala2016-build.csv")) as f:
        for v in csv.DictReader(f):
            if (v["lon"], v["lat"]) in build:
                cores.setdefault((v["lon"], v["lat"]), []).append(float(v["age_cal_bp"]))
    many, rng = [np.array(v) for v in cores.values() if len(v) > 1], np.random.default_rng(1)

    def wide(groups):
        return np.sqrt(12 * sum(((v - v.mean()) ** 2).sum() for v in groups) / sum(len(v) - 1 for v in groups))

    drawn = [wide([many[i] for i in rng.integers(0, len(many), len(many))]) for _ in range(4000)]
    print(f"cores of one base, {len(many)} bases, {sum(map(len, many))} dates: begun evenly over {wide(many):.0f} years, {np.quantile(drawn, 0.05):.0f} to {np.quantile(drawn, 0.95):.0f} drawing bases again")
    print("cores a place, fewest to most:", sorted(Counter(k for k in map(len, cores.values())).items()))


if __name__ == "__main__":
    main(*sys.argv[1:])
    widths(sys.argv[3])
