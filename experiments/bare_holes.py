"""Do slope and land use in the surveyors' own logs tell bare from thin and deep peat on cold wet hills, and does wold? (bare_holes.yaml). Grows nothing.

By SCRIPT=bare_holes.py, as bases_mark.py, then WHAT LANDIS LAND (leak/2's land.npz, its peat.npz and soils.npz beside it):
count  holes by slope and land use as logged. Reads no depth
tell   the depths beside both, and beside what wold foretells
Soil data (c) Cranfield University (LandIS), Open Licence; only for looking."""

import contextlib
import io
import sys
from collections import Counter

import cold_wales as cw
import hill_peat
import numpy as np
import thin_top as tt

MIDDLE = {"03": 1.5, "07": 5, "11": 9, "15": 13, "25": 20, "90": 30}  # degrees, the middle of each class logged
MOOR = ("rough grazing", "upland heath", "montane")  # never under improved grass when logged. "bog" is told apart, as the name is given for the peat
CLASSES = ("bare", "thin", "deep")


def logged(paths, landis, land):
    """Holes of cold_wales.py's `look` with a slope and a land use: place, nation, both logs, wold's share there, whether it was grown there."""
    with contextlib.redirect_stdout(io.StringIO()):
        of = cw.squares(paths, land)
    site = {r["AUGERID"]: r for r in hill_peat.rows(landis, "AUGERsite", "build")}
    out = []
    for nation, v in of.items():
        for h in cw.places(landis, "AUGER", v):
            r = site[h[0]]
            out.append({"id": h[0], "x": h[1], "y": h[2], "nation": nation, "wold": (h[3] + h[4]) / 2, "grown": h[5], "named": h[7], "slope": str(r["SLOPE"]), "use": str(r["LANDUSE"]).strip().lower()})
    return out


def count(paths, landis, land):
    h = logged(paths, landis, land)
    for n in ("Wales", "England"):
        print(n, "slope", Counter(a["slope"] for a in h if a["nation"] == n).most_common())
        print(n, "use", Counter(a["use"] for a in h if a["nation"] == n).most_common())


def depths(h, landis):
    peat, seen = {}, set()
    for r in hill_peat.rows(landis, "AUGERprofile", "build"):
        if r["LOWER_DEPTH"] is not None and r["UPPER_DEPTH"] is not None:
            seen.add(r["AUGERID"])
            if "peat" in (r["TEXTURE"] or "").lower():
                peat[r["AUGERID"]] = peat.get(r["AUGERID"], 0) + r["LOWER_DEPTH"] - r["UPPER_DEPTH"]
    h = [a for a in h if a["id"] in seen or a["named"]]
    return h, np.array([2 if peat.get(a["id"], 0) >= 40 or a["named"] else 1 if peat.get(a["id"], 0) >= 10 else 0 for a in h])


def spread(b, of, rng, many=2000):
    u, w = np.unique(b, return_inverse=True)
    got = [of(np.repeat(np.arange(len(b)), np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[w])) for _ in range(many)]
    return np.nanquantile(got, (0.05, 0.95))


def table(name, c, b, rng):
    if len(c) < 20:
        return print(f"  {name}: {len(c)} holes, too few")
    line = []
    for k, text in enumerate(CLASSES):
        lo, hi = spread(b, lambda q, k=k: (c[q] == k).mean(), rng)
        line.append(f"{text} {100 * (c == k).mean():.0f} % ({100 * lo:.0f} to {100 * hi:.0f})")
    print(f"  {name}: {len(c)} holes, {len(np.unique(b))} blocks: " + ", ".join(line))


def skill(x, y, b, rng):
    """Mean foretold chance in holes that have it less that in holes that have not, points, foretold on blocks left out."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    guess = np.zeros(len(y))
    for a, t in GroupKFold(10).split(x, groups=b):
        guess[t] = LogisticRegression(C=1.0, max_iter=2000).fit(x[a], y[a]).predict_proba(x[t])[:, 1]
    gap = lambda q: 100 * (guess[q][y[q]].mean() - guess[q][~y[q]].mean())  # noqa: E731
    lo, hi = spread(b, gap, rng)
    return f"{gap(np.arange(len(y))):.1f} points ({lo:.1f} to {hi:.1f})"


def tell(paths, landis, land):
    rng = np.random.default_rng(2001)
    h, c = depths(logged(paths, landis, land), landis)
    col = lambda k: np.array([a[k] for a in h])  # noqa: E731
    nation, slope, use, wold, grown = (col(k) for k in ("nation", "slope", "use", "wold", "grown"))
    b = cw.ground([(0, a["x"], a["y"]) for a in h], 5)
    wild, keep = np.isin(use, MOOR), np.isin(slope, list(MIDDLE)) & (use != "not recorded") & (use != "none")
    hot = lambda v: np.column_stack([v == k for k in np.unique(v)]).astype(float)  # noqa: E731
    sets = {"slope": hot(slope), "land use": hot(use), "both": np.hstack([hot(slope), hot(use)])}
    for who, on in (("both nations", np.ones(len(h), bool)), ("Wales", nation == "Wales"), ("England", nation == "England")):
        print(who)
        table("all", c[on], b[on], rng)
        for k in MIDDLE:
            table(f"slope to {k}", c[on & (slope == k)], b[on & (slope == k)], rng)
        table("rough grazing and moor", c[on & wild], b[on & wild], rng)
        gap = lambda q, on=on: 100 * ((c[q] == 0)[on[q] & ~wild[q] & keep[q] & (use[q] != "bog")].mean() - (c[q] == 0)[on[q] & wild[q]].mean())  # noqa: E731
        print("  bare elsewhere less bare on moor, 'bog' left out: {:+.0f} points ({:+.0f} to {:+.0f})".format(gap(np.arange(len(c))), *spread(b, gap, rng)))
        table("all other use", c[on & ~wild & keep], b[on & ~wild & keep], rng)
        for k, n in Counter(use[on]).most_common(6):
            table(k, c[on & (use == k)], b[on & (use == k)], rng)
        for k in ("03", "07", "11"):
            table(f"rough and moor, slope to {k}", c[on & wild & (slope == k)], b[on & wild & (slope == k)], rng)
        for name, x in sets.items():
            q = on & keep
            print(f"  {name} tells bare from peaty by {skill(x[q], c[q] == 0, b[q], rng)}")
            if name == "land use":
                print(f"  land use, holes called bog left out, tells bare from peaty by {skill(x[q & (use != 'bog')], c[q & (use != 'bog')] == 0, b[q & (use != 'bog')], rng)}")
            q &= c > 0
            print(f"  {name} tells deep from thin by {skill(x[q], c[q] == 2, b[q], rng)}")
            q = on & keep & wild
            if name == "slope":
                print(f"  on rough and moor, slope tells bare from peaty by {skill(x[q], c[q] == 0, b[q], rng)}")
    print("what wold foretells, % deep, at holes bare, thin, deep")
    s, g, n, on, share, like, _, runs = tt.setting(paths, land)
    at = {tuple(int(a) for a in v): i for i, v in enumerate(s.g.at)}
    fifth = np.mean([r["deep"][n] >= 0.4 for d in tt.DRAWS for r in runs[d]], 0) * s.free[:, None]
    steep = np.where(g["there"][n], np.degrees(np.arctan(g["slope"][n])), np.nan)
    own = np.full(len(h), np.nan)
    for j, a in enumerate(h):
        i = at.get(tuple(int(v) for v in hill_peat.squares(a["x"], a["y"])))
        if a["grown"] and a["slope"] in MIDDLE and np.isfinite(steep[i]).any():
            own[j] = fifth[i, np.nanargmin(abs(steep[i] - MIDDLE[a["slope"]]))]
    for who, k in (("both", np.ones(len(h), bool)), ("Wales", nation == "Wales"), ("England", nation == "England")):
        for name, v, q in (("by square", wold, k), ("by square, only where wold was grown", wold, k & grown), ("by the fifth nearest the logged slope, where grown", own, k & np.isfinite(own))):
            if min(((c == j) & q).sum() for j in range(3)) < 5:
                print(f"  {who}, {name}: {[int(((c == j) & q).sum()) for j in range(3)]} holes, too few")
                continue
            i, r = np.flatnonzero(q), {}
            for text, hi_, lo_ in (("deep less bare", (2,), (0,)), ("peaty less bare", (1, 2), (0,))):
                gap = lambda t, hi_=hi_, lo_=lo_: 100 * (v[i[t]][np.isin(c[i[t]], hi_)].mean() - v[i[t]][np.isin(c[i[t]], lo_)].mean())  # noqa: E731
                r[text] = gap(np.arange(len(i))), *spread(b[i], gap, rng)
            d = r["deep less bare"]
            verdict = "skill" if d[0] >= 10 and d[1] > 0 else "none" if d[2] < 10 else "unclear"
            print(f"  {who}, {name}: " + ", ".join(f"{t} {100 * v[q & (c == j)].mean():.0f} ({(q & (c == j)).sum()})" for j, t in enumerate(CLASSES)) + "; " + "; ".join(f"{t} {a:+.0f} ({lo:+.0f} to {hi:+.0f})" for t, (a, lo, hi) in r.items()) + f": {verdict}")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"count": count, "tell": tell}[a[10]](a[:10], *a[11:13])
