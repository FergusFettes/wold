"""One rescoring of the 810 draws with a derived mark for dates (whole_dates.yaml). Paths as whole_last.py, whose LAST is used.

uv run --with scikit-learn python experiments/whole_dates.py {judge,full,verdict,early} PREPARED RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE WHOLE POINTS LAST"""

import csv
import sys
from pathlib import Path

import numpy as np
import whole_last as wl

LINE, KEYS = wl.LINE, wl.KEYS
DATES = {  # share met, %: middle and 5 % point, for all ground, the filter half and the test half (exp/leak-rivals a80ef0e)
    "the mark": ((62.7, 45.5), (66.2, 47.3), (59.2, 37.9)),
    "strict: no patches, no pockets": ((82.6, 73.3), (84.6, 77.5), (80.3, 65.6)),
    "hardest pick of spot": ((55.7, 38.5), (60.1, 41.2), (52.2, 30.9)),  # its middles, the mark's widths
}
MARK = "the mark"


def squares(v, ratio, h, by=MARK):
    """As whole_last.py, but for dates."""
    middle, least = DATES[by][h]
    z = 1.645 * np.maximum(middle - np.asarray(v["dates"], float), 0) / (middle - least)
    return wl.squares(v, ratio) | {"dates": np.where(np.isfinite(z), z**2, 9.0)}


def joint(v, ratio, h, by=MARK):
    return np.sum(list(squares(v, ratio, h, by).values()), 0)


def out(v, ratio, h, by=MARK):
    """Marks past their ends; for dates the end is the 5 % point, for place its floor."""
    return {k: q > (0 if k == "place" else 1.645**2 + 1e-9) for k, q in squares(v, ratio, h, by).items()}


def told(last, by=MARK):
    names, u, v, _, r = wl.kept(last)
    return names, u, v, r, [joint(v[h], r[h], h, by) for h in range(3)]


def best(last, by=MARK, many=3):
    """Those that pass the filter half and then the test half, by the filter's score; none from the third wave."""
    names, _, _, _, s = told(last, by)
    ok = (s[1] <= LINE) & (s[2] <= LINE) & ~np.char.startswith(names, "c")
    return [str(k) for k in names[np.flatnonzero(ok)[np.argsort(s[1][ok])]]][:many]


def judge(*a):
    for by in DATES:
        names, _, v, r, s = told(a[10], by)
        wave, n = np.array([k[0] for k in names]), [np.sum(list(out(v[h], r[h], h, by).values()), 0) for h in range(3)]
        print(f"{by}: " + " | ".join(f"{m} ({lo})" for m, lo in DATES[by]))
        for lab, q in {"first wave": wave == "a", "second": wave == "b", "fresh": wave == "d", "third, chosen on all ground": wave == "c"}.items():
            k, b = q & (s[1] <= LINE), q & (n[1] == 0)
            print(f"  {lab}, {q.sum()}: filter half keeps {k.sum()}, of them the test half passes {(s[2][k] <= LINE).sum()}; box keeps {b.sum()}, passes {(n[2][b] == 0).sum()}. Test half alone, all draws {(s[2][q] <= LINE).sum()}; whole sample joint {(s[0][q] <= LINE).sum()}, box {(n[0][q] == 0).sum()}; least joint {s[0][q].min():.1f}, filter {s[1][q].min():.1f}, test {s[2][q].min():.1f}")
        print("  pass both halves, by the filter's score: " + (", ".join(best(a[10], by, 99)) or "none"))
        for j in np.flatnonzero(s[1] <= LINE)[np.argsort(s[1][s[1] <= LINE])][:20]:
            bar = lambda h: ", ".join(f"{k} {q[j]:.1f}" for k, q in sorted(squares(v[h], r[h], h, by).items(), key=lambda e: -e[1][j])[:3])  # noqa: B023, E731
            print(f"    {names[j]}: whole {s[0][j]:.1f}; filter {s[1][j]:.1f}, most of it {bar(1)}; test {s[2][j]:.1f}, {bar(2)}")


def full(*a):
    wl.CORES, wl.best = 2, lambda last: best(last)
    wl.full(*a)


def verdict(*a):
    import whole_joint as wj
    import whole_range as wr

    t, last = wl.told(a), Path(a[10])
    read, halves, n, s = wr.whole(t, a[5], a[8]), wl.parted(t, a), t.n, t.s
    made = np.sort(wj.simulated() + np.random.default_rng(913).normal(size=1_000_000) ** 2)
    cut, w = np.where(s.scots, 0.5, 0.4)[:, None], (s.free * s.known)[:, None] * np.ones(5)
    for p in sorted([*last.glob("full-*.npz"), *last.glob("old-*.npz")]):
        z = np.load(p)
        v = read(z) | {"down": wl.middle(z["down"][n].ravel(), ((z["deep"][n] >= cut) * w).ravel())}
        both, text = halves(z), []
        for by in DATES:
            x = float(joint(v, None, 0, by))
            text.append(f"{by} {x:.1f} (chance {wj.chance(x, made):.3f}; past their ends: {', '.join(k for k, q in out(v, None, 0, by).items() if q) or 'none'}; halves {', '.join(f'{float(joint(q, wl.ratios(t, h), h, by)):.1f}' for h, q in enumerate(both, 1))})")
        print(f"  {p.stem}: " + ", ".join(f"{k} {v[k]:.2f}" for k in KEYS) + "; " + "; ".join(text))
        print("    most of it: " + " | ".join(f"{lab} " + ", ".join(f"{k} {float(q):.1f}" for k, q in sorted(squares(y, r, h).items(), key=lambda e: -e[1])[:3]) for lab, y, r, h in (("all", v, None, 0), ("filter", both[0], wl.ratios(t, 1), 1), ("test", both[1], wl.ratios(t, 2), 2))))


def early(*a):
    """peat_early.py's score: shares of 14 places begun by each age, wold's first bog on the squares the building bases lie on against the oldest base. Only sums are printed."""
    import peat_dates

    g, last = np.load(a[0]), Path(a[10])
    deal = {(q["lon"], q["lat"]): q for q in csv.DictReader(open(Path(__file__).parents[1] / "checks/data/peat_bases_split.csv")) if q["part"] == "build"}
    row = {tuple(v): j for j, v in enumerate(g["at"])}
    rows = []
    for v in csv.DictReader(open(peat_dates.file("peat-dates/gallego-sala2016-build.csv"))):
        if q := deal.get((v["lon"], v["lat"])):
            rows.append((row.get((1229 - int(float(q["y"])) // 1000, int(float(q["x"])) // 1000), -1), int(q["place"]), float(v["age_cal_bp"])))
    rows = [v for v in rows if v[0] >= 0]
    names = sorted({v[1] for v in rows})
    old = np.array([max(v[2] for v in rows if v[1] == n) for n in names])
    here = [np.unique([v[0] for v in rows if v[1] == n]) for n in names]
    print(f"{len(rows)} dates, {len(names)} places; oldest bases by 10,000, 8,000, 6,000, 4,000 years ago {[round(float(np.mean(old >= b)), 2) for b in (10000, 8000, 6000, 4000)]}; a gap of 0.49 comes by luck one time in twenty")
    for p in sorted([*last.glob("full-*.npz"), *last.glob("old-*.npz")]):
        start, text = np.load(p)["start"], []
        for lab, of in (("earliest fifth", np.max), ("middle fifth with bog", np.median)):
            first = np.array([max([of(x[x > 0]) for s in q if len(x := start[s]) and (x > 0).any()], default=0) for q in here])
            has = first > 0
            ages = np.r_[first[has], old]
            gaps = np.array([np.mean(first[has] >= b) - np.mean(old >= b) for b in ages])
            text.append(f"{lab}: bog in {has.sum()} places, begun {[round(float(np.mean(first[has] >= b)), 2) for b in (10000, 8000, 6000, 4000)]}, most too early {max(gaps.max(), 0):.2f}, too late {max(-gaps.min(), 0):.2f}; ahead by {np.median(first[has] - old[has]):+.0f} years in the middle")
        print(f"  {p.stem}: " + "; ".join(text))


if __name__ == "__main__":
    {"judge": judge, "full": full, "verdict": verdict, "early": early}[sys.argv[1]](*sys.argv[2:])
