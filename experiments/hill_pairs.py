"""Rules for the gust on hills, beside pairs of German stations (hill_pairs.yaml).

uv run python experiments/hill_pairs.py FOLDER build         fits the rules and picks one
uv run python experiments/hill_pairs.py FOLDER test          scores them on the half kept shut
FOLDER holds zips/ (DWD daily climate files), usable.json and stations.csv (hill_terrain.py)."""

import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares

HERE = Path(__file__).parent
SPEC = yaml.safe_load((HERE / "hill_pairs.yaml").read_text())
SHAKE = 3 / np.log(10 / 0.05)  # gust over mean, less one, on open flat ground at 10 m (EN 1991-1-4, UK form)


def mast(h):
    """The gust at mast height over the gust at 10 m, on open ground."""
    return (np.log(np.asarray(h, float) / 0.05) + 3) / (np.log(10 / 0.05) + 3)


def shape(lift, a=2.0, low=0.0, top=0.6):
    """The hill adds the same speed to the gust as to the mean. 2 x lift is Taylor and Lee's 2 h/L on a ridge; 0.6 is EN 1991-1-4's cap."""
    return (np.clip(a * lift, low, top) + 1 + SHAKE) / (1 + SHAKE)


RULES = {  # parameters start at the published value; each takes z, base, lift
    "site altitude, 0.001": ((), lambda z, b, s: 1 + 0.001 * z),
    "nothing": ((), lambda z, b, s: np.ones_like(z)),
    "site altitude, fitted": ((0.001,), lambda z, b, s, p: 1 + p * z),
    "code: foot + shape": ((), lambda z, b, s: (1 + 0.001 * b) * shape(s)),
    "foot fitted + shape": ((0.001,), lambda z, b, s, p: (1 + p * b) * shape(s)),
    "same, cap 1.2": ((0.001,), lambda z, b, s, p: (1 + p * b) * shape(s, top=1.2)),
    "shape alone": ((), lambda z, b, s: shape(s)),
    "shape alone, cap 1.2": ((), lambda z, b, s: shape(s, top=1.2)),
    "foot + shape, both fitted": ((0.001, 2.0), lambda z, b, s, p, q: (1 + p * b) * shape(s, q)),
    "same, with shelter": ((0.001, 2.0), lambda z, b, s, p, q: (1 + p * b) * shape(s, q, -0.5)),
}


def gusts(folder: Path, i: str) -> dict[int, float]:
    """Highest gust of each winter, October to March, by the year it starts, taken to 10 m."""
    path = next(p for p in (folder / "zips").iterdir() if p.name[14:19] == i)
    use = {int(k): v for k, v in MASTS[i].items()}
    top = {}
    with zipfile.ZipFile(path) as z, z.open(next(m for m in z.namelist() if m.startswith("produkt"))) as f:
        head = [c.strip() for c in f.readline().decode("latin-1").split(";")]
        k, d = head.index("FX"), head.index("MESS_DATUM")
        for line in f:
            r = line.split(b";")
            y, m, g = int(r[d][-8:-4]), int(r[d][-4:-2]), float(r[k])
            w = y - (m <= 3)
            if (m >= 10 or m <= 3) and g > -900 and w in use:
                top[w] = max(top.get(w, 0.0), g)
    return {w: g / float(mast(use[w])) for w, g in top.items()}


def fifty(x):
    """50-year value by L-moments, and the Gumbel scale over it."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    l2 = 2 * (np.arange(n) * x).sum() / (n * (n - 1)) - x.mean()
    a = l2 / np.log(2)
    g = x.mean() - 0.5772 * a + a * 3.902
    return g, a / g


def main(folder: Path, half: str):
    at = {r["id"]: r for r in csv.DictReader(open(folder / "stations.csv")) if r["half"] in (half, "both")}
    MASTS.update({s["id"]: s["mast"] for s in json.loads((folder / "usable.json").read_text())})
    g = {i: gusts(folder, i) for i in at}
    col = lambda i, k: float(at[i][k])  # noqa: E731
    rows = []
    for i, r in at.items():
        mid, fif = [], []
        for q in r["mates"].split():
            both = sorted(g[i].keys() & g[q].keys())
            mid.append(np.median([np.log(g[i][w] / g[q][w]) for w in both]))
            fif.append(np.log(fifty([g[i][w] for w in both])[0] / fifty([g[q][w] for w in both])[0]))
        rows.append((i, r["kind"], r["group"], r["mates"].split(), float(np.mean(mid)), float(np.mean(fif)), fifty(list(g[i].values()))[1]))
    three = lambda i: (np.array(col(i, "z")), np.array(col(i, "base")), np.array(col(i, "lift")))  # noqa: E731
    said = lambda f, p, i, mates: np.log(f(*three(i), *p)) - np.mean([np.log(f(*three(q), *p)) for q in mates])  # noqa: E731
    seen = np.array([r[4] for r in rows])
    kind = np.array([r[1] for r in rows])
    fit = kind != "lowland"
    saved = folder / "fitted.json"
    pars = {} if half == "build" else json.loads(saved.read_text())
    off, held = {}, {}
    for name, (start, f) in RULES.items():
        miss = lambda p, on: np.array([said(f, p, r[0], r[3]) - r[4] for r, k in zip(rows, on, strict=True) if k])  # noqa: B023, E731
        if half == "build" and start:
            solve = lambda on: least_squares(lambda p: miss(p, on), start, x_scale=np.abs(start)).x  # noqa: B023, E731
            pars[name] = solve(fit).tolist()
            cv = []
            for h in sorted({r[2] for r in rows if r[1] != "lowland"}):
                out = np.array([r[2] == h for r in rows]) & fit
                cv += list(miss(solve(fit & ~out), out))
            held[name] = np.array(cv)
        off[name] = miss(pars.get(name, ()), np.ones(len(rows), bool))
        held.setdefault(name, off[name][fit])
    if half == "build":
        saved.write_text(json.dumps(pars, indent=1))
    print(f"{half}: gust at the station over its lowland neighbours, both at 10 m; then rule over measured, less one")
    names = list(RULES)
    for r, *o in sorted(zip(rows, *(off[n] for n in names), strict=True), key=lambda t: (t[0][1], -col(t[0][0], "z"))):
        if r[1] != "lowland":
            print(f"{r[1]:7s} {at[r[0]]['name'][:20]:20s} {col(r[0], 'z'):5.0f} {col(r[0], 'base'):5.0f} {col(r[0], 'lift'):5.2f}  x{np.exp(r[4]):.2f} (50-year x{np.exp(r[5]):.2f}, spread {r[6]:.3f})  "
                  + " ".join(f"{np.exp(e) - 1:+5.0%}" for e in o))
    print(f"\nlowland against lowland: scatter {np.std(seen[~fit]):.3f} (n={np.sum(~fit)}), spread of yearly gusts {np.median([r[6] for r in rows if r[1] == 'lowland']):.3f}; hills {np.median([r[6] for r in rows if r[1] == 'hill']):.3f}")
    print(f"{'rule':28s} rms, left out   rms    hills: rms   mean     above 700 m: mean")
    high = np.array([k == "hill" and col(r[0], "z") > 700 for r, k in zip(rows, kind, strict=True)])
    for n in names:
        o = off[n]
        q = lambda v: np.sqrt(np.mean(v**2))  # noqa: E731
        print(f"{n:28s} {q(held[n]):8.3f} {q(o[fit]):11.3f} {q(o[kind == 'hill']):9.3f} {o[kind == 'hill'].mean():+9.3f} {o[high].mean():+12.3f}    {[round(x, 5) for x in pars.get(n, [])]}")


MASTS: dict[str, dict] = {}
if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
