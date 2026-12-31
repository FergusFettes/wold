"""Are the levels that turn before wold's soil lets go only an effect of its evaporation by warmth? (sun_wells.yaml). The measure is deep_late.py's, the wells and marks' grounds early_soil.py's.

WOLD_RAW_PATH must hold HadUK-Grid's averages of warmth, its daily range, sun, damp and wind. early_soil.py's flow, score and after come first.
uv run python experiments/sun_wells.py flow      # soil outflow by the sun, kept in out/early-soil beside the others. No level
uv run python experiments/sun_wells.py amounts   # thirst and water out of the soil, mm a month. No level
uv run python experiments/sun_wells.py made      # can the measures tell sun from warmth at these wells? Made-up levels
uv run python experiments/sun_wells.py score     # the wells: delay, fit, and the days of highest and lowest water apart
uv run python experiments/sun_wells.py pairs     # one arm less another
uv run python experiments/sun_wells.py deeper    # deep_late.py's own question again, by the sun"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import deep_late as D
import early_soil as E

E_FILE, OUT = E.__file__, E.OUT
AIR = {"sun": ("sun", 0.0, 1.0), "sun, passes": ("sun", 2.0, 1.0), "sun, less": ("sun", 0.0, E.SHARE), "Makkink": ("Makkink", 0.0, 1.0), "Makkink, less": ("Makkink", 0.0, E.SHARE)}
SHOWN = ("now", "less, all year", "crops", "sun", "sun, passes", "sun, less", "Makkink", "Makkink, less")
DUTCH_ONLY = ("Makkink", "Makkink, less")


def english_sun():
    """Evaporation by the sun over by warmth at each English well, average months of 1981 to 2010, (wells, 12). Years depart from the average as they did."""
    from wold.grid import Grid
    from wold.sources import Raw
    from wold.sources.climate import sunny

    at = {r["id"]: r for r in csv.DictReader(open(D.ROOT / "checks/data/wells.csv"))}
    d = np.load(D.ROOT / "checks/data/wells.npz")
    on = np.array([at[i]["part"] == "build" for i in d["id"]])
    x, y = (np.array([float(at[i][k]) for i in d["id"][on]]) for k in ("x", "y"))
    row, col = (1229 - y // 1000).astype(int), (x // 1000).astype(int)
    up = np.zeros((1230, 660))
    up[row, col] = d["cell_height"][on]
    sun = sunny(Raw.default(download=False), Grid("EPSG:27700", 1000.0, 0, 0, 660_000, 1_230_000), up)
    i, j = np.nonzero(np.isfinite(sun).all(-1))
    far, near = cKDTree(np.c_[i, j]).query(np.c_[row, col])  # one well by the sea stands on a square the grids leave out
    if far.max() > 3:
        raise ValueError("a well over 3 km from any sun")
    return sun[i[near], j[near]] / d["pet"][on]


def one(name, arm):
    air, power, thirst = AIR[arm]
    E.AFTER[arm] = (power, thirst)
    if name == "england":
        E.AFTER[arm] = (power, thirst * english_sun())
    else:
        sys.path.insert(0, str(D.DUTCH / "experiments"))
        import dutch_table as t
        import table_first as f

        plain = t.load

        def load():
            d = plain()
            return d | {"pet": f.by_sun(d["x_rd"], d["y_rd"], d["ground_m_nap"]) if air == "sun" else d["ev"]}

        t.load = load
    E.one(name, arm)
    if name == "england":
        z = dict(np.load(OUT / arm / "england.npz"))
        np.savez(OUT / arm / "england.npz", **z | {"pet": z["pet"] * english_sun()[:, None]})


def flow():
    E.__file__ = __file__
    E.side_by_side([("one", n, a) for a in AIR for n in E.ALL if not (a in DUTCH_ONLY and n == "england")])
    for a in DUTCH_ONLY:  # so that the wells stand in the same order; never shown
        (OUT / a / "england.npz").write_bytes((OUT / "sun" / "england.npz").read_bytes())


def wave(y, ok):
    """Days of the year on which a series stands highest and lowest, by two waves and a line through the months marked."""
    t = np.arange(len(y))
    base = lambda t: [f(2 * np.pi * k * t / 12) for k in (1, 2) for f in (np.cos, np.sin)]  # noqa: E731
    a = np.column_stack([np.ones(len(t)), t / len(t), *base(t + 0.5)])
    w = np.linalg.lstsq(a[ok], y[ok], rcond=None)[0][2:]
    day = np.arange(0, 12, 12 / 365)
    v = np.column_stack(base(day)) @ w
    return np.argmax(v), np.argmin(v)


def turns(q, y):
    """Days by which the level's highest and lowest water come after those of the best store that waits for nothing, by the same months."""
    ok = np.isfinite(y)
    t = np.arange(len(y))[ok]
    hat = np.linalg.qr(np.column_stack([np.ones(len(t)), t]))[0]
    clean = lambda v: v - (v @ hat) @ hat.T  # noqa: E731
    s = D.months_of(D.stores(q), 0)
    x, yy = clean(s[:, ok]), clean(y[ok])
    best = s[np.argmax(x @ yy / np.sqrt((x**2).sum(1)))]
    return [(a - b + 182) % 365 - 182 for a, b in zip(wave(y, ok), wave(best, ok), strict=True)]


def fits(arm):
    rows = E.rows_of(arm)
    if arm in AIR:
        np.save(OUT / f"fit {arm}.npy", [D.fitted(r["q"], r["y"]) for r in rows])
    np.save(OUT / f"turns {arm}.npy", [turns(r["q"], r["y"]) for r in rows])


def tell(rows, f, turned, base="now"):
    square = np.array([r["square"] for r in rows])
    for name, q in E.parts(rows, f[base][:, 2]).items():
        print(f"\n{name}: {q.sum()} wells, {len(set(square[q]))} squares")
        for a in f:
            if a in DUTCH_ONLY and "Dutch" not in name:
                continue
            show = lambda v, n=1: ("{:+.0f} ({:+.0f} to {:+.0f})" if n else "{:+.3f} ({:+.3f} to {:+.3f})").format(*E.middle(v[q], square[q]))  # noqa: E731, B023
            print(f"   {a:15s} delay {show(f[a][:, 0])} d; told {np.median(f[a][q, 2]):.3f}, less {base}'s {show(f[a][:, 2] - f[base][:, 2], 0)}, less warmth 0.71's {show(f[a][:, 2] - f['less, all year'][:, 2], 0) if 'less, all year' in f else '-'}; highest {show(turned[a][:, 0])}, lowest {show(turned[a][:, 1])} d after")


def score():
    E.__file__ = __file__
    E.side_by_side([("fits", a) for a in SHOWN])
    tell(E.rows_of("now"), *({a: np.load(OUT / f"{k} {a}.npy") for a in SHOWN} for k in ("fit", "turns")))


def pairs():
    """One arm less another, well by well, in share told."""
    rows = E.rows_of("now")
    square, f = np.array([r["square"] for r in rows]), {a: np.load(OUT / f"fit {a}.npy")[:, 2] for a in SHOWN}
    ground = E.parts(rows, f["now"])
    for a, b in (("sun, less", "sun"), ("sun, passes", "sun"), ("Makkink", "sun"), ("Makkink, less", "Makkink"), ("crops", "sun, passes"), ("sun, passes", "less, all year")):
        print(f"{a} over {b}:", "; ".join(f"{n} {'{:+.3f} ({:+.3f} to {:+.3f})'.format(*E.middle((f[a] - f[b])[q], square[q]))}, better at {np.mean((f[a] - f[b])[q] > 0):.2f}" for n, q in ground.items() if n in ("Dutch sand", "chalk under 5 m", "chalk deeper", "sandstone") and not (a in DUTCH_ONLY and "Dutch" not in n)))


def deeper_one(arm):
    """deep_late.py's question again on one arm's outflow, Dutch sand and chalk: days of delay a metre. As it is, with plants let draw on the table, and with no delay or 5 days a metre planted."""
    rows, f = E.rows_of(arm), np.load(OUT / f"fit {arm}.npy")
    ground = D.groups(rows)
    for name in ("Dutch sand",) if arm in DUTCH_ONLY else ("Dutch sand", "chalk"):
        on = np.flatnonzero(ground[name] & (f[:, 2] >= D.FIT))
        mine = [rows[i] for i in on]
        depth, over, square = (np.array([r[k] for r in mine]) for k in ("depth", "over", "square"))
        say = lambda late: D.show(D.slope(np.array(late), depth, over, square, 300))  # noqa: E731, B023
        bins = [(a, b, np.median(f[on, 0][(depth >= a) & (depth < b)])) for a, b in ((-9, 0.75), (0.75, 1.25), (1.25, 2), (2, 5)) if ((depth >= a) & (depth < b)).sum() >= 5]
        print(f"{arm}, {name}, {len(on)} wells: {say(f[on, 0])}; plants let draw {say([D.drawn_on(r['q'], r['pet'], r['y'])[0] for r in mine])}; delay by depth", [f"{a} to {b} m {v:+.0f}" for a, b, v in bins])
        for rate in (0.0, 5.0):
            for seed in (1, 2, 3):
                y = D.world(mine, "divide", rate, seed, np.clip(1 - f[on, 2], 0.05, 0.7))
                print(f"   planted {rate:.0f}: {say([D.fitted(r['q'], v)[0] for r, v in zip(mine, y, strict=True)])}")


def deeper():
    E.__file__ = __file__
    E.side_by_side([("deeper_one", a) for a in ("now", "sun", "sun, passes", "Makkink")])


def amounts():
    base = E.rows_of("now")
    ground = E.parts(base, np.load(OUT / "told.npy"))
    for a in SHOWN:
        rows = E.rows_of(a)
        for name, q in ground.items():
            if name in ("Dutch sand", "chalk under 5 m", "chalk deeper", "sandstone") and not (a in DUTCH_ONLY and "Dutch" not in name):
                want, out = (np.mean([r[k].reshape(-1, 12).mean(0) for r, z in zip(rows, q, strict=True) if z], 0) for k in ("pet", "q"))
                angle = np.angle((out * np.exp(2j * np.pi * (np.arange(12) + 0.5) / 12)).sum()) * 365 / 2 / np.pi % 365
                print(f"{name:16s} {a:15s} thirst before any cut {want.sum():4.0f}, July to December {want[6:].sum() / want.sum():.2f}; out of the soil {out.sum():4.0f} mm a year, middle of its season day {angle:3.0f}", out.round().astype(int).tolist())


def made_one(truth, seed):
    told = np.load(OUT / "told.npy")
    keep = told >= D.FIT
    flows = {a: E.rows_of(a) for a in ("now", "less, all year", "sun")}
    y = D.world(flows[truth], "divide", 0.0, int(seed), np.clip(1 - told, 0.05, 0.7))
    none = (np.nan,) * 4
    f = {a: np.array([D.fitted(r["q"], v) if ok else none for r, v, ok in zip(s, y, keep, strict=True)]) for a, s in flows.items()}
    turned = {a: np.array([turns(r["q"], v) if ok else none[:2] for r, v, ok in zip(s, y, keep, strict=True)]) for a, s in flows.items()}
    square = np.array([r["square"] for r in flows["now"]])
    for name, q in E.parts(flows["now"], told).items():
        for a in flows:
            gain = f[a][q, 2] - f["now"][q, 2]
            print(f"true {truth:14s} {seed} {name:16s} read by {a:14s}: delay {np.median(f[a][q, 0]):+.0f}; told less now's {'{:+.3f} ({:+.3f} to {:+.3f})'.format(*E.middle(gain, square[q], 200))}; highest {np.median(turned[a][q, 0]):+.0f}, lowest {np.median(turned[a][q, 1]):+.0f}")


def made():
    E.__file__ = __file__
    E.side_by_side([("made_one", t, 1) for t in ("now", "less, all year", "sun")], 3)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]](*sys.argv[2:])
