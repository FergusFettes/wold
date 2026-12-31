"""Rot or evaporation: which could give the warm edge of Britain's deep peat (leak_outsider.yaml, third round). Building squares alone.

OUT, KEPT, ARMS, COUNTRIES as leak_outsider.py. RANGE is error_bars.py's own out folder.
uv run --with scikit-learn python experiments/leak_warmth.py paper OUT KEPT COUNTRIES              what a degree does to peat under steady water, by each law
uv run --with scikit-learn python experiments/leak_warmth.py grow OUT KEPT COUNTRIES PROCESSES     shut ground by each law; `plants` on every fifth, the rest where the rule calls it tight
uv run --with scikit-learn python experiments/leak_warmth.py edge OUT KEPT COUNTRIES               the warm edge of each beside the mapped one
uv run --with scikit-learn python experiments/leak_warmth.py standin OUT KEPT COUNTRIES RANGE      a degree in growth, rot and evaporation, by the stand-in
uv run --with scikit-learn python experiments/leak_warmth.py dated OUT KEPT COUNTRIES              what squares with a dated peat have that squares 3 to 10 km off lack
uv run --with scikit-learn python experiments/leak_warmth.py leaks OUT KEPT COUNTRIES ARMS         tight_leak.py's arms on deep peat"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import bog_set
import leak_outsider as lo
import numpy as np
import peat_early
import peat_sample

from wold.engine.core import _look
from wold.history import nation, peat
from wold.sources.climate import penman_monteith, steam

MEASURED = (1.25, 2.1)  # moss and the rest, times as fast for 10 degrees: Mao et al. 2018, as wold's PLANTS have them
# name: (rot of moss and of the rest for 10 degrees, growth goes with warmth, evaporation keeps its warm part)
LAWS = {"one litter": (None, True, True), "plants": (MEASURED, True, True), "strong rot": ((3.1, 4.4), True, True), "flat growth": (MEASURED, False, True), "flat growth, strong rot": ((3.1, 4.4), False, True), "evaporation without warmth": (MEASURED, True, False)}
MADE, PLANTS = peat.made, peat.PLANTS
BANDS = (0, 12.5, 13.5, 14.5, 15.5, 30)
NEAR, FAR = 3, 10  # km


def yearly(tas, q):
    return np.where(tas > 0, q ** (tas / 10), 0.0).mean(-1)


def plants(rates, middle):
    """The same rot as measured at the `middle` climate, with another answer to warmth."""
    return tuple((a, k * yearly(middle, q) / yearly(peat.MER_BLEUE, q) * yearly(peat.MER_BLEUE, new) / yearly(middle, new), new) for (a, k, q), new in zip(PLANTS, rates, strict=True))


def warm_part(tas, height=400.0, lat=56.0):
    """Share by which a warmer degree raises the year's evaporation, with sun, wind and relative damp as they are."""
    sun, dtr, wind = np.array([1.2, 2.3, 3.2, 4.8, 5.8, 5.4, 5.0, 4.7, 3.7, 2.6, 1.6, 1.0]), np.full(12, 6.5), 5.5
    ask = lambda t: penman_monteith(t, dtr, sun, 0.85 * steam(t), wind, np.array(lat), height).sum()  # noqa: E731
    return float(np.log(ask(tas + 0.5) / ask(tas - 0.5)))


def one(args):
    path, s, way, tan, clayey, law, middle, part = args
    rates, grows, thirsty = LAWS[law]
    peat.PLANTS = plants(rates, middle) if rates else PLANTS
    peat.made = MADE if grows else (lambda t: np.broadcast_to(MADE(middle.mean()), np.shape(t)))
    with np.load(path) as z:
        p, at = nation.take(z, s)
        less = np.exp(-part * (z["k_tas"][s].mean(1) - middle.mean()))[:, None] if not thirsty else 1.0
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.ones((len(s), 1), bool))
    was = peat.Engine
    peat.Engine = type("Here", (peat_early.Sloping,), {"clayey": clayey[:, None], "clogs": bog_set.CLOGS, "side": float(bog_set.SIDE) * 1000 / _look(p.texture, (2,))[..., 0]})
    try:
        bog, lost = peat.bogs(p, lambda age: {k: v[:1] * less if k == "pet" else v for k, v in at(age).items()}, 1, years=10, by_plant=rates is not None, **nation.month(10))
    finally:
        peat.Engine, peat.made, peat.PLANTS = was, MADE, PLANTS
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


def middle_of(s):
    return s.tas[s.known & (s.deep >= 0.5)].mean(0)


def paper(out, kept, countries):
    s = lo.Squares(out, kept, countries)
    m = middle_of(s)
    print(f"climate of squares half deep peat: mean {m.mean():.1f} degC, warmest month {m.max():.1f}; growth there {1000 * peat.DENSITY * MADE(m.mean()):.0f} g/m2 a year, {100 * np.log(MADE(m.mean() + 0.5) / MADE(m.mean() - 0.5)):.0f} % more a degree")
    print(f"evaporation with sun, wind and relative damp held: {100 * warm_part(m):.1f} % a degree; between squares, all else as it comes, {100 * np.polyfit(s.tas.mean(1), np.log(s.sun.sum(1)), 1)[0]:.1f} % a degree of the year")

    def gain(shift, water, law):
        rates, grows, _ = LAWS[law]
        peat.PLANTS, peat.made = plants(rates, m) if rates else PLANTS, MADE if grows else (lambda t: np.broadcast_to(MADE(m.mean()), np.shape(t)))
        t = (m + shift)[None]
        try:  # what reaches old peat, g/m2 a year, with none rotting there
            return 10 * peat.DENSITY * float(peat.thicken(np.array([1.0]), np.full((1, 1), water), t.mean(-1), 100, rot=0.0, months=t if rates else None)[0] - 1.0)
        finally:
            peat.PLANTS, peat.made = PLANTS, MADE

    for law in list(LAWS)[:5]:
        for water in (0.10, 0.20):
            base = gain(0, water, law)
            up = gain(1, water, law)
            d = np.linspace(-0.08, 0.3, 381)
            rise = np.interp(-base, [-gain(1, water + v, law) for v in d], d)  # how much deeper the water may stand in the warmer place for the same gain
            print(f"  {law}, water {water} m down: {base:.0f} g/m2 a year, a degree warmer {up:.0f}; the same as water {100 * rise:+.1f} cm deeper")
    even = []
    for q in np.arange(1, 20, 0.25):
        LAWS["trial"] = ((q, q), True, True)
        even.append(gain(1, 0.15, "trial") - gain(0, 0.15, "trial"))
    del LAWS["trial"]
    print("rot of all litter for 10 degrees at which a warmer degree adds no peat, water 0.15 m down:", next((float(q) for q, v in zip(np.arange(1, 20, 0.25), even, strict=True) if v <= 0), "over 20"))
    was = PLANTS
    for moss in (0.55, 0.45, 0.35, 0.25, 0.1, 0.0):  # tried after the results: the plants change with warmth, not the rot of each
        globals()["PLANTS"] = ((moss, *was[0][1:]), (1 - moss, *was[1][1:]))
        print(f"  moss {100 * moss:.0f} % of growth, water 0.1 and 0.2 m down: {gain(0, 0.1, 'plants'):.0f} and {gain(0, 0.2, 'plants'):.0f} g/m2 a year; a degree warmer {gain(1, 0.1, 'plants'):.0f} and {gain(1, 0.2, 'plants'):.0f}")
    globals()["PLANTS"] = was
    print(f"a whole bog warmed (Hanson et al. 2020): 31.3 g of carbon a degree, some {31.3 / 0.5:.0f} g of peat, {1000 * 31.3 / 0.5 / 1000 / peat.DENSITY:.2f} mm a year")


def grow(out, kept, countries, processes):
    s, (_, square, k) = lo.Squares(out, kept, countries), lo.ready(out)
    assert (square == s.square).all()
    path, many, m = str(Path(out) / lo.IN), k["way"].shape[1], middle_of(s)
    each, way, tan, clayey, part = np.repeat(square, many), k["way"].ravel(), k["tan"].ravel(), np.repeat(k["clayey"], many), warm_part(m)
    for law in ("plants", *[v for v in LAWS if v != "plants"]):
        file, t = Path(kept) / f"law-{law.replace(' ', '-').replace(',', '')}.npz", time.time()
        if file.exists():
            continue
        on = np.flatnonzero((k["there"] & (k["tight"] | (law == "plants"))).ravel())
        bits, bog = np.array_split(np.random.default_rng(0).permutation(on), max(1, len(on) // 500)), np.zeros(len(each), "f4")
        with ProcessPoolExecutor(int(processes)) as pool:
            for i, b in zip(bits, pool.map(one, [(path, each[i], way[i], tan[i], clayey[i], law, m, part) for i in bits]), strict=True):
                bog[i] = b
        np.savez_compressed(file, bog=bog.reshape(-1, many), tight=k["tight"], there=k["there"])
        print(f"{law}: {len(on):,} fifths, {time.time() - t:.0f} s", flush=True)


def leaning(x, y):
    """Log odds by weighted logistic fit of a share."""
    return lo_logit(np.r_[x, x], np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[y, 1 - y])


def lo_logit(x, y, w):
    from sklearn.linear_model import LogisticRegression

    m, d = x.mean(0), x.std(0)
    return LogisticRegression(C=100, max_iter=500).fit((x - m) / d, y, sample_weight=w).coef_[0] / d


def edge(out, kept, countries):
    s = lo.Squares(out, kept, countries)
    x = np.column_stack([s.pr.sum(1) / 100, np.sqrt(s.steep), s.warm])
    never, wet = s.places["never ploughed"], s.pr.sum(1) - s.sun.sum(1) > 600
    sets = {"never ploughed, England and Wales": s.known & never & ~s.scots, "never ploughed": s.known & never, "all": s.known}
    shares = {"mapped deep peat": s.deep}
    with np.load(s.out / lo.SAVED["working, sun, streams"]) as z:
        shares["saved, working, sun, streams"] = s.share(z["bog"][-1])
    for law in LAWS:
        with np.load(Path(kept) / f"law-{law.replace(' ', '-').replace(',', '')}.npz") as z:
            shares[law] = s.share(z["bog"] * (z["tight"] & z["there"]))
    band = np.digitize(s.warm, BANDS[1:-1])
    print("log odds a degree of July, beside rain of the year and slope, 5 to 95 % by blocks; then % deep on wet ground, over 600 mm to spare, by July under 12.5, 13.5, 14.5, 15.5 and over; and % of all ground")
    print("squares by band:", [int((wet & s.known & (band == b)).sum()) for b in range(5)])
    for name, y in shares.items():
        told = []
        for where, on in sets.items():
            many = [leaning(x[i[on[i]]], y[i[on[i]]])[2] for i in s.draws[:150]]
            told.append(f"{where} {leaning(x[on], y[on])[2]:+.2f} ({np.quantile(many, 0.05):+.2f} to {np.quantile(many, 0.95):+.2f}), of squares half deep {lo.logit(x[on], y[on] >= 0.5)[2]:+.2f}")
        i = np.flatnonzero(s.known)
        a = lo.place(y, (s.deep >= 0.5).astype(float), s.wet, i)
        print(f"{name}: {'; '.join(told)} | {[round(100 * float(y[wet & s.known & (band == b)].mean()), 1) for b in range(5)]} | {a[0]:.1f}, right {a[1]:.1f}, overlap {a[3]:.1f}", flush=True)


def standin(out, kept, countries, folder):
    import pickle

    sys.path.append(str(Path(kept) / "range/experiments"))  # error_bars.py and error_bars_read.py as committed in db8b0b8
    import error_bars_read as eb
    from scipy.stats import qmc

    s = lo.Squares(out, kept, countries)
    part, g = warm_part(middle_of(s)), eb.load(str(Path(folder) / "prepared.npz"))
    n, rng = 60_000, np.random.default_rng(5)
    ok = np.argwhere(g["there"] & g["sampled"][:, None])
    i, k = ok[rng.integers(len(ok), size=n)].T
    u = qmc.Sobol(len(eb.NAMES) + 1, seed=9).random(n)
    v, leak = eb.spread(u[:, :-1]), np.log(eb.spread_leak(u[:, -1]))
    models = {"any bog": "model2.pkl", "deep bog": "deep.pkl"}
    lift = {"growth, 14 %": {"growth": 1.14}, "rot of litter, 5 % (measured)": {"litter": 1.05}, "rot of litter, 15 % (strongest)": {"litter": 1.15}, f"evaporation, {100 * part:.1f} %, before and on bog": {"thirst_ground": np.exp(part), "thirst_bog": np.exp(part)}, "evaporation as it goes with warmth between squares, 9 %": {"thirst_ground": 1.09, "thirst_bog": 1.09}}
    for name, file in models.items():
        with open(Path(folder) / file, "rb") as f:
            m = pickle.load(f)
        def share(change, m=m, name=name):
            w = {a: b * change.get(a, 1.0) for a, b in v.items()}
            x = eb.table(g, i, k, w, leak, 0.0)
            return 100 * m.predict_proba(x if name == "any bog" else x[:, :-1])[:, 1].mean()
        base = share({})
        print(f"{name}, all draws and leaks of error_bars.yaml: {base:.1f} % of fifths; a degree's worth of " + "; ".join(f"{t} {share(c) - base:+.2f}" for t, c in lift.items()))


def rank(v, w):
    """Chance that a site has more than one of its own controls."""
    return np.nanmean([np.mean((a > b[np.isfinite(b)]) + 0.5 * (a == b[np.isfinite(b)])) if np.isfinite(a) and np.isfinite(b).any() else np.nan for a, b in zip(v, w, strict=True)])


def dated(out, kept, countries):
    import pan_nation
    import peat_dates
    from sklearn.ensemble import HistGradientBoostingClassifier

    from wold.sources.ground import DRIFT_UNITS

    r, store = peat_dates.records(), str(Path(out) / "gb-a1ade48-coast/natural")
    age = peat_dates.calendar(r["oldest_uncal"])
    with np.load(Path(out) / lo.IN) as z:
        at, spare, warm = z["at"], (z["k_pr"] - z["k_pet"]).sum(1).astype(float), z["k_tas"].max(1).astype(float)
    f = pan_nation.fetch(pan_nation.BRITAIN, "open", store).fields
    row, col = at.T
    of = lambda k, n=None: np.asarray(f[k][row, col] if n is None else f[k][row, col, n], float)  # noqa: E731
    way, _, slope, there = pan_nation.parts(store, at)
    nan = lambda v: np.where(there, v, np.nan)  # noqa: E731
    high, drift = of("elevation"), np.nan_to_num(of("drift_unit")).astype(int)
    grid = np.full((1240, 670), np.nan)
    grid[row, col] = high
    ring = np.nanmean([grid[np.clip(row + a, 0, 1239), np.clip(col + b, 0, 669)] for a in (-2, 0, 2) for b in (-2, 0, 2) if a or b], 0)
    import warnings

    warnings.simplefilter("ignore")
    v = {
        "peat on the geology map": (drift == DRIFT_UNITS.index("peat")).astype(float),
        "flattest fifth, slope less": -np.nanmin(nan(slope), 1), "mean slope less": -np.nanmean(nan(slope), 1), "flattest beside the square's mean": np.nanmean(nan(slope), 1) - np.nanmin(nan(slope), 1),
        "longest way to a hollow": np.nanmax(nan(way), 1), "spare rain": spare, "cooler July": -warm, "higher": high, "lower than 2 km round": ring - high,
        "floodplain": of("site_fraction[class]", 2), "open water": of("open_water_fraction"), "wetness of the wettest": np.nanmax(f["wetness[class]"][row, col], -1).astype(float),
        "clayey or till drift": np.isin(drift, [n for n, d in enumerate(DRIFT_UNITS) if "till" in d or "clay" in d]).astype(float), "river mud or gravel": np.isin(drift, [n for n, d in enumerate(DRIFT_UNITS) if "alluv" in d or "gravel" in d or "river" in d]).astype(float),
    }  # fmt: skip
    y, x = 1229 - r["y"].astype(int) // 1000, r["x"].astype(int) // 1000
    where = {tuple(q): n for n, q in enumerate(at)}
    own = np.array([where.get((a, b), -1) for a, b in zip(y, x, strict=True)])
    use = own >= 0
    far = [np.hypot(row - a, col - b) for a, b in zip(y[use], x[use], strict=True)]
    near8, ring10 = [np.flatnonzero((d > 0) & (d < 1.5)) for d in far], [np.flatnonzero((d > NEAR) & (d <= FAR)) for d in far]
    o, places = own[use], r["place"][use]
    print(f"{use.sum()} of {len(own)} dated peats on land squares, in {len(np.unique(places))} places. Positions are given to 0.01 degree, some 1.1 by 0.6 km")
    rng, names = np.random.default_rng(1), np.unique(places)
    draws = [np.concatenate([np.flatnonzero(places == p) for p in rng.choice(names, len(names))]) for _ in range(300)]
    with np.load(Path(out) / "evaporation-peat/dates-sun-streams.npz") as z:
        start = peat_dates.begun(z)[use]
    late = start < age[use]
    print(f"wold, usual rules, sun and streams: no peat by the date in any of nine squares at {late.sum()}")
    print("chance that a site's square has more of it than a square 3 to 10 km off (0.5 is none), by places drawn anew; than one of the eight beside it; and at the sites where wold is late")
    for name, a in v.items():
        each = np.array([rank(a[[n]], [a[c]]) for n, c in zip(o, ring10, strict=True)])
        beside = np.array([rank(a[[n]], [a[c]]) for n, c in zip(o, near8, strict=True)])
        lo_, hi = np.nanquantile([np.nanmean(each[d]) for d in draws], (0.05, 0.95))
        print(f"  {name}: {np.nanmean(each):.2f} ({lo_:.2f} to {hi:.2f}); beside {np.nanmean(beside):.2f}; late {np.nanmean(each[late]):.2f}")
    X = np.column_stack(list(v.values()))
    rows, cls, grp = [], [], []
    for n, (site, c) in enumerate(zip(o, ring10, strict=True)):
        c = rng.choice(c, 40)
        rows += [site, *c]
        cls += [1, *[0] * 40]
        grp += [n] * 41
    rows, cls, grp = np.array(rows), np.array(cls), np.array(grp)
    block = peat_sample.block(np.column_stack([y[use], x[use]]), 100)[grp]
    for title, some in (("all maps", list(range(X.shape[1]))), ("all but the peat drift", list(range(1, X.shape[1])))):
        p = np.zeros(len(rows))
        for b in np.unique(block):
            a = block != b
            for seed in range(3):
                p[~a] += HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=40, l2_regularization=10, random_state=seed).fit(X[rows[a]][:, some], cls[a]).predict_proba(X[rows[~a]][:, some])[:, 1]
        each = np.array([np.mean((p[grp == n][0] > p[grp == n][1:]) + 0.5 * (p[grp == n][0] == p[grp == n][1:])) for n in range(len(o))])
        lo_, hi = np.quantile([each[d].mean() for d in draws], (0.05, 0.95))
        print(f"learnt on other 100 km blocks, {title}: {each.mean():.2f} ({lo_:.2f} to {hi:.2f}); sites in the best fifth of their own ring {100 * (each >= 0.8).mean():.0f} %; late sites {each[late].mean():.2f}")


def leaks(out, kept, countries, arms):
    s = lo.Squares(out, kept, countries)
    slope = lo.slopes(out, s.at)
    with np.load(Path(arms) / "ways.npz") as w:
        import peat_ground

        with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z, np.load(Path(out) / lo.UNITS) as u:
            r, c = s.at.T
            rock, drift = (np.where(u[k][r, c] == 255, 0, u[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit"))
            spare = (z["k_pr"][s.square] - z["k_sun"][s.square]).sum(1)[:, None] / 365.25 / 1000
        drift = np.where(np.isin(drift, [peat_ground.DRIFT_UNITS.index(v) for v in peat_ground.LAID]), 0, drift)
        own, below, down = (v[:, None] for v in peat_ground.flows(rock, drift))
        fall = slope / (2 * w["undug"][:, None])
        tight = own * fall + np.minimum(below * fall, down) < spare
    there, t = np.load(Path(kept) / "swap-0.npz")["there"], (s.deep >= 0.5).astype(float)
    p = lo.guess(s, t, s.known)
    print("deep peat: by place, % of ground | right | wettest | guess")
    for seed in range(3):
        with np.load(Path(arms) / f"sun-working-{seed}.npz") as z:
            free, sets = z["bog"][1, -1], {"0.50:shut": z["bog"][0, -1]}
        with np.load(Path(arms) / f"tight-working-{seed}.npz") as z:
            sets |= {str(n): np.nan_to_num(b) for n, b in zip(z["arms"], z["bog"], strict=True)}
        for name, b in sets.items():
            y, told = s.share(np.where(tight, b, free) * there), []
            for where in ("all", "England", "Wales", "Scotland", "never ploughed"):
                i = np.flatnonzero(s.places[where] & s.known)
                a = lo.place(y, t, s.wet, i)
                told.append(f"{where} {a[0]:.1f} | {a[1]:.0f} | {a[2]:.0f} | {lo.place(y, t, p, i)[2]:.0f}")
            print(f"seed {seed}, {name}: " + "; ".join(told), flush=True)


if __name__ == "__main__":
    {"paper": paper, "grow": grow, "edge": edge, "standin": standin, "dated": dated, "leaks": leaks}[sys.argv[1]](*sys.argv[2:])
