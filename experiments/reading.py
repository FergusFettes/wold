"""Bogs grown with the water read no deeper than the layer it stands on, and the water answering (reading.yaml). Building squares only.

Paths as two_floors.py. NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1, WOLD_RAW_PATH set.
uv run --with scikit-learn python experiments/reading.py grow PREPARED.npz FOLDER CORES [ARM ...]
uv run --with scikit-learn python experiments/reading.py score PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER
uv run --with scikit-learn python experiments/reading.py after PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import error_bars as eb  # noqa: E402
import two_floors  # noqa: E402
from water_why import season  # noqa: E402

from wold.history import peat  # noqa: E402

LEAKS, JUDGED = (0.4, 0.7, 1.2), "R2-0.7"
READ = {"R0": {}, "R1": {"cap": 0.35}, "R2": {"cap": 0.35, "empty": "months"}}
ARMS = {f"{r}-{x}": (x, 0, how) for r, how in READ.items() for x in LEAKS}
ARMS |= {f"{JUDGED}-seed-{s}": (0.7, s, READ["R2"]) for s in (1, 2)} | {f"{JUDGED}-cap-0.5": (0.7, 0, READ["R2"] | {"cap": 0.5}), f"{JUDGED}-by-day": (0.7, 0, {"cap": 0.35, "empty": "time"})}
ARMS |= {f"R2-{x}": (x, 0, READ["R2"]) for x in (0.1, 0.2, 2.4, 4.8, 9.6)} | {"R2-0.7-cores": (0.7, 0, READ["R2"] | {"by_plant": True})}  # round 6, leak_mix.yaml
SIDE6 = READ["R2"] | {"side": 6.0}
ARMS |= {"R2-0.7-side-2": (0.7, 0, SIDE6 | {"side": 2.0}), "R2-0.7-side-6": (0.7, 0, SIDE6), "R2-0.4-side-6": (0.4, 0, SIDE6), "R2-0.7-side-6-cores": (0.7, 0, SIDE6 | {"by_plant": True}), **{f"R2-0.7-side-6-seed-{s}": (0.7, s, SIDE6) for s in (1, 2)}}  # round 7, slope_drain.yaml
ARMS |= {"U1": (0.7, 0, SIDE6 | {"under": 1.0}), "U2-cores": (0.7, 0, SIDE6 | {"under": 1.0, "by_plant": True}), "U3": (0.7, 0, SIDE6 | {"under": 2.0}), "U4": (0.7, 0, SIDE6 | {"under": 3.0}), "U3-cores": (0.7, 0, SIDE6 | {"under": 2.0, "by_plant": True}), **{f"{u}-seed-{s}{c}": (0.7, s, SIDE6 | {"under": 1.0, "by_plant": bool(c)}) for u, c in (("U1", ""), ("U2", "-cores")) for s in (1, 2)}}  # round 8, slope_under.yaml
KEPT = ("start", "deep", "year", "season", "summer", "season_read", "left", "empty")


@contextmanager
def cores_law(steep=0.044, tidy=7.0, snow=1e-6):
    """The growth law of exp/leak-rivals at 34e10c5, leak_rivals_kept.py: growth rises by `steep` a degree of its level at 5, wold's own level kept at `tidy`; litter by plant, and never colder than `snow`. Its water depth is left out."""
    made, by = peat.made, peat._by_plant
    with patch.object(peat, "made", lambda t: made(tidy) * np.maximum(1 + steep * (t - 5), 0) / (1 + steep * (tidy - 5))), patch.object(peat, "_by_plant", lambda tas, litter, way: by(np.maximum(tas, snow), litter, way)), patch.object(peat, "MER_BLEUE", np.maximum(peat.MER_BLEUE, snow)):
        yield


def part(job):
    i, k, name = job
    leak, seed, how = ARMS[name]
    fast, how = {k: v for k, v in how.items() if k in ("side", "under")}, {k: v for k, v in how.items() if k not in ("side", "under")}
    v, told = {a: np.full(len(i), float(b)) for a, b in (eb.MIDDLE | {"steady": leak} | fast).items()}, []
    with cores_law() if name.endswith("cores") else nullcontext():
        d = eb.grow(eb.GROUND, i, k, v, np.full(len(i), 1000.0), seed, steps=10, years=10, told=told, **how)
    last = []
    for (m, tas, books), h in zip(told[-10:], d[-11:-1], strict=True):
        foot = np.maximum(how.get("cap", 0.35), h)[:, None]
        last.append([m.mean((0, -1)), *season(m.mean(0), tas), season(np.minimum(m, foot).mean(0), tas)[0], books[:, 3], (m > foot).mean((0, -1))])
    return np.stack([eb.begun(d), d[-1], *np.mean(last, 0)])


def grow(ground, folder, cores, *names):
    t, g = time.time(), eb.load(ground)
    i, k = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    names = names or tuple(ARMS)
    bits = np.array_split(np.arange(len(i)), len(i) // 400)
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        runs = {name: [pool.submit(part, (i[b], k[b], name)) for b in bits] for name in names}
        for name, run in runs.items():
            got = np.zeros((len(KEPT), *g["there"].shape), "f4")
            got[:, i, k] = np.concatenate([r.result() for r in run], -1)
            np.savez_compressed(Path(folder) / f"reading-{name}.npz", **dict(zip(KEPT, got, strict=True)))
            old = Path(folder) / f"arm-steady-alike-{name[3:]}.npz"
            same = f"; the saved arm to the bit: {all((np.load(old)[v] == got[j]).all() for j, v in enumerate(('start', 'deep')))}" if name[:2] == "R0" and old.exists() else ""
            print(f"{name}: {len(i):,} fifths, {time.time() - t:.0f} s{same}", flush=True)


def middle(x, w, q=0.5):
    o = np.argsort(x)
    e = np.cumsum(w[o])
    return x[o][min(np.searchsorted(e, q * e[-1]), len(x) - 1)]


def score(ground, rivals, out, store, countries, folder):
    from leak_map import KINDS

    ld, s = two_floors.deep(rivals, out, store, countries)
    g, n = two_floors.own(ground, s)
    on, every = s.known, np.arange(len(s.m))
    ties, half = 1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m), (s.deep >= 0.5).astype(float)
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    slope, spare = g["slope"][n].mean(1), (g["pr"] - g["sun"])[n].sum(1)
    loose = np.isin(g["kind"][n], [list(KINDS).index(k) for k in two_floors.LOOSE])
    where = {"all": on, **{k: q & on for k, q in s.nations.items()}, "flat": on & (slope < 0.05), "400-700": on & (spare >= 400) & (spare < 700), "loose": on & loose}
    near, has = g["near"], (g["near"] >= 0).any(1)
    z = {name: {k: v for k, v in np.load(Path(folder) / f"reading-{name}.npz").items()} for name in ARMS if (Path(folder) / f"reading-{name}.npz").exists()}
    grown = {name: (v["deep"][n] >= cut).mean(1) * s.free for name, v in z.items()}
    ends = lambda d: f"({np.nanquantile(d, 0.05):.1f} to {np.nanquantile(d, 0.95):.1f})"  # noqa: E731
    amount = lambda b, i: 100 * b[i[on[i]]].mean()  # noqa: E731
    right = lambda b, i: ld.right(b + ties, half, i[on[i]])  # noqa: E731

    def one(b, i):
        i = i[on[i]]
        return 200 * (b[i] * s.deep[i]).sum() / (b[i].sum() + s.deep[i].sum())

    print("deep bog, % of ground (5 to 95 by blocks). mapped: " + ", ".join(f"{k} {100 * s.deep[q].mean():.1f}" for k, q in where.items()))
    for name, b in grown.items():
        print(f"  {name:17s} " + ", ".join(f"{k} {100 * b[q].mean():.1f} {ends([100 * b[i[q[i]]].mean() for i in s.draws])}" for k, q in where.items()))
    print("squares right in equal amount | right and found in one, by ground | dated peats in time, any fifth")
    for name, b in grown.items():
        hit = (np.where(near[..., None] >= 0, z[name]["start"][np.maximum(near, 0)], 0) > g["near_age"][:, None, None]).any((1, 2))[has].mean()
        print(f"  {name:17s} {right(b, every):.1f} {ends([right(b, i) for i in s.draws])}; " + ", ".join(f"{k} {right(b, np.flatnonzero(q)):.1f}" for k, q in s.nations.items()) + f" | {one(b, every):.1f} {ends([one(b, i) for i in s.draws])} | {100 * hit:.0f}")

    print("place less R0's at like amounts")
    families = {r: [f"{r}-{x}" for x in LEAKS] for r in READ}
    reach = {r: [amount(grown[k], every) for k in v] for r, v in families.items()}

    def line(r, i, of, aim):
        x = sorted((amount(grown[k], i), of(grown[k], i)) for k in families[r])
        return np.interp(aim, *zip(*x, strict=True))

    for name in [k for k in grown if k[:2] != "R0"]:
        a, r = amount(grown[name], every), name[:2]
        top, low = min(max(reach["R0"]), max(reach[r])), max(min(reach["R0"]), min(reach[r]))
        for text, of in {"squares right": right, "right and found": one}.items():
            if min(reach["R0"]) <= a <= max(reach["R0"]):
                how, d = f"at its own {a:.1f} %", [of(grown[name], i) - line("R0", i, of, amount(grown[name], i)) for i in (every, *s.draws)]
            elif name in families[r] and low <= top:
                how, d = f"R0 does not reach its {a:.1f} %, so both families at {top:.1f} %", [line(r, i, of, top) - line("R0", i, of, top) for i in (every, *s.draws)]
            else:
                big = families["R0"][int(np.argmax(reach["R0"]))]
                how, d = f"no like amount ({a:.1f} %), beside {big}", [of(grown[name], i) - of(grown[big], i) for i in (every, *s.draws)]
            print(f"  {name}, {text}, {how}: {d[0]:+.1f} {ends(d[1:])}")

    print("MARKS")
    for name in [k for k in grown if k.startswith(JUDGED)]:
        x = {k: 100 * grown[name][q].mean() for k, q in where.items()}
        ok = {"England": 2.3 <= x["England"] <= 4.5, "400-700": x["400-700"] > 5.2, "Scotland": x["Scotland"] < 30, "Wales": x["Wales"] <= 9}
        print(f"  {name}: " + ", ".join(f"{k} {x[k]:.1f} {'passes' if v else 'FAILS'}" for k, v in ok.items()) + f"; the band overgrown: {x['400-700'] > 15.5}")

    print("water under deep bogs, cm, last 1,000 years, middle of ground: year, growing season, June to August | bog of 0.1 m or more, growing season | empty, % of months")
    room = np.repeat(s.free[:, None] / 5, 5, 1)
    for name, v in z.items():
        v = {k: x[n] for k, x in v.items()}
        text = []
        for k, q in list(where.items())[:4]:
            d, b = (v["deep"] >= cut) & q[:, None], (v["deep"] >= peat.BOG_M) & q[:, None]
            mid = [100 * middle(v[w][d], room[d]) for w in ("year", "season", "summer")]
            sq = np.nonzero(d)[0]
            many = [100 * middle(v["season"][d], (room * np.bincount(i, minlength=len(room))[:, None])[d] + 1e-12) for i in s.draws[:100]] if len(sq) else [np.nan]
            text.append(f"{k} {mid[0]:.0f}, {mid[1]:.0f} {ends(many)}, {mid[2]:.0f} | {100 * middle(v['season'][b], room[b]):.0f} | {100 * np.average(v['empty'][d], weights=room[d]):.1f}")
        print(f"  {name:17s} " + "; ".join(text))

    print(f"SCOTLAND, {JUDGED}: deep bog where it is mapped and where it is not, by spare rain")
    v, b = {k: x[n] for k, x in z[JUDGED].items()}, grown[JUDGED]
    d = v["deep"] >= cut
    good, bad = np.minimum(b, s.deep), np.maximum(b - s.deep, 0)
    share = lambda x: np.where(b > 0, x / np.maximum(b, 1e-9), 0)[:, None] * room * d  # noqa: E731
    things = {"slope": g["slope"][n], "yearly warmth": np.repeat(g["tas"][n].mean(1)[:, None], 5, 1), "water, growing season, cm": 100 * v["season_read"], "leaving over and sideways and by the leak, mm": v["left"], "depth, m": v["deep"]}
    for lo, hi in ((100, 700), (700, 1100), (1100, 1700), (1700, 9000), (100, 9000)):
        q = s.scots & on & (spare >= lo) & (spare < hi)
        print(f"  {lo} to {hi} mm, {q.sum()} squares: mapped {100 * s.deep[q].mean():.0f} %, grown {100 * b[q].mean():.0f}, R0 {100 * grown['R0-0.7'][q].mean():.0f}; wrong and right ground: " + ", ".join(f"{t} {np.average(x[q], weights=share(bad)[q] + 1e-12):.3g} and {np.average(x[q], weights=share(good)[q] + 1e-12):.3g}" for t, x in things.items()))
    print("  by mean slope, mapped, grown, R0: " + ", ".join(f"{lo} to {hi} ({q.sum()}) {100 * s.deep[q].mean():.0f}, {100 * b[q].mean():.0f}, {100 * grown['R0-0.7'][q].mean():.0f}" for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 9)) for q in [s.scots & on & (slope >= lo) & (slope < hi)]))


def after(ground, rivals, out, store, countries, folder):
    """Looked at after the marks: what Scotland's wrong bog has that its right bog lacks, at like spare rain, and how much of the bog that the mend adds is right."""
    _, s = two_floors.deep(rivals, out, store, countries)
    g, n = two_floors.own(ground, s)
    cut, spare = np.where(s.scots, 0.5, 0.4)[:, None], (g["pr"] - g["sun"])[n].sum(1)
    room = np.repeat(s.free[:, None] / 5, 5, 1)
    b, v = {}, {}
    for name in ("R0-0.7", "R1-0.7", JUDGED):
        v[name] = {k: x[n] for k, x in np.load(Path(folder) / f"reading-{name}.npz").items()}
        b[name] = (v[name]["deep"] >= cut).mean(1) * s.free
    v, new = v[JUDGED], b[JUDGED]
    d = (v["deep"] >= cut) * room
    bad = np.where(new > 0, np.maximum(new - s.deep, 0) / np.maximum(new, 1e-9), 0)
    bins, q = np.searchsorted((400, 700, 900, 1100, 1400, 1700, 2200), spare), s.scots & s.known
    things = {"slope": g["slope"][n], "yearly warmth": np.repeat(g["tas"][n].mean(1)[:, None], 5, 1), "water, growing season, cm": 100 * v["season_read"], "leaving by any way, mm": v["left"], "depth of peat, m": v["deep"], "way to a hollow, m": g["way"][n]}

    def contrast(x, i):
        i = i[q[i]]
        w, r, k = (d[i] * bad[i][:, None]).sum(1), (d[i] * (1 - bad[i])[:, None]).sum(1), bins[i]
        wx, rx = (d[i] * x[i]).sum(1) * bad[i], (d[i] * x[i]).sum(1) * (1 - bad[i])
        W, R, WX, RX = (np.bincount(k, y, 8) for y in (w, r, wx, rx))
        on = (W > 0) & (R > 0)
        return np.average(WX[on] / W[on] - RX[on] / R[on], weights=W[on])

    ends = lambda f, digits=3: "{:+.{d}g} ({:+.{d}g} to {:+.{d}g})".format(f(np.arange(len(s.m))), *np.nanquantile([f(i) for i in s.draws], (0.05, 0.95)), d=digits)  # noqa: E731
    print("Scotland, wrong less right deep bog of the judged arm, at like spare rain: " + ", ".join(f"{k} {ends(lambda i, x=x: contrast(x, i))}" for k, x in things.items()))
    for name, on in s.nations.items():
        on = on & s.known
        for a in ("R1-0.7", JUDGED):
            def hit(i, a=a, on=on):
                i = i[on[i]]
                more = np.maximum(b[a] - b["R0-0.7"], 0)[i].sum()
                return 100 * (np.minimum(b[a], s.deep) - np.minimum(b["R0-0.7"], s.deep))[i].sum() / more if more > 0 else np.nan
            print(f"  {name}: of the deep bog {a} adds to R0, right % {ends(hit)}")


if __name__ == "__main__":
    {"grow": grow, "score": score, "after": after}[sys.argv[1]](*sys.argv[2:])
