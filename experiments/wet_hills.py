"""Two processes that could dry wet hills: dry spells within the month (A), and flow through hill soil that quickens as the water nears the top (B). See wet_hills.yaml.

Run with exp/leak-range's src and experiments on PYTHONPATH. uv run --with scikit-learn python experiments/wet_hills.py WHAT RANGE OUT ...
spells MIDAS    each square's station and the stations' days, to OUT/spells.npz
prove           on a few fifths: switched off, in even blocks, and the books
grow CORES SEED ARM ...   the six draws on the sample
judge SEEDS RIVALS WOLD_OUT STORE COUNTRIES TENTHS POINTS"""

import csv
import sys
import time
from calendar import monthrange
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

import error_bars as eb
import two_leaks as tl
import whole_range as wr
from wold.engine import core
from wold.history import peat

NEAR, LOT = ("d0083", "d0031", "c0003"), 1101
ARMS = {"none": (), "even": ("even",), "A": ("A",), "B": ("B",), "AB": ("A", "B")}
LEAST_YEARS, DAILY, COARSE = 5, 30, 10
K0, FADE_M = 8.6 * 10 ** (0.1 / 0.45), 0.45  # m a day at the top, and the depth over which it falls tenfold: Svartberget's podzol, Seibert 2003 (hill_speed.yaml)
CUTS = (0.15, 0.4, 2.5)
SPELLS = None


def blocks(days, many=DAILY):
    """Shares of a month's rain in `many` equal parts of it. A month with no rain is even."""
    days = np.asarray(days, float)
    if days.sum() <= 0:
        return np.full(many, 1 / many)
    run = np.interp(np.linspace(0, len(days), many + 1), np.arange(len(days) + 1), np.r_[0, np.cumsum(days)])
    return np.diff(run) / days.sum()


def spells(folder, kept, midas):
    import wet_spells as ws
    from day_rain import rain

    g = np.load(Path(folder) / "out/prepared.npz")
    at = np.stack([g["at"][:, 1] * 1000 + 500, (1230 - g["at"][:, 0]) * 1000 - 500], -1).astype(float)
    wet = g["pr"].sum(1)
    part = {r["src_id"].zfill(5): r for r in csv.DictReader(open(ws.ROOT / "checks/data/midas_split.csv"))}
    got = []
    for q in sorted((Path(midas) / "daily-rain").iterdir()):
        r = part.get(q.name[:5])
        if r is None or r["part"] != "build" or q.name[:5] in ws.KEPT_OUT:
            continue
        days, years, dry, sums = rain(q), [], [], []
        for y in range(1961, 2026):
            m = [[days.get(date(y, j, 1) + timedelta(i)) for i in range(monthrange(y, j)[1])] for j in range(1, 13)]
            if any(v is None for a in m for v in a):
                continue
            years.append([blocks(a) for a in m])
            dry.append(sum(v < ws.DRY_MM for a in m for v in a))
            sums.append(sum(map(sum, m)))
        if len(years) >= LEAST_YEARS:
            got.append((r["name"], float(r["x"]), float(r["y"]), np.mean(sums), np.mean(dry), np.array(years)))
    xy, p, dry = np.array([v[1:3] for v in got]), np.array([v[3] for v in got]), np.array([v[4] for v in got])

    def away(a, b, pa, pb, km):  # a doubling of rain counts as `km`
        return np.hypot(np.linalg.norm(a[:, None] - b[None], axis=-1) / 1000, km * np.abs(np.log2(pa[:, None] / pb[None])))

    err = {}
    for km in (0, 50, 100, 200, 400, 800):
        d = away(xy, xy, p, p, km)
        d[np.linalg.norm(xy[:, None] - xy[None], axis=-1) < 10_000] = np.inf
        err[km] = np.sqrt(np.mean((dry[d.argmin(1)] - dry) ** 2))
    km = min(err, key=err.get)
    print(f"{len(got)} stations; miss in dry days a year, each station told by another over 10 km off, by what a doubling of rain counts as, km: { {k: round(float(v), 1) for k, v in err.items()} }; {km} taken")
    which = np.concatenate([away(at[b], xy, wet[b], p, km).argmin(1) for b in np.array_split(np.arange(len(at)), 20)])
    start = np.r_[0, np.cumsum([len(v[5]) for v in got])]
    np.savez_compressed(Path(kept) / "spells.npz", which=which, start=start, days=np.concatenate([v[5] for v in got]), names=np.array([v[0] for v in got]), dry=dry)


def drying(squares, side, law, seed):
    """An Engine whose year is cut in equal blocks: of even rain, or of a station's own days (A); and whose soil under less than `BOG_M` of peat sheds by Svartberget's speeds (B)."""
    many = DAILY if "A" in law or "even" in law else COARSE

    class Drying(core.Engine):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._years = np.random.default_rng([1102, seed])

        def _quicken(self):
            on = (self._base > 0) & (self._loose <= 0)
            d = np.where(on, self._base, 1.0)
            z = np.clip(d - self.state["held"][0] / (1000 * np.where(on, self._held_yield, 1.0)), 0, d)
            thick, pw = np.maximum(d - z, 1e-4), np.log(10) / FADE_M
            speed = K0 / pw * (np.exp(-pw * (d - thick)) - np.exp(-pw * d)) / thick
            self._seep = np.ascontiguousarray(np.where(on, self._plain * side / speed, self._plain))  # the soil's age quickens both alike

        def year(self, climate, keep=False):
            pr = climate["pr"]
            if "A" in law:
                s = SPELLS
                first, last = s["start"][s["which"][squares]], s["start"][s["which"][squares] + 1]
                share = s["days"][first + np.floor(self._years.random() * (last - first)).astype(int)]
            else:
                share = np.full((1, 12, many), 1 / many)
            tas, pet = (np.broadcast_to(climate[k], pr.shape) for k in ("tas", "pet"))
            out, steps, thaw = [], self._steps, core.eq.thaw
            self._steps, self._plain = np.ones_like(steps), self._seep
            try:
                with patch.object(core, "DAYS", core.DAYS / many), patch.object(core.eq, "thaw", lambda *a: thaw(*a) / many):
                    for m in range(12):
                        if "B" in law:
                            deep = []
                            for j in range(many):
                                self._quicken()
                                deep.append(self._run(tas[..., m, None], (pr[..., m] * share[:, m, j])[..., None], pet[..., m, None] / many)[3][..., 0])
                            out.append(np.mean(deep, 0))
                        else:
                            even = np.ones(many)
                            out.append(self._run(tas[..., m, None] * even, pr[..., m, None] * share[:, m], pet[..., m, None] * even / many)[3].mean(-1))
            finally:
                self._steps, self._seep = steps, self._plain
            return {"water_depth": np.stack(out, -1)}

    return Drying


def one(job):
    u, rows, law, seed = job
    with ExitStack() as held:
        if law:
            held.enter_context(patch.object(eb, "Engine", drying(rows[0], float(wr.values(u)["side"]), law, seed)))
        return wr.one(("s", u, "", rows, seed))


def begin(ground, kept):
    global SPELLS
    tl.loam(ground)
    with np.load(Path(kept) / "spells.npz") as z:
        SPELLS = {k: z[k] for k in z.files}


def drawn(folder):
    with np.load(Path(folder) / "out/last/told.npz") as z:
        names, u = z["names"].astype(str), z["u"]
    rest = np.array([n for n in names if n not in NEAR])
    pick = (*NEAR, *np.random.default_rng(LOT).choice(rest, 3, replace=False))
    return {str(n): u[list(names).index(n)] for n in pick}


def prove(folder, kept):
    begin(str(Path(folder) / "out/prepared.npz"), kept)
    at = np.load(Path(folder) / "out/whole-sample.npz")["at"]
    some = np.random.default_rng(5).choice(len(at), 90, replace=False)
    rows, u = tuple(at[some].T), drawn(folder)["d0031"]
    plain = one((u, rows, (), 0))
    saved = np.load(Path(folder) / "out/last/d0031.npz")["deep"][some]
    hard = ~tl.mudstone(np.load(Path(folder) / "out/prepared.npz"))[rows[0]]
    print(f"neither arm beside the saved draw, off mudstone, {hard.sum()} fifths: most apart {np.abs(plain['deep'] - saved)[hard].max():.1e} m")
    for name, law, many in (("ten even blocks", ("coarse",), None), ("thirty even blocks", ("even",), None), ("A", ("A",), None), ("B", ("B",), None), ("A and B", ("A", "B"), None)):
        made, t = [], time.time()
        cls = drying(rows[0], float(wr.values(u)["side"]), law, 0)

        class Watched(cls):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                made.append(self)

        with patch.object(eb, "Engine", Watched):
            z = wr.one(("s", u, "", rows, 0))
        d = z["deep"] - plain["deep"]
        print(f"{name}: books out by {np.abs(made[0].residual()).max():.1e} mm; depth beside neither: most {np.abs(d).max():.3f} m, mean {d.mean():+.3f}; bogs {(z['deep'] >= peat.BOG_M).sum()} for {(plain['deep'] >= peat.BOG_M).sum()}; {time.time() - t:.0f} s")


def grow(folder, kept, cores, seed, *arms):
    at, t, ground = np.load(Path(folder) / "out/whole-sample.npz")["at"].T, time.time(), str(Path(folder) / "out/prepared.npz")
    with ProcessPoolExecutor(int(cores), initializer=begin, initargs=(ground, kept)) as pool:
        for n, u in drawn(folder).items():
            for arm in arms:
                to = Path(kept) / f"wet-{n}-{arm}-{seed}.npz"
                if to.exists():
                    continue
                cut = np.array_split(np.arange(at.shape[1]), 24)
                got = list(pool.map(one, [(u, (at[0][b], at[1][b]), ARMS[arm], int(seed)) for b in cut]))
                np.savez_compressed(to, **{v: np.concatenate([z[v] for z in got]) for v in got[0]})
                print(f"{to.name} {time.time() - t:.0f} s", flush=True)


def back(folder, kept, cores):
    """Chosen after seed 0 was read: the near draws with the leak cut, so that A's Scotland comes back; for Wales at like Scotland."""
    at, t, ground = np.load(Path(folder) / "out/whole-sample.npz")["at"].T, time.time(), str(Path(folder) / "out/prepared.npz")
    lo, hi, _ = wr.INPUTS["leak"]
    with ProcessPoolExecutor(int(cores), initializer=begin, initargs=(ground, kept)) as pool:
        for n in NEAR:
            for arm in ("none", "even", "A"):
                for cut in CUTS:
                    u, to = drawn(folder)[n].copy(), Path(kept) / f"back-{n}-{arm}-{cut}.npz"
                    if to.exists():
                        continue
                    u[0] += np.log(cut) / np.log(hi / lo)
                    bits = np.array_split(np.arange(at.shape[1]), 24)
                    got = list(pool.map(one, [(u, (at[0][b], at[1][b]), ARMS[arm], 0) for b in bits]))
                    np.savez_compressed(to, **{v: np.concatenate([z[v] for z in got]) for v in got[0]})
                    print(f"{to.name} {time.time() - t:.0f} s", flush=True)


def like(folder, kept, rivals, out, store, countries, tenths, points):
    """Wales at like Scotland, by A and without."""
    import whole_last as wl
    import whole_loam as lo

    f = Path(folder) / "out"
    t = wl.told([str(f / "prepared.npz"), rivals, out, store, countries, str(f), tenths, str(f / "whole-sample.npz"), str(f / "whole"), points])
    t.z["stands"] = np.ones(len(t.z["dated"]))
    r, w = [wl.ratios(t, h) for h in range(3)], np.ones((len(t.z["at"]), 1))
    for n in NEAR:
        line = {}
        for arm in ("none", "even", "A"):
            for cut in (*CUTS, 1.0):
                z = np.load(Path(kept) / (f"wet-{n}-{arm}-0.npz" if cut == 1 else f"back-{n}-{arm}-{cut}.npz"))
                y = np.array([[q[k] for k in wl.KEYS] for q in tl.Mixed(t, {v: np.nan_to_num(z[v].astype("f4"))[:, None] for v in lo.V})(w)])
                line.setdefault(arm, []).append(y[0, :3])
                print(f"{n} {arm:5s} leak times {cut}: whole, filter, test {', '.join(f'{v:.1f}' for v in lo.scores(y, r))}; {lo.by_mark(y, r)}")
        for s in (20, 25, 30):
            got = {}
            for arm, v in line.items():
                v = np.array(sorted(v, key=lambda q: q[2]))
                got[arm] = [round(float(np.interp(s, v[:, 2], v[:, c], left=np.nan, right=np.nan)), 1) for c in (0, 1)]
            print(f"   Scotland at {s} %: England, Wales {got}")


def judge(folder, kept, seeds, rivals, out, store, countries, tenths, points):
    import whole_last as wl
    import whole_loam as lo  # sets the marks of one yardstick

    f = Path(folder) / "out"
    t = wl.told([str(f / "prepared.npz"), rivals, out, store, countries, str(f), tenths, str(f / "whole-sample.npz"), str(f / "whole"), points])
    t.z["stands"] = np.ones(len(t.z["dated"]))
    rain, r, w = lo.Rain(t), [wl.ratios(t, h) for h in range(3)], np.ones((len(t.z["at"]), 1))
    print("marks:", wl.MARKS, "line", lo.LINE)
    for seed in seeds.split(","):
        score, tells = {}, {}
        for n in drawn(folder):
            for arm in ARMS:
                p = Path(kept) / f"wet-{n}-{arm}-{seed}.npz"
                if not p.exists():
                    continue
                z = {v: np.nan_to_num(np.load(p)[v].astype("f4"))[:, None] for v in lo.V}
                m = tl.Mixed(t, z)
                y = np.array([[q[k] for k in wl.KEYS] for q in m(w)])
                bog = (m.deep[t.nat, 0] >= t.cut) * t.z["share"]
                score[n, arm], tells[n, arm] = lo.scores(y, r), y[0]
                lean = rain.lean(bog, t.r)
                print(f"{n} {arm:5s} seed {seed}: whole, filter, test {', '.join(f'{v:.1f}' for v in score[n, arm])}; {lo.by_mark(y, r)}; lean E W S {np.round(lean, 0).tolist()}")
                print(f"      {lo.line(rain.sample(bog), rain)}")
        names = list(drawn(folder))
        for arm in ("even", "A", "B", "AB"):
            if not all((n, arm) in score for n in names):
                continue
            fall = np.array([score[n, "none"] - score[n, arm] for n in names])
            nation = np.array([np.log((tells[n, arm][:3] + 0.1) / (tells[n, "none"][:3] + 0.1)) for n in names])
            ok, more = (fall[:, 1:] >= 3.8).all(1), nation[:, 1] < np.minimum(nation[:, 2], 0)
            print(f"seed {seed}, {arm}: joint falls, filter {fall[:, 1].round(1).tolist()}, test {fall[:, 2].round(1).tolist()}; 3.8 on both in {ok.sum()} of 6; change as a share, England {(100 * np.expm1(nation[:, 0])).round().tolist()}, Wales {(100 * np.expm1(nation[:, 1])).round().tolist()}, Scotland {(100 * np.expm1(nation[:, 2])).round().tolist()}; Wales falls by more in {more.sum()}; {'KEEP' if ok.sum() >= 4 and more.sum() >= 4 else 'drop'}")
            for n in names:
                s = tells[n, arm][2]
                if 20 <= s <= 35:
                    print(f"      Scotland in 20 to 35 %: {n}, Scotland {s:.1f}, Wales {tells[n, arm][1]:.1f}")
    print("line of 14.2 passed on both halves:", [k for k, v in score.items() if (v[1:] <= lo.LINE).all()] or "none")


if __name__ == "__main__":
    {"back": back, "like": like, "spells": spells, "prove": prove, "grow": grow, "judge": judge}[sys.argv[1]](*sys.argv[2:])
