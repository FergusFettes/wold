"""Leaked water that comes out lower on the same slope (slope_return.yaml). A switch of this experiment: nothing in src/ is touched, and at share 0 the engine's own class is used.

RANGE is the worktree of exp/leak-range at 83c4f36, read only: its src and experiments lead PYTHONPATH, with PYTHONDONTWRITEBYTECODE=1, NUMBA_CACHE_DIR elsewhere, WOLD_RAW_PATH set.
uv run --with scikit-learn python experiments/slope_return.py prove RANGE                    share 0 to the bit, and the books, on made-up inputs; no mark is read
uv run --with scikit-learn python experiments/slope_return.py draws RANGE KEPT               the ten draws and the ground
uv run --with scikit-learn python experiments/slope_return.py grow RANGE KEPT CORES          each at shares of a half and one, and the near five so at twice their leak; nought is on disk from exp/leak-range
uv run --with scikit-learn python experiments/slope_return.py today RANGE KEPT CORES         water of today under what was grown: rivers and wet ground
uv run --with scikit-learn python experiments/slope_return.py judge RANGE KEPT RIVALS OUT STORE COUNTRIES TENTHS POINTS
uv run --with scikit-learn python experiments/slope_return.py seeds RANGE KEPT CORES         ninth round: old leak, shares of nought and a half, on other seeds and on draws the law was not seen on
uv run --with scikit-learn python experiments/slope_return.py lead RANGE KEPT RIVALS OUT STORE COUNTRIES TENTHS POINTS   its verdict, with the derived mark for dates
uv run --with scikit-learn python experiments/slope_return.py where RANGE KEPT               whose soils the law wets"""

import contextlib
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import error_bars as eb
import numpy as np
import whole_range as wr

from wold.engine import Engine
from wold.engine.core import FLUXES

NEAR, SHARES, WAIT = ("c0106", "c0061", "b0058", "c0075", "c0049"), (0.5, 1.0), 20.0
UNSEEN = ("d0031", "d0083", "d0064")
ARMS = {"": 1, "-twice": 2}  # the leak against the draw's own: a told arm and the judged one
TAILS = ("0.0", *(f"{share}{arm}" for arm in ARMS for share in ("0.5", "1.0", "1.0-even")))
DAYS, STREAM = 30.4375, FLUXES.index("stream")


def gives(square, slope):
    """(who gives, who takes, part): each fifth's water goes in equal parts to every gentler fifth of its square; the gentlest gives to the stream alone."""
    order = np.argsort(square, kind="stable")
    a, b, w = [], [], []
    for q in np.split(order, np.flatnonzero(np.diff(square[order])) + 1):
        for j in q:
            lower = q[slope[q] < slope[j]]
            a += [j] * len(lower)
            b += list(lower)
            w += [1 / max(len(lower), 1)] * len(lower)
    return np.array(a, int), np.array(b, int), np.array(w, float)


def returning(square, slope, share, wait=WAIT, even=False, keep=None):
    """The engine with what leaks held in a store that empties in `wait` days on its way to the stream, and `share` of that outflow offered to the gentler ground of the same square as it goes.
    A layer takes what it has room for; the rest goes on to the stream. `even`: a control, offered alike to all ground of the square. `keep`: a list, given each month's slow water that still reaches the stream, mm."""
    square = np.asarray(square)
    if even:
        a, b = (v.ravel() for v in np.nonzero(square[:, None] == square[None]))
        w = 1 / np.bincount(a)[a]
    else:
        a, b, w = gives(square, np.asarray(slope))
    n, left = len(square), np.exp(-DAYS / wait)
    late = wait / DAYS * (1 - left)  # of a month's even leak, what is still on its way at its end

    class Returning(Engine):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.books[..., STREAM] += self.state["table"]  # the first water is no leak
            self.state["table"] = np.zeros_like(self.state["table"])
            self._owed, self._last = np.zeros(n), np.zeros(n)

        def _month(self, climate, m, offer):
            self._recession = np.full_like(self._recession, 1e15)  # the store below is emptied here, not there
            self._feed = np.ascontiguousarray(np.broadcast_to(offer.reshape(-1, 1), self._feed.shape), float).copy()
            return self.month(*(climate[k][..., m] for k in ("tas", "pr", "pet")))["deep"]

        def year(self, climate, keep_=False):
            deep = []
            for m in range(12):
                under = self.state["table"][0].copy()
                told = under * (1 - left) + self._last * (1 - late)  # the month's outflow if it leaks as the last did
                give = np.maximum(share * told + self._owed, 0)
                offer = np.bincount(b, give[a] * w, n)
                if keep is not None:
                    was, book, seen = {k: v.copy() for k, v in self.state.items()}, self.books.copy(), self.seen.copy()
                    self._month(climate, m, 0 * offer)
                    without = (self.books - book)[0, :, STREAM]
                    self.state, self.books, self.seen = was, book, seen
                    before = self.books[0, :, STREAM].copy()
                deep.append(self._month(climate, m, offer))
                leak = self.state["table"][0] - under
                out = under * (1 - left) + leak * (1 - late)
                if keep is not None:
                    keep.append(out - (without - (self.books[0, :, STREAM] - before)))
                self.state["table"] = self.state["table"] - out[None]
                self.books[0, :, STREAM] += out
                self._owed, self._last = self._owed + share * out - give, leak
            return {"water_depth": np.stack(deep, -1)}

    return Returning


@contextlib.contextmanager
def leaking(times):
    """Every draw's leak `times` its own, and nothing else of it changed."""
    own = wr.values
    with patch.object(wr, "values", lambda u: (w := own(u)) | {"leak": times * w["leak"]}) if times != 1 else contextlib.nullcontext():
        yield


def one(job):
    u, rows, share, times, seed = (*job, 0)[:5]
    i, k = rows
    if not share:
        with leaking(times):
            return wr.one(("kept", u, "", rows, seed))
    with leaking(times), patch.object(eb, "Engine", returning(i, eb.GROUND["slope"][i, k], share)):
        return wr.one(("kept", u, "", rows, seed))


def prove(folder):
    g = eb.load(str(Path(folder) / "out/prepared.npz"))
    spare = (g["pr"] - g["sun"]).sum(1)
    some = np.random.default_rng(3).choice(np.flatnonzero((spare > 300) & g["there"].all(1)), 12, replace=False)
    i, k = np.repeat(np.sort(some), 5), np.tile(np.arange(5), 12)
    u = np.full(len(wr.NAMES), 0.5)
    u[0] = 0.85  # a leak of 2.2 mm a day; no draw of the ten
    plain = wr.one(("kept", u, "", (i, k), 0))
    with patch.object(eb, "Engine", returning(i, g["slope"][i, k], 0.0)):
        nought = wr.one(("kept", u, "", (i, k), 0))
    print("through the new class at share 0, the same to the bit:", {q: bool((plain[q] == nought[q]).all()) for q in plain})
    for share, wait, even in ((0.5, 20, False), (1.0, 20, False), (1.0, 45, False), (1.0, 20, True)):
        made, seen = [], []
        cls = returning(i, g["slope"][i, k], share, wait, even)

        class Watched(cls):
            def __init__(self, *args, **kw):
                super().__init__(*args, **kw)
                made.append(self)

            def year(self, climate, keep_=False):
                got = super().year(climate)
                seen.append([np.abs(self.residual()).max(), np.abs(self._owed).max(), self.state["table"].min()])
                return got

        t = time.time()
        with patch.object(eb, "Engine", Watched):
            wr.one(("kept", u, "", (i, k), 0))
        e, s = made[0], np.array(seen)
        print(f"share {share}, wait {wait}, even {even}: books out by at most {s[:, 0].max():.1e} mm over {len(s)} years; promised and not yet offered at most {s[:, 1].max():.1f} mm; least store {s[:, 2].min():.1e}; {time.time() - t:.0f} s for {len(i)} fifths")
        del e


def draws(folder, kept):
    whole = Path(folder) / "out/whole"
    u = {p.stem: np.load(p)["u"] for p in sorted(whole.glob("a[0-9]*.npz"))}
    near = {n: np.load(whole / f"{n}.npz")["u"] for n in NEAR}
    names = [n for n, v in u.items() if wr.values(v)["leak"] >= 0.4]
    far = []
    for _ in range(5):
        known = np.array([*near.values(), *(u[n] for n in far)])
        far.append(max(names, key=lambda n: np.min(((u[n] - known) ** 2).sum(1))))
    with np.load(whole.parent / "whole-sample.npz") as z, np.load(whole.parent / "prepared.npz") as g, np.load(Path(kept) / "low-books.npz") as b:
        sample, basin, there = np.unique(z["at"][:, 0]), np.unique(b["i"]), g["there"]
    squares = np.union1d(sample, basin)
    i, k = np.nonzero(there[squares])
    np.savez(Path(kept) / "return-plan.npz", names=[*near, *far], u=[*near.values(), *(u[n] for n in far)], at=np.stack([squares[i], k]), basin=np.isin(squares[i], basin))
    for n, v in (near | {n: u[n] for n in far}).items():
        w = wr.values(v)
        print(f"  {n}: leak {w['leak']:.2f}, depth {w['depth']:.2f}, side {w['side']:.2f}, moss level {w['moss_level']:.2f}, limit of warmth {'on' if w['warm'] < 0.5 else 'off'}")
    print(f"{len(names)} first draws leak 0.4 mm a day or more; {len(squares)} squares, {len(i)} fifths, {len(basin)} squares in the rivers' basins")


def plan(kept):
    with np.load(Path(kept) / "return-plan.npz") as z:
        return {k: z[k] for k in z.files}


def bits(square, many):
    """Rows by whole squares, as the fifths of one answer to each other."""
    return [np.flatnonzero(np.isin(square, q)) for q in np.array_split(np.unique(square), many)]


def grow(folder, kept, cores):
    p, t, ground = plan(kept), time.time(), str(Path(folder) / "out/prepared.npz")
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        for n, u in zip(p["names"], p["u"], strict=True):
            for arm, share in ((a, s) for a in ARMS for s in SHARES):
                to, at = Path(kept) / f"return-{n}-{share}{arm}.npz", p["at"]
                if to.exists() or (arm and n not in NEAR):
                    continue
                cut = bits(at[0], 24)
                got = list(pool.map(one, [(u, (at[0][b], at[1][b]), share, ARMS[arm]) for b in cut]))
                save = {}
                for v in got[0]:
                    save[v] = np.zeros(at.shape[1], "f4")
                    for b, g in zip(cut, got, strict=True):
                        save[v][b] = g[v]
                np.savez_compressed(to, u=u, at=at, **save)
                print(f"{to.name} {time.time() - t:.0f} s", flush=True)


def water(job):
    """Twenty years of today's air over ground that keeps the peat it has: slow water that reaches the stream each month, mm, and how often water stands within 0.3 m in months of 5.5 degC or more."""
    import leak_low_flows as low

    u, (i, k), deep, share, even, times = job
    keep, g = [], eb.GROUND
    cls = returning(i, g["slope"][i, k], share, WAIT, even, keep)
    with leaking(times):
        wet, months = low.now(u, i, k, deep, cls, 20)
    return np.array(keep[-240:]).T, wet, months


def today(folder, kept, cores):
    p, ground = plan(kept), str(Path(folder) / "out/prepared.npz")
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        for n, u in zip(p["names"], p["u"], strict=True):
            if n not in NEAR:
                continue
            with np.load(Path(folder) / f"out/whole/full-{n}-0.npz") as z:
                whole = z["deep"]
            for tail in TAILS:
                share, even, arm = float(tail.split("-")[0]), "even" in tail, "-twice" if "twice" in tail else ""
                i, k = p["at"]
                deep = whole[i, k] if not share or even else np.load(Path(kept) / f"return-{n}-{share}{arm}.npz")["deep"]
                cut = bits(i, 12)
                got = list(pool.map(water, [(u, (i[b], k[b]), deep[b].astype(float), share, even, ARMS[arm]) for b in cut]))
                save = [np.zeros((len(i), *v.shape[1:]), "f4") for v in got[0]]
                for b, v in zip(cut, got, strict=True):
                    for to, x in zip(save, v, strict=True):
                        to[b] = x
                np.savez_compressed(Path(kept) / f"return-today-{n}-{tail}.npz", slow=save[0], wet=save[1], deep=deep)
    print("done")


def rivers(folder, kept):
    """Slow water of wold beside the sums kept from the gauges (leak_outsider.yaml, seventh round); no gauge is opened."""
    most = {"winter": 1.61 * 1.15, "summer": 0.48 * 1.15}
    p, b = plan(kept), np.load(Path(kept) / "low-books.npz")
    row, of = b["row"][b["row"] >= 0], b["of"][b["row"] >= 0]
    days = np.tile([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 20)
    month = np.tile(np.arange(1, 13), 20)
    print(f"slow water that reaches the stream, mm a day, mean of {len(np.unique(of))} basins: November to March, for at most {most['winter']:.2f}; lowest tenth of the months of June to August, for at most {most['summer']:.2f}")
    for n in NEAR:
        for tail in TAILS:
            slow = np.load(Path(kept) / f"return-today-{n}-{tail}.npz")["slow"] / days
            by = np.zeros((p["at"][0].max() + 1, 240))
            np.add.at(by, p["at"][0], slow)
            by /= np.maximum(np.bincount(p["at"][0]), 1)[:, None]
            basin = np.stack([by[row[of == j]].mean(0) for j in np.unique(of)])
            w, s = basin[:, np.isin(month, (11, 12, 1, 2, 3))].mean(), np.quantile(basin[:, np.isin(month, (6, 7, 8))], 0.1, 1).mean()
            print(f"  {n}, share {tail}: {w:.2f}{'' if w <= most['winter'] else ' over'}; {s:.2f}{'' if s <= most['summer'] else ' over'}")


def feet(folder, kept):
    """Wet ground off deep peat, square by square, beside maps of it, with rain to spare, slope and warmth taken out of both: the soil map's gleys and peaty tops in Scotland, mapped fen, flush and reedbed in England. Building squares of each."""
    from scipy.stats import rankdata

    p = plan(kept)
    g = np.load(Path(folder) / "out/prepared.npz")
    with np.load(Path(kept) / "cold-soils.npz") as z:
        where, share = {tuple(v): j for j, v in enumerate(z["at"])}, z["share"]
    with np.load(Path(__file__).parents[1] / "checks/data/wet_ground_build.npz") as z:
        dealt, fen = z["dealt"] > 0, sum(np.nan_to_num(z[k].astype(float)) for k in ("fen", "flush", "reed"))
    i = p["at"][0]
    squares = np.unique(i)
    at = g["at"][squares]
    j = np.array([where.get(tuple(v), -1) for v in at])
    land = {"Scotland, soil map": (j >= 0, share[j][:, [1, 6]].sum(1), share[j][:, 0]), "England, fen map": (dealt[tuple(at.T)] & (j < 0), fen[tuple(at.T)], np.zeros(len(at)))}
    for name, (on, mapped, peat) in land.items():
        sq, n = squares[on], on.sum()
        y = rankdata(mapped[on]) / n
        x = np.column_stack([np.ones(n), *(rankdata(v) / n for v in ((g["pr"] - g["sun"])[sq].sum(1), g["slope"][sq].mean(1), g["tas"][sq].mean(1))), peat[on]])
        block = at[on][:, 0] // 50 * 1000 + at[on][:, 1] // 50
        of, rng = [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(1)
        again = [np.concatenate([of[v] for v in rng.integers(len(of), size=len(of))]) for _ in range(500)]

        def like(a, q):
            return np.corrcoef(*(v[q] - x[q] @ np.linalg.lstsq(x[q], v[q], rcond=None)[0] for v in (a, y)))[0, 1]  # noqa: B023

        print(f"{name}: {n} squares, {(mapped[on] > 0).sum()} with any; likeness of wold's wet ground off deep peat to the map's, then what the law adds, 5 to 95 % over {len(of)} blocks of 50 km")
        for d in NEAR:
            was = None
            for tail in TAILS:
                z = np.load(Path(kept) / f"return-today-{d}-{tail}.npz")
                each = (np.bincount(i, np.where(z["deep"] < 0.5, z["wet"], 0), squares.max() + 1) / np.maximum(np.bincount(i, minlength=squares.max() + 1), 1))[sq]
                a = rankdata(each) / n
                was = a if was is None else was
                gain = [like(a, q) - like(was, q) for q in again]
                print(f"  {d}, share {tail}: wet {100 * each.mean():.0f} % of ground; {like(a, np.arange(n)):+.3f}; adds {np.mean(gain):+.3f} ({np.quantile(gain, 0.05):+.3f} to {np.quantile(gain, 0.95):+.3f})")


def judge(folder, kept, rivals, out, store, countries, tenths, points):
    import whole_last as wl

    f, p = Path(folder) / "out", plan(kept)
    t = wl.told([str(f / "prepared.npz"), rivals, out, store, countries, str(f), tenths, str(f / "whole-sample.npz"), str(f / "whole"), points])
    wl.T = t
    ratio = [wl.ratios(t, h) for h in range(3)]
    at = {(a, b): n for n, (a, b) in enumerate(p["at"].T)}
    rows = np.array([at[tuple(v)] for v in t.z["at"]])
    gain, told_, half_ = {}, {}, {}
    for n in p["names"]:
        for share in (0.0, *(f"{s}{a}" for a in (ARMS if n in NEAR else [""]) for s in SHARES)):
            if share:
                z = np.load(Path(kept) / f"return-{n}-{share}.npz")
                z = {k: z[k][rows] for k in ("deep", "start", "season", "down")}
            else:
                z = dict(np.load(f / f"whole/{n}.npz"))
                z["down"] = np.load(f / f"last/down-{n}.npz")["down"]
            r, bog, v = t(z), (z["deep"][t.nat] >= t.cut) * t.z["share"], []
            for h, q in enumerate(t.halves):
                v.append({k: r[h][k] if k != "down" else wl.middle(z["down"][t.nat], bog * (q & t.s.known)[t.r]) for k in wl.KEYS})
            s = [float(wl.joint(v[h], ratio[h])) for h in range(3)]
            gain[n, share], told_[n, share] = s, v[0]
            half_[n, share] = [q["dates"] for q in v[1:]]
            print(f"  {n}, share {share}: joint {s[0]:.1f}, halves {s[1]:.1f}, {s[2]:.1f}; " + ", ".join(f"{k} {x:.2f}" for k, x in v[0].items()))
    for share, name, who in [(f"{s}{a}", name, who) for a in ARMS for s in SHARES for name, who in {"near": p["names"][:5], "far": p["names"][5:]}.items() if not a or name == "near"]:
        d = np.array([np.subtract(gain[n, 0.0], gain[n, share]) for n in who])
        print(f"share {share}, {name}: falls by {d[:, 0].round(1).tolist()}; on both halves in {(d[:, 1:] > 0).all(1).sum()}; 3.8 or more and both halves in {((d[:, 0] >= 3.8) & (d[:, 1:] > 0).all(1)).sum()} of 5; best draw {min(gain[n, 0.0][0] for n in who):.1f} at nought, {min(gain[n, share][0] for n in who):.1f} with it")
    with np.load(f / "spread/sets.npz") as z, np.load(f / "spread/sample.npz") as s:
        sets, where = [str(v) for v in z["names"]], {tuple(v): n for n, v in enumerate(s["at"])}
    rows = np.array([where[tuple(v)] for v in t.z["at"]])
    print("Wales's rise over England's, each against share 0 at the draw's own leak; 1 or more in all five near draws kills the law in that arm")
    for a in ARMS:
        for s in SHARES:
            print(f"  share {s}{a}: {[round(float((told_[n, f'{s}{a}']['Wales'] / told_[n, 0.0]['Wales']) / (told_[n, f'{s}{a}']['England'] / told_[n, 0.0]['England'])), 2) for n in NEAR]}")
    print("told, not judged: dates met, %, on the filter half and the test half; then the joint score of each")
    for (n, share), q in half_.items():
        print(f"  {n}, share {share}: {q[0]:.0f}, {q[1]:.0f}; {gain[n, share][1]:.1f}, {gain[n, share][2]:.1f}")
    print("the rival: no water returned, and another leak for the same draw (spread_leak.yaml's saved runs)")
    for n in (v for v in p["names"] if v in sets):
        told = []
        for x in sorted((f / "spread").glob(f"s{sets.index(n):02d}-[0-9].npz")):
            z = {k: v[rows] for k, v in np.load(x).items() if k in ("deep", "start", "season", "down")}
            r = t(z)[0]
            told.append(float(wl.joint({k: r[k] if k != "down" else wl.middle(z["down"][t.nat], (z["deep"][t.nat] >= t.cut) * t.z["share"] * t.s.known[t.r]) for k in wl.KEYS})))
        print(f"  {n}: at six leaks from 0.05 to 12 mm a day {np.round(told, 1).tolist()}; at its own {gain[n, 0.0][0]:.1f}; with the law {[round(v[0], 1) for (m, x), v in gain.items() if m == n and x]}")
    rivers(folder, kept)
    feet(folder, kept)


def lot():
    return [(n, s) for s in (1, 2, 0) for n in ((*NEAR, *UNSEEN) if s else UNSEEN)]


def seeds(folder, kept, cores):
    p, f, t = plan(kept), Path(folder) / "out", time.time()
    with np.load(f / "whole-sample.npz") as z:
        sample = z["at"].T
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(str(f / "prepared.npz"),)) as pool:
        for n, seed in lot():
            home = f / ("whole" if n in NEAR else "last")
            u = np.load(home / f"{n}.npz")["u"]
            for share, at in ((0.0, sample), (0.5, p["at"])):
                to = Path(kept) / f"lead-{n}-{share}-{seed}.npz"
                if to.exists():
                    continue
                cut = bits(at[0], 24)
                got = list(pool.map(one, [(u, (at[0][b], at[1][b]), share, 1, seed) for b in cut]))
                save = {v: np.zeros(at.shape[1], "f4") for v in got[0]}
                for b, g in zip(cut, got, strict=True):
                    for v in save:
                        save[v][b] = g[v]
                np.savez_compressed(to, u=u, at=at, **save)
                same = "" if share else f"; deep and start the same to the bit as the draw grown whole: {all((save[v] == np.load(home / f'full-{n}-{seed}.npz')[v][at[0], at[1]]).all() for v in ('deep', 'start'))}"
                print(f"{to.name} {time.time() - t:.0f} s{same}", flush=True)


def lead(folder, kept, rivals, out, store, countries, tenths, points, only=None):
    import whole_dates as wd
    import whole_last as wl

    f, p = Path(folder) / "out", plan(kept)
    t = wl.told([str(f / "prepared.npz"), rivals, out, store, countries, str(f), tenths, str(f / "whole-sample.npz"), str(f / "whole"), points])
    ratio = [wl.ratios(t, h) for h in range(3)]
    at = {(a, b): n for n, (a, b) in enumerate(p["at"].T)}
    rows = np.array([at[tuple(v)] for v in t.z["at"]])

    def marks(z):
        r, bog = t(z), (z["deep"][t.nat] >= t.cut) * t.z["share"]
        v = [{k: r[h][k] if k != "down" else wl.middle(z["down"][t.nat], bog * (q & t.s.known)[t.r]) for k in wl.KEYS} for h, q in enumerate(t.halves)]
        return v, [float(wd.joint(v[h], ratio[h], h)) for h in range(3)]

    falls, rise = {}, {}
    for n, seed in [(n, 0) for n in NEAR] if only else [*((n, 0) for n in NEAR), *lot()]:
        if n in NEAR and not seed:
            a = dict(np.load(f / f"whole/{n}.npz")) | {"down": np.load(f / f"last/down-{n}.npz")["down"]}
            b = np.load(Path(kept) / f"return-{n}-0.5.npz")
        else:
            a, b = (np.load(Path(kept) / f"lead-{n}-{s}-{seed}.npz") for s in (0.0, 0.5))
        (v, s), (w, q) = marks(a), marks({k: b[k][rows] for k in ("deep", "start", "season", "down")})
        falls[n, seed], rise[n, seed] = np.subtract(s, q), [w[0][k] / v[0][k] for k in ("England", "Wales")]
        print(f"  {n}, seed {seed}: joint {s[0]:.1f} to {q[0]:.1f}; halves {s[1]:.1f}, {s[2]:.1f} to {q[1]:.1f}, {q[2]:.1f}; falls {falls[n, seed].round(1).tolist()}; England up {rise[n, seed][0]:.2f} times, Wales {rise[n, seed][1]:.2f}")
        for lab, x in (("nought", v[0]), ("a half", w[0])):
            print(f"    {lab}: " + ", ".join(f"{k} {y:.2f}" for k, y in x.items()) + "; most of the score " + ", ".join(f"{k} {float(y):.1f}" for k, y in sorted(wd.squares(x, {}, 0).items(), key=lambda e: -e[1])[:3]))
    if only:
        return
    a = {(n, s): bool(falls[n, s][0] >= 3.8 and (falls[n, s][1:] > 0).all()) for n in ("c0061", "b0058", "c0075") for s in (1, 2)}
    b = {n: float(np.mean([falls[n, s][0] for s in range(3)])) for n in UNSEEN}
    c = {n: np.mean([rise[n, s] for s in range(3)], 0) for n in UNSEEN}
    good = all(a.values()), sum(x >= 3.8 for x in b.values()) >= 2, all(x[0] > x[1] for x in c.values())
    print(f"(a) {'holds' if good[0] else 'fails'}: {a}")
    print(f"(b) {'holds' if good[1] else 'fails'}: mean fall { {n: round(x, 1) for n, x in b.items()} }")
    print(f"(c) {'holds' if good[2] else 'fails'}: England, Wales, mean of seeds { {n: x.round(2).tolist() for n, x in c.items()} }")
    print("PASSES" if all(good) else "FAILS: the law is dropped for good")


def where(folder, kept):
    """Scotland's building squares: the soils of the squares that the law wets, all wet ground counted, deep peat with it. Old leak, share of a half, seed 0."""
    p, g = plan(kept), np.load(Path(folder) / "out/prepared.npz")
    with np.load(Path(kept) / "cold-soils.npz") as z:
        of, soil = {tuple(v): j for j, v in enumerate(z["at"])}, z["share"][:, :8]
    i, k = p["at"]
    j = np.array([of.get(tuple(v), -1) for v in g["at"][i]])
    on = j >= 0
    i, k, soil = i[on], k[on], soil[j[on]]
    mapped = soil[:, [0, 1, 6]].sum(1)
    bare, deg = mapped < 0.2, np.degrees(np.arctan(g["slope"][i, k]))
    spare = (g["pr"] - g["sun"])[i].sum(1)
    names = ("deep peat", "peaty tops", "peat on rock", "mountain", "rock", "free draining", "wet mineral", "other")
    print(f"{len(np.unique(i))} squares; under a fifth of the square mapped as peat, gley or peaty top: {100 * bare.mean():.0f} % of ground")
    for n in NEAR:
        a, b = (np.load(Path(kept) / f"return-today-{n}-{x}.npz")["wet"][on] for x in ("0.0", "0.5"))
        new = np.maximum(b - a, 0)
        odd = new * bare
        kinds = (odd[:, None] * soil).sum(0) / odd.sum()
        half = lambda x, w: np.interp(0.5, np.cumsum(w[np.argsort(x)]) / w.sum(), np.sort(x))  # noqa: E731
        print(f"  {n}: ground newly wet {100 * new.mean():.1f} % of all; {100 * odd.sum() / new.sum():.0f} % of it where the map has little wet ground, {100 * (new * (1 - mapped)).sum() / new.sum():.0f} % on soils not mapped wet")
        print("    soils there: " + ", ".join(f"{names[q]} {100 * kinds[q]:.0f} %" for q in np.argsort(-kinds)[:3]) + "; all such squares: " + ", ".join(f"{names[q]} {100 * soil[bare][:, q].mean():.0f} %" for q in np.argsort(-kinds)[:3]))
        print(f"    middle slope {half(deg, odd):.1f} degrees for {np.median(deg[bare]):.1f}, rain to spare {half(spare, odd):.0f} mm for {np.median(spare[bare]):.0f}; of it under wold's deep peat {100 * (odd * (np.load(Path(kept) / f'return-today-{n}-0.5.npz')['deep'][on] >= 0.5)).sum() / odd.sum():.0f} %")


if __name__ == "__main__":
    {"seeds": seeds, "lead": lead, "where": where, "prove": prove, "draws": draws, "grow": grow, "today": today, "judge": judge}[sys.argv[1]](*sys.argv[2:])
