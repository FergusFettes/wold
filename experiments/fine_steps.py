"""How finely must a month be cut for peat to settle, and does that rescue the search? See fine_steps.yaml. Paths as wet_hills.py.

settle CORES STEP ...   three draws at each number of steps, even rain, seed 0
refit CORES STEP        the same with the leak times CUTS
where DRAW              on ground held still: how far the water is out at few steps, with one process off at a time
mend DRAW, mended CORES STEP ...   with the engine's copy of fine_steps.diff
trees                   the same for soil under trees, as the engine runs today
judge STEP RIVALS WOLD_OUT STORE COUNTRIES TENTHS POINTS"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import error_bars as eb
import two_leaks as tl
import wet_hills as wh
import whole_range as wr
from wold.engine import core
from wold.history import peat

CUTS, SEEN = (0.15, 0.4, 2.5), (4, 10, 20, 30, 60, 120, 240)


def one(job):
    u, rows, steps = job
    with patch.dict(wr.CLOCK, steps=steps):
        return wr.one(("s", u, "", rows, 0))


class Last(core.Engine):
    def __init__(self, *a, **kw):
        super().__init__(*a, **(kw | {"spill_last": True}))


def one_mended(job):
    with patch.object(eb, "Engine", Last):
        return one(job)


def leaking(u, cut):
    lo, hi, _ = wr.INPUTS["leak"]
    u = u.copy()
    u[0] += np.log(cut) / np.log(hi / lo)
    return u


def path(kept, n, steps, cut, mended=False):
    if mended:
        return Path(kept) / f"mended-{n}-{steps}-{cut}.npz"
    if steps == 10:
        return Path(kept) / (f"wet-{n}-none-0.npz" if cut == 1 else f"back-{n}-none-{cut}.npz")
    return Path(kept) / f"fine-{n}-{steps}-{cut}.npz"


def run(folder, kept, cores, jobs, mended=False):
    at, t, ground = np.load(Path(folder) / "out/whole-sample.npz")["at"].T, time.time(), str(Path(folder) / "out/prepared.npz")
    u = wh.drawn(folder)
    with ProcessPoolExecutor(int(cores), initializer=tl.loam, initargs=(ground,)) as pool:
        for n, steps, cut in jobs:
            to, begun = path(kept, n, steps, cut, mended), time.time()
            if to.exists():
                continue
            bits = np.array_split(np.arange(at.shape[1]), 25)
            got = list(pool.map(one_mended if mended else one, [(leaking(u[n], cut) if cut != 1 else u[n], (at[0][b], at[1][b]), steps) for b in bits]))
            np.savez_compressed(to, **{v: np.concatenate([z[v] for z in got]) for v in got[0]}, took=time.time() - begun)
            print(f"{to.name} {time.time() - begun:.0f} s, {time.time() - t:.0f} in all", flush=True)


def settle(folder, kept, cores, *steps):
    run(folder, kept, cores, [(n, int(s), 1) for s in steps for n in wh.NEAR])


def mended(folder, kept, cores, *steps):
    """With the engine's copy of fine_steps.diff."""
    run(folder, kept, cores, [(n, int(s), c) for s in steps for n in wh.NEAR for c in ((1,) if int(s) != 20 else (1, *CUTS))], True)


def refit(folder, kept, cores, steps):
    run(folder, kept, cores, [(n, int(steps), c) for n in wh.NEAR for c in CUTS])


def off(what):
    """An Engine with one way for water to go shut, on ground whose own shape stays."""

    class Shut(core.Engine):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._shut()

        def reshape(self, *a, **kw):
            got = super().reshape(*a, **kw)
            self._shut()
            return got

        def _shut(self):
            if what == "leak":
                self._sink, self._law = np.full_like(self._sink, 1e-9), np.zeros_like(self._law)
            if what == "side":
                self._fall, self._loose = np.zeros_like(self._fall), np.where(self._loose > 0, 1e7, 0.0)
                self._seep = np.full_like(self._seep, 1e12)
            if what == "moss":
                self._moss = np.zeros_like(self._moss)

        def year(self, climate, keep=False):
            return super().year(climate | ({"pet": 0 * climate["pet"]} if what == "thirst" else {}), keep)

    return Shut


def still(u, rows, depth, steps, what, **rule):
    """The last ten years' water, m down (rows), on ground whose peat stays at `depth`; and where it stands at the end of December."""
    told, made, grow = [], [], eb.grow
    lost = wr.values(u)["washed"] / 1000 / wr.values(u)["density"]

    class Kept(off(what)):
        def __init__(self, *a, **kw):
            super().__init__(*a, **(kw | rule))
            made.append(self)

    def watched(*a, **kw):
        told.append(kw["told"])
        return grow(*a, **kw)

    with ExitStack() as held:
        held.enter_context(patch.dict(wr.CLOCK, steps=steps, every=2000))
        held.enter_context(patch.object(peat, "thicken", lambda was, water, tas, years, **kw: (depth + lost * years * (depth > 0))[None]))
        held.enter_context(patch.object(eb, "Engine", Kept))
        held.enter_context(patch.object(eb, "grow", watched))
        wr.one(("s", u, "", rows, 0))
    e = made[0]
    shape = (len(depth),)
    b, sy, lo, h = (np.broadcast_to(v, (1, *shape, 1))[0, :, 0] for v in (e._base, e._held_yield, e._loose, e.state["held"]))
    return told[0][-1][0].mean((0, -1)), np.array([core._depth(*v) for v in zip(h, b, sy, lo, strict=True)])


def where(folder, kept, name):
    tl.loam(str(Path(folder) / "out/prepared.npz"))
    g, at = eb.GROUND, np.load(Path(folder) / "out/whole-sample.npz")["at"]
    spare, u = (g["pr"] - g["sun"]).sum(1)[at[:, 0]], wh.drawn(folder)[name]
    deep = np.load(path(kept, name, 10, 1))["deep"].astype(float)
    rng = np.random.default_rng(1201)
    for lab, q in (("bog", np.flatnonzero((deep >= 0.3) & (spare > 700))), ("bare soil", np.flatnonzero(spare > 700))):
        b = np.sort(rng.choice(q, min(150, len(q)), replace=False))
        rows, h = tuple(at[b].T), deep[b] if lab == "bog" else np.zeros(len(b))
        for what in ("nothing", "leak", "side", "thirst", *(["moss"] if lab == "bog" else [])):
            true, stood = still(u, rows, h, 480, what)
            text = []
            for n in (4, 10, 20, 30, 60, 120):
                got, now = still(u, rows, h, n, what)
                d, s = 100 * (got - true), 100 * (now - stood)
                text.append(f"{n}: {np.median(d):+.1f} ({np.quantile(d, 0.1):+.1f} to {np.quantile(d, 0.9):+.1f}), at a step's end {np.median(s):+.1f}")
            print(f"{name}, {lab}, {len(b)} fifths, {what} shut; water at 480 steps {100 * np.median(true):.1f} cm down; out by, cm, at steps " + "; ".join(text), flush=True)


def mend(folder, kept, name):
    """With the engine's copy of fine_steps.diff: a step that leaks as it rains, on ground held still."""
    tl.loam(str(Path(folder) / "out/prepared.npz"))
    g, at = eb.GROUND, np.load(Path(folder) / "out/whole-sample.npz")["at"]
    spare, u = (g["pr"] - g["sun"]).sum(1)[at[:, 0]], wh.drawn(folder)[name]
    deep = np.load(path(kept, name, 10, 1))["deep"].astype(float)
    rng = np.random.default_rng(1201)
    for lab, q in (("bog", np.flatnonzero((deep >= 0.3) & (spare > 700))), ("bare soil", np.flatnonzero(spare > 700))):
        b = np.sort(rng.choice(q, min(150, len(q)), replace=False))
        rows, h = tuple(at[b].T), deep[b] if lab == "bog" else np.zeros(len(b))
        true = still(u, rows, h, 480, "nothing")[0]
        for how, rule in (("as it is", {}), ("spill_last", {"spill_last": True}), ("and within_step", {"spill_last": True, "within_step": True})):
            d = {n: 100 * (still(u, rows, h, n, "nothing", **rule)[0] - true) for n in (4, 10, 20, 30, 480)}
            print(f"{name}, {lab}, {how}; cm beside 480 as it is, middle (tenth to nine tenths): " + "; ".join(f"{n}: {np.median(v):+.1f} ({np.quantile(v, 0.1):+.1f} to {np.quantile(v, 0.9):+.1f})" for n, v in d.items()), flush=True)


def trees(folder, kept):
    """Hill soil over a layer leaking 0.2, 1 and 2 mm a day, and bog under grass, in today's settings: 4 steps with the month's mean."""
    from wold.engine.core import Engine, Places
    from wold.settings import NAMED

    tl.loam(str(Path(folder) / "out/prepared.npz"))
    g, at = eb.GROUND, np.load(Path(folder) / "out/whole-sample.npz")["at"]
    spare = (g["pr"] - g["sun"]).sum(1)[at[:, 0]]
    i, k = at[np.sort(np.random.default_rng(1202).choice(np.flatnonzero(spare > 300), 200, replace=False))].T
    n, one_ = len(i), np.ones((len(i), 1))
    m = {"tas": g["tas"][i].astype(float), "pr": g["pr"][i].astype(float), "pet": g["sun"][i].astype(float)}
    for lab, cover, leak, bog in (("trees, no layer", "forest", None, False), *((f"trees, layer leaking {v}", "forest", v, False) for v in (0.2, 1.0, 2.0)), ("open bog, 2 m, no leak", "grass", None, True)):
        got = {}
        for steps in (4, 20, 480):
            p = Places([""] * n, ["lower_slope"], one_, (2.0 if bog else 0.6) * one_, 100 * one_, 0.5 * one_, g["texture"][i][:, None], bog=np.full(n, bog), plain_m=np.zeros(n), to_channel=g["way"][i, k], slope=g["tan"][i, k][:, None],
                       **({} if leak is None else {"perch": 0.6 * one_, "perch_leak": leak * one_}))
            for last in (False, True) if steps == 4 else (False,):
                e, rng = Engine(p, ["detailed"], ["simple"], ["off"], cover=cover, spill_last=last, **(NAMED["standard"].but(peat_steps=steps).peat() | {"free_steps": None})), np.random.default_rng(7)
                e._open = np.full_like(e._open, core.CANOPY[cover][1])
                y = [e.year(peat.weather(m, 1, rng)) for _ in range(12)][2:]
                got[steps, last] = np.mean([v["water_depth"][0, :, 0].mean(-1) for v in y], 0), np.mean([v["index"][0, :, 0] for v in y], 0)
        d, x = got.pop((480, False))
        for (s, last), (a, b) in got.items():
            print(f"{lab}: {s} steps{', spill_last' if last else ''} beside 480: water, cm, middle {100 * np.median(a - d):+.1f}, a tenth to nine tenths {100 * np.quantile(a - d, 0.1):+.1f} to {100 * np.quantile(a - d, 0.9):+.1f}; drought index, most in nine of ten {np.quantile(np.abs(b - x), 0.9):.3f}")


def judge(folder, kept, steps, rivals, out, store, countries, tenths, points):
    import whole_last as wl
    import whole_loam as lo

    f, steps = Path(folder) / "out", int(steps)
    t = wl.told([str(f / "prepared.npz"), rivals, out, store, countries, str(f), tenths, str(f / "whole-sample.npz"), str(f / "whole"), points])
    t.z["stands"] = np.ones(len(t.z["dated"]))
    r, w = [wl.ratios(t, h) for h in range(3)], np.ones((len(t.z["at"]), 1))
    score, y = {}, {}

    def read(n, s, c, m=False):
        z = np.load(path(kept, n, s, c, m))
        got = np.array([[q[k] for k in wl.KEYS] for q in tl.Mixed(t, {v: np.nan_to_num(z[v].astype("f4"))[:, None] for v in lo.V})(w)])
        s = f"{s} mended" if m else s
        score[n, s, c], y[n, s, c] = lo.scores(got, r), got[0]
        print(f"{n}, {s} steps, leak times {c}: whole, filter, test {', '.join(f'{v:.1f}' for v in score[n, s, c])}; {lo.by_mark(got, r)}; {float(z['took']) if 'took' in z.files else 0:.0f} s")

    for n in wh.NEAR:
        for s in SEEN:
            for m in (False, True):
                if path(kept, n, s, 1, m).exists():
                    read(n, s, 1, m)
        for s in (10, steps):
            for c in CUTS:
                if path(kept, n, s, c).exists():
                    read(n, s, c)
        for c in CUTS:
            if path(kept, n, 20, c, True).exists():
                read(n, 20, c, True)
    last = max(s for _, s, _ in score if isinstance(s, int))
    for n in wh.NEAR:
        print(f"{n}: England, Wales, Scotland beside {last} steps, %: " + "; ".join(f"{s}: {(100 * (y[n, s, 1][:3] / y[n, last, 1][:3] - 1)).round(1).tolist()}" for s in (*SEEN, *(f"{v} mended" for v in SEEN)) if (n, s, 1) in y))
    for n in wh.NEAR:
        mine = {s: [c for c in (*CUTS, 1) if (n, s, c) in score] for s in (10, steps)}
        if len(mine[steps]) < 4:
            continue
        best = {s: min(mine[s], key=lambda c: score[n, s, c][1]) for s in mine}
        fall, fair = score[n, 10, 1] - score[n, steps, best[steps]], score[n, 10, best[10]] - score[n, steps, best[steps]]
        wales = {}
        for s in mine:
            v = np.array(sorted([y[n, s, c][:3] for c in mine[s]], key=lambda q: q[2]))
            wales[s] = [float(np.interp(x, v[:, 2], v[:, 1], left=np.nan, right=np.nan)) for x in (20, 25)]
        less = np.subtract(wales[10], wales[steps])
        print(f"{n}: leak by the filter half times {best[steps]} at {steps} steps, {best[10]} at ten; joint falls from the draw as grown {fall.round(1).tolist()}, from ten steps' best {fair.round(1).tolist()} (whole, filter, test); Wales with Scotland at 20 and 25 %: ten {np.round(wales[10], 1).tolist()}, {steps} {np.round(wales[steps], 1).tolist()}; {'REOPENS' if (fall[1:] >= 3.8).all() or (less >= 3).any() else 'stays closed'}")
    print("passes 14.2 on both halves:", [k for k, v in score.items() if (v[1:] <= lo.LINE).all()] or "none")


if __name__ == "__main__":
    {"settle": settle, "refit": refit, "where": where, "trees": trees, "mend": mend, "mended": mended, "judge": judge}[sys.argv[1]](*sys.argv[2:])
