"""What whole_range.py's draws say: marks, stand-in, what is left, and what a reading is worth (whole_range.yaml). Called by whole_range.py."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import whole_range as wr
from scipy.stats import qmc, rankdata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

MARK, MORE = tuple(wr.MARKS), ("Britain", "store", "start", "start_hill", "depth_wet", "water_10")
NEARNESS = 0.75  # half widths
LEARN, CORES = 300, 6  # first-wave draws taught; the rest of that wave try the stand-in
PLAIN = ("place", "dates", "start", "start_hill", "water_10")  # learnt as they are, the rest as logs
READ = {  # precision, 5 to 95 % either side: a ratio, or in the thing's own unit
    "leak": 1.5, "side": 2, "side_under": 2, "thin_days": 1.5, "deep_days": 2, "moss_level": 0.05, "moss_slope": 0.01, "moss_rot": 1.15, "other_rot": 1.15, "other_warmth": 0.1, "old_rot": 1.5, "air_rot": 1.3, "density": 5, "washed": 1,
    "thirst_ground": 0.05, "thirst_bog": 0.05, "rain": 0.03, "depth": 0.05, "young": 1.5, "past": 0.25, "finer": 0.25, "warm": 0.2, "water_10": 3, "depth_wet": 1.15, "start_hill": 300,
}  # fmt: skip


def scaled(k, v):
    return np.asarray(v, float) if k in PLAIN else np.log(np.maximum(v, {"slope": 0.02, "thinning": 0.02, "store": 1e-3, "depth_wet": 1e-3}.get(k, 0.05)))


def ends(k, half, mapped):
    lo, hi = wr.MARKS[k]
    if k in mapped[0]:  # each half is judged by its own map, in the same ratio
        r = mapped[half][k] / mapped[0][k]
        return lo * r, hi * r
    return lo, hi


def miss(k, y, half, mapped):
    """How far outside its mark, in half widths of the mark; 0 inside. `y` as `scaled`. What cannot be worked out, as there is no bog, counts as 3."""
    lo, hi = ends(k, half, mapped)
    if np.isinf(hi):
        out = np.maximum(lo - y, 0) / wr.SLACK[k]
    else:
        lo, hi = np.log(lo), np.log(hi)
        out = np.maximum(np.abs(y - (lo + hi) / 2) - (hi - lo) / 2, 0) / ((hi - lo) / 2)
    return np.where(np.isfinite(out), out, 3.0)


class Stand:
    """A straight plane and a smooth rest, over the draws' inputs."""

    def __init__(self, x, y):
        q = np.isfinite(y)
        x, y = x[q], y[q]
        self.mean, self.sd = y.mean(), max(y.std(), 1e-9)
        k = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(np.full(x.shape[1], 2.0), (0.15, 50.0)) + WhiteKernel(0.02, (1e-5, 1.0))
        self.a = np.linalg.lstsq(np.c_[np.ones(len(x)), x], (y - self.mean) / self.sd, rcond=None)[0]
        self.g = GaussianProcessRegressor(k, n_restarts_optimizer=1, random_state=0).fit(x, (y - self.mean) / self.sd - np.c_[np.ones(len(x)), x] @ self.a)

    def __call__(self, x):
        return np.concatenate([(np.c_[np.ones(len(b)), b] @ self.a + self.g.predict(b)) * self.sd + self.mean for b in np.array_split(x, max(len(x) // 5000, 1))])


def learn(job):
    return Stand(*job)


def apply(job):
    return job[0](job[1])


def warm(u):
    """The limit is on or off: nothing lies between."""
    u = u.copy()
    u[:, -1] = u[:, -1] >= 0.5
    return u


def gather(t, folder):
    files = sorted([p for c in "abc" for p in Path(folder).glob(f"{c}[0-9]*.npz")])
    u, rows = [], []
    for p in files:
        z = dict(np.load(p))
        u.append(z["u"])
        rows.append(t(z))
    return np.array([p.stem[0] == "a" for p in files]), np.array(u), {(k, h): scaled(k, [r[h][k] for r in rows]) for k in MARK for h in range(3)} | {(k, 0): scaled(k, [r[0][k] for r in rows]) for k in MORE}, rows


def joint(y, half, mapped, marks=MARK):
    return np.max([miss(k, y[k, half], half, mapped) for k in marks], 0)


def main(what, ground, rivals, out, store, countries, folder, tenths, sample, whole, points):
    t = wr.Told(rivals, out, store, countries, tenths, ground, sample, points, [str(p) for p in Path(whole).glob("r0-*.npz")])
    m = t.mapped
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        first, u, y, rows = gather(t, whole)
        x = warm(u)
        print(f"{first.sum()} draws of the first wave, {(~first).sum()} of the second; mapped in the halves " + "; ".join(", ".join(f"{k} {v:.2f}" for k, v in h.items()) for h in m))
        learned = np.flatnonzero(first)[:LEARN]
        if what == "pick" or what == "stand":
            test = np.flatnonzero(first)[LEARN:] if what == "stand" else np.flatnonzero(~first)
            keys = list(y)
            stand = dict(zip(keys, pool.map(learn, [(x[learned], y[k][learned]) for k in keys]), strict=True))
            if len(test):
                tried(stand, x, y, test, m)
            if what == "pick":
                return
            far = warm(qmc.Sobol(len(wr.NAMES), seed=904).random(2**16))
            got = {(k, 1): np.concatenate(list(pool.map(apply, [(stand[k, 1], b) for b in np.array_split(far, CORES)]))) for k in MARK}
            gap = joint(got, 1, m)
            best = np.argsort(gap)[:2000]
            print(f"65,536 draws by the stand-in, filter half: all marks met by {(gap == 0).sum()}; least gap {gap.min():.2f}; the 2,000 nearest reach {gap[best[-1]]:.2f}")
            take = [best[0]]
            d = np.full(len(best), np.inf)
            for _ in range(199):  # as unlike one another as can be
                d = np.minimum(d, ((far[best] - far[take[-1]]) ** 2).sum(1))
                take.append(best[np.argmax(d)])
            np.savez(Path(whole) / "near.npz", u=far[take])
            return
        if what == "closer":
            return closer(pool, u, x, y, m, whole)
        final(pool, first, u, x, y, rows, m)


def closer(pool, u, x, y, m, whole):
    """A third wave: 75 draws about the eight nearest so far, and 75 where the stand-in, taught on all, puts the least gap on the whole."""
    rng, near = np.random.default_rng(909), np.argsort(joint(y, 0, m))[:8]
    about = np.clip(u[near[np.arange(75) % 8]] + rng.normal(0, 0.1, (75, u.shape[1])), 0, 1)
    about[:, -1] = u[near[np.arange(75) % 8], -1]
    stand = dict(zip(MARK, pool.map(learn, [(x, y[k, 0]) for k in MARK]), strict=True))
    far = warm(qmc.Sobol(len(wr.NAMES), seed=910).random(2**17))
    gap = joint({(k, 0): np.concatenate(list(pool.map(apply, [(stand[k], b) for b in np.array_split(far, CORES)]))) for k in MARK}, 0, m)
    best, take, d = np.argsort(gap)[:600], [np.argmin(gap)], np.inf
    for _ in range(74):
        d = np.minimum(d, ((far[best] - far[take[-1]]) ** 2).sum(1))
        take.append(best[np.argmax(d)])
    np.savez(Path(whole) / "closer.npz", u=np.concatenate([about, far[take]]))


def tried(stand, x, y, test, m):
    print(f"the stand-in on {len(test)} draws it has not seen: root mean square, and near the mark (within one half width of it), in half widths; calls right, %; of draws called in, how many are; more: share of variance told")
    for h, name in enumerate(("whole", "filter half", "test half")):
        text = []
        for k in MARK:
            e, real = stand[k, h](x[test]), y[k, h][test]
            unit = wr.SLACK[k] if np.isinf(wr.MARKS[k][1]) else np.log(wr.MARKS[k][1] / wr.MARKS[k][0]) / 2
            near = (miss(k, real, h, m) < 1) & np.isfinite(real)
            a, b = miss(k, e, h, m) == 0, miss(k, real, h, m) == 0
            text.append(f"{k} {np.sqrt(np.nanmean((e - real) ** 2)) / unit:.2f}, {np.sqrt(((e - real)[near] ** 2).mean()) / unit:.2f} ({near.sum()}), {100 * (a == b).mean():.0f} %, {(a & b).sum()} of {a.sum()}")
        print(f"  {name}: " + "; ".join(text))
    text = []
    for k in MORE:
        q = np.isfinite(y[k, 0][test])
        e, real = stand[k, 0](x[test])[q], y[k, 0][test][q]
        text.append(f"{k} {1 - ((e - real) ** 2).mean() / real.var():.2f} (rms {np.sqrt(((e - real) ** 2).mean()):.3g})")
    print("  " + "; ".join(text))


def final(pool, first, u, x, y, rows, m):
    zero = {(k, h): miss(k, y[k, h], h, m) == 0 for k in MARK for h in range(3)}
    for text, q in (("first wave", first), ("second and third waves", ~first)):
        if not q.any():
            continue
        print(f"{text}, {q.sum()} whole Britains. Pass each mark, %, on the whole, filter half, test half: " + "; ".join(f"{k} " + ", ".join(f"{100 * zero[k, h][q].mean():.0f}" for h in range(3)) for k in MARK))
        print("  each pair, number, on the whole: " + "; ".join(f"{a} & {b} {(zero[a, 0] & zero[b, 0])[q].sum()}" for a, b in combinations(MARK, 2)))
        for h, name in enumerate(("whole", "filter half", "test half")):
            n = np.sum([zero[k, h][q] for k in MARK], 0)
            print(f"  {name}: draws that pass 7, 6, 5, 4 marks: {[int((n == j).sum()) for j in (7, 6, 5, 4)]}; least gap {joint(y, h, m)[q].min():.2f} half widths; the three amounts {np.all([zero[k, h][q] for k in MARK[:3]], 0).sum()}")
    a = np.all([zero[k, 1] for k in MARK], 0)
    print(f"pass all on the filter half: {a.sum()}; of them on the test half: " + (", ".join(f"{k} {zero[k, 2][a].sum()}" for k in MARK) + f"; all {np.all([zero[k, 2] for k in MARK], 0)[a].sum()}" if a.any() else "none to test"))
    gap = [joint(y, h, m) for h in range(3)]
    o = np.argsort(gap[0])[:12]
    print("nearest whole Britains: gap; marks; inputs")
    for j in o:
        print(f"  {gap[0][j]:.2f}: " + ", ".join(f"{k} {rows[j][0][k]:.2f}" for k in MARK) + " | " + ", ".join(f"{k} {v:.3g}" for k, v in wr.values(u[j]).items()))
    print("which marks the twelve nearest miss: " + ", ".join(f"{k} {(~zero[k, 0][o]).sum()}" for k in MARK))

    grown(u, x, y, m)
    keys = list(y)
    if (~first).any():  # the stand-in tried again where it matters: each fifth of the second wave by one taught on all the rest
        fold = np.full(len(x), -1)
        fold[~first] = np.random.default_rng(908).permutation((~first).sum()) % 5
        jobs = [(k, f) for k in keys for f in range(5)]
        guess = {k: np.full(len(x), np.nan) for k in keys}
        for (k, f), model in zip(jobs, pool.map(learn, [(x[fold != f], y[k][fold != f]) for k, f in jobs]), strict=True):
            guess[k][fold == f] = model(x[fold == f])
        print("taught on all but the fifth of the second wave it is tried on,", end=" ")
        tried({k: lambda q, k=k: guess[k][~first] for k in keys}, x, y, np.flatnonzero(~first), m)
    stand = dict(zip(keys, pool.map(learn, [(x, y[k]) for k in keys]), strict=True))
    far = warm(qmc.Sobol(len(wr.NAMES), seed=905).random(2**17))
    use = [(k, 0) for k in (*MARK, *MORE)]
    got = {k: np.concatenate(list(pool.map(apply, [(stand[k], b) for b in np.array_split(far, CORES)]))) for k in use}
    off = {k: np.sqrt(stand[k].g.kernel_.k2.noise_level) * stand[k].sd for k in use}
    gaps = {k: miss(k, got[k, 0], 0, m) for k in MARK}
    every = np.max(list(gaps.values()), 0)
    print(f"stand-in taught on all {len(x)}: of {len(far):,} draws, all marks met by {(every == 0).sum()} ({100 * (every == 0).mean():.3f} %); least gap {every.min():.2f}. Each mark alone, %: " + ", ".join(f"{k} {100 * (gaps[k] == 0).mean():.0f}" for k in MARK))
    print("  left without one mark: " + ", ".join(f"{k} {(np.max([gaps[v] for v in MARK if v != k], 0) == 0).sum()} (least gap {np.max([gaps[v] for v in MARK if v != k], 0).min():.2f})" for k in MARK))
    print("  least gap of each pair: " + ", ".join(f"{a} & {b} {np.maximum(gaps[a], gaps[b]).min():.2f}" for a, b in combinations(MARK, 2) if np.maximum(gaps[a], gaps[b]).min() > 0) + " (the rest 0)")
    print("  sets of three that no draw meets: " + ("; ".join(f"{' & '.join(v)} {g:.2f}" for v in combinations(MARK, 3) if (g := np.max([gaps[k] for k in v], 0).min()) > 0) or "none"))

    # soft marks: each end of a mark stands at 5 or 95 %, with the stand-in's own error added
    log = np.zeros(len(far))
    for k in MARK:
        lo, hi = wr.MARKS[k]
        if np.isinf(hi):
            s = np.hypot(wr.SLACK[k] / 1.645, off[k, 0])
            log -= np.maximum(lo - got[k, 0], 0) ** 2 / (2 * s**2)
        else:
            s = np.hypot(np.log(hi / lo) / 2 / 1.645, off[k, 0])
            log -= (got[k, 0] - np.log(lo * hi) / 2) ** 2 / (2 * s**2)
    w = np.exp(log - log.max())
    w /= w.sum()
    print(f"soft marks: as good as {1 / (w**2).sum():.0f} draws of {len(far):,}; the best draw's misfit {-2 * log.max():.1f} on {len(MARK)} marks")
    pick = np.random.default_rng(906).choice(len(far), 6000, p=w)
    v, kept = wr.values(far), far[pick]
    print("what is left of each input, 5, 50, 95 %, and its width over what it was (in the scale it was drawn in)")
    for j, k in enumerate(wr.NAMES):
        q = np.quantile(v[k][pick], (0.05, 0.5, 0.95))
        print(f"  {k}: " + (f"no limit in {100 * (far[pick, j] >= 0.5).mean():.0f} %" if k == "warm" else ", ".join(f"{a:.3g}" for a in q) + f"; {np.ptp(np.quantile(kept[:, j], (0.05, 0.95))) / 0.9:.2f}"))
    c = np.corrcoef(np.apply_along_axis(rankdata, 0, kept).T)
    pairs = sorted(((c[a, b], wr.NAMES[a], wr.NAMES[b]) for a, b in combinations(range(len(wr.NAMES)), 2)), key=lambda p: -abs(p[0]))[:10]
    print("inputs that trade against each other, link of ranks: " + ", ".join(f"{a} & {b} {r:+.2f}" for r, a, b in pairs))
    answer = {k: got[k, 0][pick] for k in MORE} | {k: got[k, 0][pick] for k in MARK}
    say = lambda k, z: z if k in PLAIN else np.exp(z)  # noqa: E731
    print("the answer's spread, 5, 50, 95 %, before | after the marks")
    for k in answer:
        print(f"  {k}: " + " | ".join(", ".join(f"{a:.3g}" for a in say(k, np.quantile(z, (0.05, 0.5, 0.95)))) for z in (got[k, 0], answer[k])))

    worth(far, got, gaps, every, v, pick, answer)


def grown(u, x, y, m, many=2000):
    """What is left and what a reading is worth, from the grown Britains alone, each weighted by its nearness to the marks; order and its error by drawing the Britains again."""
    gap, v, asked = joint(y, 0, m), wr.values(u), ("Britain", "store", "start")
    w = np.exp(-(gap**2) / (2 * NEARNESS**2))
    print(f"GROWN BRITAINS ALONE, weight exp(-gap2 / 2 x {NEARNESS}2): as good as {w.sum() ** 2 / (w**2).sum():.0f} of {len(w)}")
    o = np.argsort(gap)[:30]
    print("  the 30 nearest, gap to " + f"{gap[o[-1]]:.2f}: least, middle, most of each input; its width over the whole range: " + "; ".join(f"{k} " + ", ".join(f"{a:.3g}" for a in np.quantile(v[k][o], (0.05, 0.5, 0.95))) + f" ({np.ptp(np.quantile(x[o, j], (0.05, 0.95))) / 0.9:.2f})" for j, k in enumerate(wr.NAMES)))
    c = np.corrcoef(np.apply_along_axis(rankdata, 0, x[o][:, :-1]).T)
    print("  links of ranks over 0.46, the 1 % line for 30: " + ", ".join(f"{wr.NAMES[a]} & {wr.NAMES[b]} {c[a, b]:+.2f}" for a, b in combinations(range(len(c)), 2) if abs(c[a, b]) > 0.46))
    print("  answers among them, 5, 50, 95 %: " + "; ".join(f"{k} " + ", ".join(f"{a:.3g}" for a in (lambda q: q if k in PLAIN else np.exp(q))(np.nanquantile(y[k, 0][o], (0.05, 0.5, 0.95)))) for k in MORE))
    names, cols, errs = [], [], []
    for k, near in READ.items():
        ratio = k == "depth_wet" or (k not in MORE and k != "warm" and wr.INPUTS[k][2])
        z = y[k, 0] if k in MORE else x[:, -1] if k == "warm" else np.log(v[k]) if ratio else v[k]
        names.append(k), cols.append(z), errs.append((np.log(near) if ratio else near) / 1.645)
    q, a, errs = np.array(cols), np.array([y[k, 0] for k in asked]), np.array(errs)
    good = np.isfinite(q).all(0) & np.isfinite(a).all(0)

    def left(i):
        """Spread left over spread now, by what a straight line tells, chance taken off."""
        i = i[good[i]]
        b = w[i] / w[i].sum()
        n = 1 / (np.bincount(i, b) ** 2).sum()
        dq, da = q[:, i] - (q[:, i] @ b)[:, None], a[:, i] - (a[:, i] @ b)[:, None]
        vq, va = dq**2 @ b, da**2 @ b
        r2 = ((dq * b) @ da.T) ** 2 / (np.maximum(vq, 1e-12)[:, None] * va)
        r2 = np.clip(1 - (1 - r2) * (n - 1) / max(n - 2, 1), 0, 1) * (vq / (vq + errs**2))[:, None]
        return np.sqrt(1 - r2)

    real, rng = left(np.arange(len(w))), np.random.default_rng(911)
    again = np.array([left(rng.integers(len(w), size=len(w))) for _ in range(many)])
    mean, means = np.exp(np.log(np.maximum(real, 1e-3)).mean(1)), np.exp(np.log(np.maximum(again, 1e-3)).mean(2))
    rank = np.argsort(np.argsort(means, 1), 1) + 1
    print("  worth of a reading: spread left over spread now, of deep bog in Britain, all its peat, its middle start; their mean (5 to 95 %) | rank (5 to 95 %), in the first three of so many % | least gap, five nearest, in lowest, middle, top third of its range")
    for j in np.argsort(mean):
        third = np.digitize(q[j], np.nanquantile(x[:, -1], (1 / 3, 2 / 3))) if names[j] == "warm" else np.digitize(q[j], np.nanquantile(q[j], (1 / 3, 2 / 3))) if names[j] in MORE else np.minimum((x[:, wr.NAMES.index(names[j])] * 3).astype(int), 2)
        g3 = [np.sort(gap[third == t])[:5].mean() if (third == t).sum() > 4 else np.nan for t in range(3)]
        print(f"    {names[j]}: " + ", ".join(f"{b:.2f}" for b in real[j]) + f"; {mean[j]:.2f} ({np.quantile(means[:, j], 0.05):.2f} to {np.quantile(means[:, j], 0.95):.2f}) | {np.quantile(rank[:, j], 0.05):.0f} to {np.quantile(rank[:, j], 0.95):.0f}, {100 * (rank[:, j] <= 3).mean():.0f} % | " + ", ".join(f"{b:.2f}" for b in g3))
    pairs = np.argsort(mean)
    print("  one before the next in so many % of redraws: " + ", ".join(f"{names[i]}<{names[j]} {100 * (means[:, i] < means[:, j]).mean():.0f}" for i, j in zip(pairs[:8], pairs[1:9], strict=True)))


def worth(far, got, gaps, every, v, pick, answer):
    """The spread left in the answers once a thing is known to READ, over the spread left now; and the least gap with it in the lowest, middle and top third of its range."""
    rng, asked = np.random.default_rng(907), ("Britain", "store", "start")
    table = []
    for k, near in READ.items():
        z = got[k, 0] if k in MORE else v[k] if k != "warm" else far[:, -1]
        ratio = (k not in MORE and k != "warm" and wr.INPUTS[k][2]) or k == "depth_wet"
        scale = np.log(z) if ratio and k not in MORE else z
        s, here = (np.log(near) if ratio else near) / 1.645, scale[pick]
        truth = rng.choice(len(pick), 400, replace=False)
        w = np.exp(-(((here[truth] + rng.normal(0, s, len(truth)))[:, None] - here) ** 2) / (2 * s**2)) + 1e-300
        w /= w.sum(1, keepdims=True)
        left = [np.sqrt(((w @ answer[a] ** 2) - (w @ answer[a]) ** 2).clip(0).mean()) / answer[a].std() for a in asked]
        third = np.digitize(scale, np.quantile(scale, (1 / 3, 2 / 3))) if k != "warm" else (z >= 0.5) * 2
        gap = [np.sort(every[third == j])[:20].mean() if (third == j).any() else np.nan for j in range(3)]
        share = [np.isin(pick, np.flatnonzero(third == j)).mean() for j in range(3)]
        table.append((np.exp(np.mean(np.log(left))), k, near, ratio, left, gap, share))
    print("what a reading is worth, best first: spread left over spread now, of deep bog in Britain, of all its peat, of its middle start; their mean | least gap (20 best draws) in the lowest, middle, top third | share of what is left in each third, %")
    for a, k, near, ratio, left, gap, share in sorted(table):
        print(f"  {k}, {'within ' + str(near) + ' times' if ratio else '+-' + str(near)}: " + ", ".join(f"{b:.2f}" for b in left) + f"; {a:.2f} | " + ", ".join(f"{b:.2f}" for b in gap) + " | " + ", ".join(f"{100 * b:.0f}" for b in share))


if __name__ == "__main__":
    sys.exit(os.EX_USAGE)
