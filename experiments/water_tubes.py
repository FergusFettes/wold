"""How many tubes, read how often, tell what holds ground wet? (water_tubes.yaml). All of it is invented: no field reading is opened. The hill is digital_twin.py's; the floodplain is new.

uv run python experiments/water_tubes.py hills OUT [SEED]     pairs of tubes on invented hills
uv run python experiments/water_tubes.py plains OUT [SEED]    lines of tubes on invented floodplains
uv run python experiments/water_tubes.py score OUT [SEED]     the questions of the .yaml, from both"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import digital_twin as twin
import numpy as np
from numba import njit

CORES, SPOTS, PLAINS, SITES = 4, 1600, 1500, 40
PRACTICE, MAIN = 7, 41
YEAR = np.arange(365 + 90, 365 + 90 + 365)  # April to March, after more than a year to settle
FEET = (0.8, 1.2, 1.6, 2.0, 3.0)  # m, how deep a tube on a plain may end
SPLIT = 0.25  # m over the river, winter mean at the hill's side: over this an open plain holds a mound
SEAL, FOUND, MENDED = 0.3, 0.8, 0.7  # guesses: seals that leak; leaks the pour test finds; and refits that then hold


# ---- pairs on hills ------------------------------------------------------------------------------


def pair(g, i, h, u, r, tested):
    """Daily noon levels, m below ground, in the shallow and the deep tube, NaN for dry; and whether the seal leaks when reading starts."""
    d, b = g["d"][i], g["b"][i]
    leaks = r.random() < SEAL
    if tested and leaks and r.random() < FOUND:
        leaks = r.random() > MENDED
    foot, foot2 = d - r.uniform(0, 0.05), d + b + r.uniform(0.15, 0.5)
    v, w = np.where(h > 0.002, h, -9.0), u.astype(float)
    if r.random() < 0.15:  # shallow tube through the layer
        x = r.uniform(0.2, 1)
        v, foot = np.maximum(v, -0.2) * (1 - x) + np.maximum(w, -b - 0.2) * x, d + r.uniform(0.05, 0.2)
    if leaks:
        x = r.uniform(0.5, 1)
        w = np.where(h > 0.002, x * h + (1 - x) * np.maximum(w, d - foot2), w)
    noon, out = YEAR * 24 + 12, []
    for level, f in ((v, foot), (w, foot2)):
        y = d - level[noon] + r.normal(0, 0.015, YEAR.size)
        y = np.where(r.random(YEAR.size) < 0.05, y + r.choice([-0.1, 0.1], YEAR.size), y)
        out.append(np.where(y >= f - 0.01, np.nan, np.maximum(y, -0.05)))
    return *out, leaks


def call(shallow, deep, d, at):
    """What a reader says of a pair from the visits `at`: 0 no water met twice, 1 held from above, 2 wet from below."""
    wet = at[np.isfinite(shallow[at])]
    if wet.size < 2:
        return 0
    return 2 if (np.where(np.isfinite(deep[wet]), deep[wet], 9) <= d).mean() > 0.5 else 1


VISITS = {"weekly, a year": (7, 0, 365), "2 weeks, a year": (14, 0, 365), "4 weeks, a year": (28, 0, 365), "8 weeks, a year": (56, 0, 365), "4 weeks, October to March": (28, 183, 365), "4 weeks, April to September": (28, 0, 183)}


def visits(name, r, missed=0.15):
    k, a, z = VISITS[name]
    at = np.arange(a + r.integers(0, k), z, k)
    return at[r.random(at.size) > missed]


def hill_part(job):
    os.nice(10)
    a, z, seed = job
    g, sky = twin.ground(SPOTS, seed, "all"), [twin.weather(s, seed) for s in range(SITES)]
    rows = []
    for i in range(a, z):
        r = np.random.default_rng([seed, 6, i])
        rain, pet, _ = sky[g["site"][i]]
        h, u, miss = twin.hill(rain, pet, *(g[k][i] for k in ("tan", "long", "cell", "d", "b", "side", "fade", "sy", "hold", "seep", "drip", "bypass", "gather", "thick2", "t2", "s2", "leaks", "feed")))
        hours = np.concatenate([np.arange(t * 24, t * 24 + 24) for t in YEAR])
        wet = h[hours] > 0.05
        kind = 0 if wet.mean() <= 0.05 else 2 if (u[hours][wet] >= 0).mean() > 0.5 else 1
        row = [kind, wet.mean(), miss]
        for tested in (False, True):
            s, w, _ = pair(g, i, h, u, r, tested)
            at = {k: visits(k, r) for k in VISITS}
            pit = g["d"][i] + r.normal(0, 0.04)
            row += [call(s, w, pit, at[k]) for k in VISITS]
        rows.append(row)
    return np.array(rows, float)


# ---- a floodplain: silt over gravel, from the river to the foot of the hill -----------------------


def valleys(n, seed):
    r = np.random.default_rng([seed, 21])
    ln = lambda mid, sd: mid * np.exp(r.normal(0, sd, n))  # noqa: E731
    kind = r.integers(0, 3, n)  # 0 shut below, 1 open, 2 open and fed by the hill
    return {
        "kind": kind, "site": r.integers(0, SITES, n), "rain": np.exp(r.uniform(np.log(560), np.log(1700), n)), "pet": r.uniform(480, 620, n),
        "long": np.clip(ln(220, 0.6), 60, 800), "silt": np.clip(ln(1.8, 0.5), 0.6, 5), "ks": ln(0.02, 1.3), "sy": np.clip(ln(0.06, 0.4), 0.02, 0.2),
        "hold": ln(120, 0.3), "T": np.where(kind == 2, ln(150, 0.8), ln(300, 0.8)), "low": np.clip(ln(0.8, 0.45), 0.2, 2.5), "swing": np.clip(ln(0.35, 0.4), 0.1, 1.2),
        "slow": r.uniform(0.2, 0.9, n), "up": np.where(kind == 2, ln(500, 0.7), 0.0), "wait": ln(60, 0.5), "rise": r.uniform(0, 0.5, n), "tide": r.uniform(0.7, 1, n),
    }  # fmt: skip


@njit(cache=True)
def plain(rain, pet, long, silt, ks, sy, hold, T, low, swing, slow, up, wait, open_):
    """Daily water in the silt, head in the gravel (days, 30 cells) and the river's level, m over the bank; the river is at the first cell's edge."""
    n, days = 30, rain.size
    dx, S = long / n, 0.03
    c = ks / silt if open_ else ks / silt * 1e-3
    h, H = np.full(n, -0.8), np.full(n, -low)
    w, quick, base, hill = 0.7 * hold, 0.0, 0.0, 0.0
    hs, Hs, stage = np.zeros((days, n)), np.zeros((days, n)), np.zeros(days)
    left = rain.mean() * 0.4
    a, b, cc, d = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(days):
        w += rain[t]
        took = pet[t] * min(1.0, w / (0.5 * hold))
        w = max(w - took, 0.0)
        drip = max(w - hold, 0.0)
        w -= drip
        quick += (drip - quick) / 3
        base += (drip - base) / 60
        hill += (drip - hill) / wait
        flow = ((1 - slow) * quick + slow * base) / max(left, 1e-6)
        stage[t] = min(-low + swing * (min(flow, 60.0) ** 0.45 - 0.9), 0.3)
        for i in range(n):  # the silt's own water, then its trade with the gravel
            thirst = (pet[t] - took) * np.exp(min(h[i], 0.0) / 0.4)
            h[i] += (drip - thirst) / 1000 / sy
        for i in range(n):  # gravel, all cells at once; the silt's level answers in the same step
            trade = c / (1 + c / sy)
            k = T / dx**2 if open_ else 1e-3 * T / dx**2
            a[i] = -k if i > 0 else 0.0
            cc[i] = -k if i < n - 1 else 0.0
            b[i] = S + trade + (k if i < n - 1 else 0) + (k if i > 0 else 2 * k)
            d[i] = S * H[i] + trade * h[i] + (2 * k * stage[t] if i == 0 else 0)
        d[n - 1] += hill / 1000 * up / dx
        for i in range(1, n):
            m = a[i] / b[i - 1]
            b[i] -= m * cc[i - 1]
            d[i] -= m * d[i - 1]
        H[n - 1] = d[n - 1] / b[n - 1]
        for i in range(n - 2, -1, -1):
            H[i] = (d[i] - cc[i] * H[i + 1]) / b[i]
        for i in range(n):
            h[i] = (h[i] + c / sy * H[i]) / (1 + c / sy)
            h[i] = min(h[i], 0.02)
        hs[t], Hs[t] = h, H
    return hs, Hs, stage


PLANS = {  # shallow tubes at these parts of the way from river to hill, a deep one half way, the river's level read, visits
    "one tube": ((0.5,), 0, 0, "4 weeks, a year"),
    "one tube and the river": ((0.5,), 0, 1, "4 weeks, a year"),
    "a pair, no river": ((0.5,), 1, 0, "4 weeks, a year"),
    "a pair and the river": ((0.5,), 1, 1, "4 weeks, a year"),
    "three tubes and the river": ((0.1, 0.5, 0.9), 0, 1, "4 weeks, a year"),
    "three, a deep one, no river": ((0.1, 0.5, 0.9), 1, 0, "4 weeks, a year"),
    "full": ((0.1, 0.5, 0.9), 1, 1, "4 weeks, a year"),
    "full, 2 weeks": ((0.1, 0.5, 0.9), 1, 1, "2 weeks, a year"),
    "full, 8 weeks": ((0.1, 0.5, 0.9), 1, 1, "8 weeks, a year"),
    "full, October to March": ((0.1, 0.5, 0.9), 1, 1, "4 weeks, October to March"),
    "full, April to September": ((0.1, 0.5, 0.9), 1, 1, "4 weeks, April to September"),
}


def seen(y, river, winter):
    """What a reader makes of one tube: height in winter and in summer, share of dry visits, and how far it goes with the river."""
    ok = np.isfinite(y)
    fill = np.where(ok, y, np.nanmin(y) if ok.any() else -3.0)
    part = lambda q: fill[q].mean() if q.any() else fill.mean()  # noqa: E731
    x = river - river.mean()
    goes = (x * (fill - fill.mean())).sum() / max((x * x).sum(), 1e-4)
    return [part(winter), part(~winter), 1 - ok.mean(), np.clip(goes, -1, 3)]


def plain_part(job):
    os.nice(10)
    a, z, seed = job
    g, sky, rows = valleys(PLAINS, seed), [twin.weather(s, seed) for s in range(SITES)], []
    for i in range(a, z):
        r = np.random.default_rng([seed, 22, i])
        rain, pet, _ = sky[g["site"][i]]
        rain = rain.reshape(-1, 24).sum(1)
        rain, pet = rain * g["rain"][i] / rain.mean() / 365, pet * g["pet"][i] / pet.mean() / 365
        h, H, river = plain(rain, pet, *(g[k][i] for k in ("long", "silt", "ks", "sy", "hold", "T", "low", "swing", "slow", "up", "wait")), g["kind"][i] > 0)
        ground = np.linspace(0, g["rise"][i], 30)
        h, H, river = np.minimum(h[YEAR] + ground * 0, 0.02), H[YEAR], river[YEAR]
        cold = np.isin(YEAR % 365 // 30.4, [0, 1, 2, 10, 11])
        over = H[cold, 27].mean() - river[cold].mean()
        truth = 0 if g["kind"][i] == 0 else 2 if over > SPLIT else 1
        depth = -h[:, 15]
        lows = [np.mean(depth > f) for f in FEET]
        rows.append([truth, over, depth[cold].mean(), depth[~cold].mean(), np.quantile(depth, 0.95) - np.quantile(depth, 0.05), *lows])
        for name, (where, deep, stream, when) in PLANS.items():
            at = visits(when, r)
            winter = cold[at] if at.size else np.zeros(0, bool)
            level = river[at] + r.normal(0, 0.02, at.size)
            told = level if stream else np.zeros(at.size)
            f, tubes = [], []
            for x in where:
                y = h[at, int(x * 30)] + r.normal(0, 0.015, at.size) + r.normal(0, 0.02)
                y = np.where(y < -2.0, np.nan, y)
                s = seen(y, level if stream else np.r_[0.0, np.zeros(max(at.size - 1, 0))][: at.size], winter)
                base = told.mean() if stream and at.size else 0
                tubes.append(np.where(np.isfinite(y), y, -2.0))
                f += [s[0] - base, s[1] - base, s[2], s[3] if stream else 0.0]
            if deep:
                leaky = r.random() < SEAL * (1 - FOUND * MENDED)
                y = H[at, 15] + r.normal(0, 0.015, at.size) + r.normal(0, 0.02)
                y = 0.6 * h[at, 15] + 0.4 * y if leaky else y
                mid = tubes[len(where) // 2]
                f += [np.mean(y - mid), np.mean(np.abs(y - mid)), np.std(y - mid), np.mean(y) - (told.mean() if stream else 0), seen(y, level, winter)[3] if stream else 0.0]
            rows[-1] += list(np.nan_to_num(f)) + [np.nan] * (20 - len(f))
    return np.array(rows, float)


def pooled(work, n, seed):
    cut = np.linspace(0, n, 25).astype(int)
    with ProcessPoolExecutor(CORES) as pool:
        return np.concatenate(list(pool.map(work, [(a, z, seed) for a, z in zip(cut[:-1], cut[1:])])))


# ---- reading them --------------------------------------------------------------------------------


def bend(x, mid, wide):
    z = np.clip((x - mid) / wide, -4, 4)
    i, j = np.triu_indices(z.shape[1])
    return np.column_stack([np.ones(len(z)), z, z[:, i] * z[:, j]])


def reader(x, y):
    """Three kinds told from what was seen, learned on practice ground: a softmax on the numbers, their squares and products."""
    mid, wide = x.mean(0), x.std(0) + 1e-6
    X, W = bend(x, mid, wide), None
    W, Y = np.zeros((X.shape[1], 3)), np.eye(3)[y]
    lift = 0.25 * np.linalg.eigvalsh(X.T @ X / len(X)).max() + 0.01
    V, step = W.copy(), 1.0
    for _ in range(4000):
        p = np.exp(X @ V - (X @ V).max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        new = V - (X.T @ (p - Y) / len(X) + 0.003 * V) / (2 * lift)
        nxt = 0.5 * (1 + (1 + 4 * step**2) ** 0.5)
        V, W, step = new + (step - 1) / nxt * (new - W), new, nxt
    return lambda z: (bend(z, mid, wide) @ W).argmax(1)


def tells(yes, no, n, times, rng, spread, paired, wet=1):
    """Share of campaigns of n spots a side whose tight ground is called held more often than its open ground, one sided at 0.05 by turning sides within a site (paired) or among all spots.
    yes, no: (share truly held, chance a held spot is called held, chance another is). Sites differ by `spread`, in log odds. `wet`: the wettest of so many places is chosen."""
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    hits = 0
    for _ in range(times):
        got = []
        site = rng.normal(0, spread, n)
        for k, (share, right, wrong) in enumerate((yes, no)):
            s = site if paired else rng.normal(0, spread, n)
            p = 1 / (1 + np.exp(-logit(share) - s))
            held = rng.random(n) < 1 - (1 - p) ** wet
            got.append(rng.random(n) < np.where(held, right, wrong))
        a, b = got
        diff = a.mean() - b.mean()
        if paired:
            d = a.astype(int) - b
            turned = (rng.choice([-1, 1], (400, n)) * d).mean(1)
        else:
            both = np.concatenate([a, b]).astype(float)
            turned = np.array([(q := rng.permutation(both))[:n].mean() - q[n:].mean() for _ in range(400)])
        hits += (np.sum(turned >= diff - 1e-9) + 1) / 401 <= 0.05
    return hits / times


def score(out, seed):
    H = np.load(out / f"hills-{seed}.npy")
    kind, names = H[:, 0].astype(int), list(VISITS)
    print("HILLS. water books' worst miss", H[:, 2].max(), "; kinds: hardly wet, from above, from below", np.bincount(kind, minlength=3) / len(kind))
    print(f"{'':28s} above called above, below, none | below called above, below, none | hardly wet called above, below, none")
    calls = {}
    for t, tested in enumerate((False, True)):
        for k, name in enumerate(names):
            c = H[:, 3 + t * len(names) + k].astype(int)
            m = np.array([[np.mean(c[kind == a] == b) for b in (1, 2, 0)] for a in (1, 2, 0)])
            calls[tested, name] = m
            print(f"{'seal tested ' if tested else 'no seal test '}{name:28s}", " | ".join(" ".join(f"{v:.2f}" for v in row) for row in m))
    m = calls[True, "4 weeks, a year"]
    part = np.bincount(kind, minlength=3)
    other = (m[1, 0] * part[2] + m[2, 0] * part[0]) / (part[2] + part[0])
    print(f"\nCONTRAST. A held spot is called held {m[0, 0]:.2f} of the time, another {other:.2f}. Campaigns that see 0.60 held on tight ground and 0.25 on open:")
    rng = np.random.default_rng([seed, 31])
    for label, kw in (("side by side at each site", {"paired": True}), ("tight and open at different sites", {"paired": False}), ("side by side, wettest of three chosen", {"paired": True, "wet": 3}), ("side by side, 0.75 for 0.10", {"paired": True, "a": 0.75, "b": 0.10}), ("side by side, 0.50 for 0.25", {"paired": True, "a": 0.5}), ("no contrast, 0.40 both", {"paired": True, "a": 0.4, "b": 0.4})):
        a, b = kw.pop("a", 0.60), kw.pop("b", 0.25)
        print(f"  {label:40s}", {n: round(float(tells((a, m[0, 0], other), (b, m[0, 0], other), n, 400, rng, 1.0, **kw)), 2) for n in (4, 6, 8, 12, 16, 20, 30, 40, 60, 80)})
    P, Q = np.load(out / f"plains-{PRACTICE}.npy"), np.load(out / f"plains-{seed}.npy")
    y, z = P[:, 0].astype(int), Q[:, 0].astype(int)
    print("\nPLAINS: shut, at the river's level, held over it", np.bincount(z, minlength=3) / len(z))
    named = {}
    for k, name in enumerate(PLANS):
        at = 5 + len(FEET) + 20 * k
        use = ~np.isnan(P[0, at : at + 20])
        c = reader(P[:, at : at + 20][:, use], y)(Q[:, at : at + 20][:, use])
        named[name] = np.array([[np.mean(c[z == a] == b) for b in range(3)] for a in range(3)])
        print(f"  {name:30s} right {np.mean(c == z):.2f};", "; ".join(f"{w} {named[name][j, j]:.2f}" for j, w in enumerate(("shut", "river", "mound"))))
    m = named["full"]
    print("\nhow near is the share of open plains, 0.65 planted (0.4 at the river, 0.25 with a mound), mended for known slips; nine campaigns in ten within")
    q = np.array([0.35, 0.40, 0.25])
    right, wrong = 1 - m[1:, 0] @ q[1:] / q[1:].sum(), 1 - m[0, 0]
    for n in (5, 10, 20, 30, 40, 60):
        x = (rng.binomial(n, 0.65 * right + 0.35 * wrong, 4000) / n - wrong) / (right - wrong)
        print(f"  {n} plains: {np.quantile(np.abs(np.clip(x, 0, 1) - 0.65), 0.9):.2f}", end="")
    print("\n\none tube a plain: are dry-country and wet-country plains wet in winter nearly as wold has it (0.05 and 0.95), or alike (0.50 both)? share of campaigns that choose rightly")
    for n in (2, 3, 4, 6, 8):
        a, b = rng.binomial(n, [[0.05], [0.95]], (2, 4000)), rng.binomial(n, 0.5, (2, 4000))
        like = lambda k: np.sum(k[0] * np.log(0.05) + (n - k[0]) * np.log(0.95) + k[1] * np.log(0.95) + (n - k[1]) * np.log(0.05) - 2 * n * np.log(0.5) if k.ndim == 1 else 0)  # noqa: B023, E731
        print(f"  {n} a side: {np.mean([like(k) > 0 for k in a.T]):.2f} and {np.mean([like(k) < 0 for k in b.T]):.2f}", end="")
    print("\n\ndepth a plain's tube must reach: share of plains with water under the foot for a tenth of the year or more", {f: round(float(np.mean(Q[:, 5 + j] > 0.1)), 2) for j, f in enumerate(FEET)}, "; winter and summer depth, middles", np.median(Q[:, 2:4], 0).round(2), "; yearly swing", np.quantile(Q[:, 4], [0.1, 0.5, 0.9]).round(2))
    swings(seed)
    woods(seed)


def woods(seed):
    """Pairs of single tubes, in the wood and out of it on the same slope: share of campaigns that see the wood's summer water lower, one sided at 0.05. How far two spots alike in all but trees differ is a guess."""
    r = np.random.default_rng([seed, 33])
    print("\nwood against open, summer level lower by so much in the wood; two like spots differ by 0.15 m, or 0.25")
    for spot in (0.15, 0.25):
        for low in (0.0, 0.1, 0.2, 0.3):
            told = {}
            for n in (4, 6, 8, 12, 20, 30):
                x = low + r.normal(0, spot, (2000, n))
                turned = np.abs(x)[:, None] * r.choice([-1, 1], (2000, 400, n))
                told[n] = round(float(np.mean((np.sum(turned.mean(2) >= x.mean(1)[:, None] - 1e-12, 1) + 1) / 401 <= 0.05)), 2)
            print(f"  {spot} m apart, {low:.1f} m lower:", told)


def swings(seed):
    """How well a year's winter level, summer level and swing are read, by how often; m, the miss that nine in ten plains stay under."""
    g, sky = valleys(PLAINS, seed), [twin.weather(s, seed) for s in range(SITES)]
    got, r = {}, np.random.default_rng([seed, 32])
    for i in range(300):
        rain, pet, _ = sky[g["site"][i]]
        rain = rain.reshape(-1, 24).sum(1)
        h, _, _ = plain(rain * g["rain"][i] / rain.mean() / 365, pet * g["pet"][i] / pet.mean() / 365, *(g[k][i] for k in ("long", "silt", "ks", "sy", "hold", "T", "low", "swing", "slow", "up", "wait")), g["kind"][i] > 0)
        y = -h[YEAR, 15]
        cold = np.isin(YEAR % 365 // 30.4, [0, 1, 2, 10, 11])
        for name in list(VISITS)[:4]:
            at = visits(name, r)
            v = y[at] + r.normal(0, 0.015, at.size) + r.normal(0, 0.02)
            c = cold[at]
            got.setdefault(name, []).append([v[c].mean() - y[cold].mean() if c.any() else 1, v[~c].mean() - y[~cold].mean() if (~c).any() else 1, (v.max() - v.min()) - (y.max() - y.min())])
    print("\nmiss that nine plains in ten stay under, m: winter mean, summer mean, full swing; and the swing's middle miss")
    for name, x in got.items():
        x = np.array(x)
        print(f"  {name:20s}", np.quantile(np.abs(x), 0.9, axis=0).round(2), np.median(x[:, 2]).round(2))


def main():
    what, out, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else MAIN
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if what == "hills":
        np.save(out / f"hills-{seed}.npy", pooled(hill_part, SPOTS, seed))
    if what == "plains":
        np.save(out / f"plains-{seed}.npy", pooled(plain_part, PLAINS, seed))
    if what == "score":
        score(out, seed)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
