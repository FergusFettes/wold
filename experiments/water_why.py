"""Why wold misses deep peat, and grows too much in Wales, with one steady leak (water_why.yaml). Building squares only.

RIVALS, OUT, STORE and COUNTRIES as two_floors.py. WOLD_RAW_PATH set. NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1.
uv run --with scikit-learn python experiments/water_why.py grow PREPARED.npz RIVALS OUT STORE COUNTRIES ARMS KEPT.npz CORES    the arm again on the sample, with its water; then water alone with one thing off
uv run --with scikit-learn python experiments/water_why.py sort PREPARED.npz RIVALS OUT STORE COUNTRIES ARMS KEPT.npz
uv run --with scikit-learn python experiments/water_why.py read PREPARED.npz RIVALS OUT STORE COUNTRIES ARMS KEPT.npz CONTROL.npz    looked at after: the water read no deeper than the layer it stands on. CONTROL is `grow` with CORES followed by `control`"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import error_bars as eb  # noqa: E402
import two_floors  # noqa: E402

from wold.engine import Engine, Places  # noqa: E402
from wold.engine.params import CANOPY  # noqa: E402
from wold.history import nation, peat  # noqa: E402

LEAK, NEAR, SCOTS = 0.7, 0.25, 500
ARM = eb.MIDDLE | {"steady": LEAK}
ALONE = {"as it is": {}, "no leak": {"leak": 1e-6}, "no side": {"way": 1e6, "tan": 0.0}, "neither": {"leak": 1e-6, "way": 1e6, "tan": 0.0}, "side 6": {"side": 6.0}, "leak 2": {"leak": 2.0}}
WARM = 14.5
CAPS = (0.35, 0.5)  # m: the foot of the layer, and of the soil


def season(months, tas):
    """Mean over months of 5.5 degC or more, and over June to August. Months last."""
    on = tas >= 5.5
    return (months * on).sum(-1) / np.maximum(on.sum(-1), 1), months[..., 5:8].mean(-1)


def alone(g, i, k, was, leak=LEAK, side=ARM["side"], way=None, tan=None, settle=5, years=15):
    """Water under today's air and `was` m of peat that does not change: depth by year, growing season and summer, and the books, mm a year."""
    n = len(i)
    one, texture = np.ones((n, 1)), g["texture"][i][:, None]
    p = Places([""] * n, ["lower_slope"], one, peat.SOIL_M * one, 100 * one, 0.5 * one, texture, bog=np.zeros(n, bool), plain_m=np.zeros(n), to_channel=g["way"][i, k] if way is None else np.full(n, way),
               slope=g["tan"][i, k][:, None] if tan is None else tan * one, perch=ARM["depth"] * one, perch_leak=1000.0 * one, peat_m=0 * one, peat_pass=leak * one, slab_k=side * one)
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(10))
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    e.reshape(bog=(was[None] >= peat.BOG_M)[..., None], **peat.ground(was[None], peat.SOIL_M, texture))
    now, rng = {"tas": g["tas"][i].astype(float), "pr": g["pr"][i].astype(float), "pet": g["sun"][i].astype(float)}, np.random.default_rng(1)
    for _ in range(settle):
        e.year(peat.weather(now, 1, rng))
    e._recession = e._recession * 1e9  # the table keeps what leaks, so that it can be told
    books, table = e.books[0].copy(), e.state["table"][0].copy()
    m = np.stack([e.year(peat.weather(now, 1, rng))["water_depth"][0, :, 0] for _ in range(years)])
    grows, summer = season(m.mean(0), now["tas"])
    low = [np.minimum(m, np.maximum(c, was)[:, None]) for c in CAPS]
    return np.stack([m.mean((0, -1)), grows, summer, *((e.books[0] - books)[:, :4] / years).T, (e.state["table"][0] - table) / years, *(season(v.mean(0), now["tas"])[0] for v in low)]), np.stack([m.mean(-1), *(v.mean(-1) for v in low)])


def part(job):
    i, k, seed = job
    g, told = eb.GROUND, []
    v = {a: np.full(len(i), float(b)) for a, b in ARM.items()}
    d = eb.grow(g, i, k, v, np.full(len(i), 1000.0), seed, steps=10, years=10, told=told)
    near = [season(m.mean(0), t) for m, t, _ in told]
    out = {"depth": d, "start": eb.begun(d), "water": np.stack([m.mean(-1) for m, _, _ in told]), "season": np.stack([a for a, _ in near]), "summer": np.stack([b for _, b in near]),
           "tas": np.stack([t.mean(-1) for _, t, _ in told]), "warmest": np.stack([t.max(-1) for _, t, _ in told]), "books": np.stack([b.T for *_, b in told])}
    was = np.r_[0 * d[:1], d[:-1]]
    for c in CAPS:
        low = [np.minimum(m, np.maximum(c, h)[:, None]) for (m, _, _), h in zip(told, was, strict=True)]
        out[f"water {c}"], out[f"season {c}"] = np.stack([v.mean(-1) for v in low]), np.stack([season(v.mean(0), t)[0] for v, (_, t, _) in zip(low, told, strict=True)])
    out["dry"] = np.stack([((m > np.maximum(CAPS[0], h)[:, None]) & (t >= 5.5)).sum((0, 2)) / np.maximum(10 * (t >= 5.5).sum(-1), 1) for (m, t, _), h in zip(told, was, strict=True)])
    for name, change in ALONE.items():
        out[f"alone {name}"], out[f"yearly {name}"] = alone(g, i, k, d[-1], **change)
    return out


def sample(ground, arms, rivals, *paths, control=False):
    _, s = two_floors.deep(rivals, *paths)
    g, n = two_floors.own(ground, s)
    cut = np.where(s.scots, 0.5, 0.4)
    grown = (np.load(Path(arms) / "arm-steady-alike-0.7.npz")["deep"][n] >= cut[:, None]).mean(1) * s.free
    some = s.known & ((s.deep - grown > 0) | (grown > 0))
    if control:
        none = np.flatnonzero(s.known & (s.deep == 0) & (grown == 0))
        pick = np.sort(np.random.default_rng(5).permutation(none)[:400])
        return s, g, n, cut, pick, np.full(400, len(none) / 400)
    lot = np.random.default_rng(4).permutation(np.flatnonzero(some & s.scots))[:SCOTS]
    pick = np.sort(np.r_[np.flatnonzero(some & ~s.scots), lot])
    return s, g, n, cut, pick, np.where(s.scots[pick], (some & s.scots).sum() / len(lot), 1.0)


def grow(ground, rivals, out, store, countries, arms, kept, cores, control=""):
    t = time.time()
    s, g, n, _, pick, _ = sample(ground, arms, rivals, out, store, countries, control=bool(control))
    a, k = np.nonzero(g["there"][n[pick]])
    i = n[pick][a]
    jobs = [(i[b], k[b], 0) for b in np.array_split(np.arange(len(i)), max(1, len(i) // 150))]
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        got = list(pool.map(part, jobs))
    np.savez_compressed(kept, pick=pick, a=a, k=k, **{f: np.concatenate([v[f] for v in got], -1) for f in got[0]})
    old = np.load(Path(arms) / "arm-steady-alike-0.7.npz")
    z, grew = np.load(kept), ((g["pr"] - g["sun"]).sum(1) > 100)[i]
    same = (z["depth"][-1].astype("f4") == old["deep"][i, k])[grew].mean(), (z["start"].astype("f4") == old["start"][i, k])[grew].mean()
    print(f"{len(pick):,} squares of {len(s.m):,}, {len(i):,} fifths ({(~grew).sum():,} that the arm left out as dry) in {time.time() - t:.0f} s; the same as the saved arm in depth on {same[0]:.2%}, in start on {same[1]:.2%}")


def replay(water, tas, warmest, limit=WARM, washed=ARM["washed"], first=0):
    """Peat, m, by century, by the growth law on water that does not answer to it. `water`: m down, (centuries, years, rows)."""
    h, out = np.zeros(water.shape[-1]), []
    for j in range(len(water)):
        if j >= first:
            h = np.maximum(peat.thicken(h[None], water[j][:, None], tas[j], 100, gathers=warmest[j] <= limit)[0] - washed / 1000 / peat.DENSITY * 100, 0)
        out.append(h)
    return np.stack(out)


def laid(amount, a, room, can, by=None):
    """Ground of each row that holds its square's `amount`, and what finds no room. `by`: least first; else evenly."""
    got, left = np.zeros(len(a)), amount.copy()
    if by is None:
        total = np.bincount(a, room * can, len(amount))
        return room * can * np.minimum(amount / np.maximum(total, 1e-12), 1)[a], np.maximum(amount - total, 0)
    for r in np.argsort(by, kind="stable"):
        if can[r] and left[a[r]] > 0:
            got[r] = min(left[a[r]], room[r])
            left[a[r]] -= got[r]
    return got, np.maximum(left, 0)


def sort(ground, rivals, out, store, countries, arms, kept):
    s, g, n, cut, pick, weight = sample(ground, arms, rivals, out, store, countries)
    z = dict(np.load(kept))
    assert (z["pick"] == pick).all()
    a, k, d = z["a"], z["k"], z["depth"]
    i, deep, room = n[pick][a], cut[pick][a], s.free[pick][a] / 5
    times = np.stack([np.bincount(q, minlength=len(s.m))[pick] for q in s.draws]) * weight  # (draws, squares)
    now, W, tas, warmest = d[-1], z["water"], z["tas"], z["warmest"]
    is_deep = now >= deep
    grown = np.bincount(a, room * is_deep, len(pick))
    last = np.arange(len(W))[-20:][np.arange(len(W)) % 20]
    flat = lambda m: np.full_like(W, m)  # noqa: E731
    R = {"own": replay(W, tas, warmest), "late": replay(W[last], tas[last], warmest[last]), "no limit": replay(W, tas, warmest, 99.0), "5 cm": replay(flat(0.05), tas, warmest), "5 cm, no limit": replay(flat(0.05), tas, warmest, 99.0), "25 cm": replay(flat(0.25), tas, warmest),
         "14 cm": replay(flat(0.14), tas, warmest), "kept": replay(W, tas, warmest, washed=0.0), "washed": replay(W, tas, warmest, washed=5.5), "from 6,000": replay(W, tas, warmest, first=(peat.START - 6000) // 100)}
    print(f"replay with nothing changed: off by {np.abs(R['own'] - d).max():.1e} m at most")
    R = {name: v[-1] >= deep for name, v in R.items()}
    for name in ("neither", "no leak", "no side"):
        w = np.repeat(z[f"yearly {name}"][:1], len(W), 0)[:, np.arange(W.shape[1]) % 15]
        R[f"on {name}"], R[f"on {name}, no limit"] = (replay(w, tas, warmest, v)[-1] >= deep for v in (WARM, 99.0))
    spare, slope = (g["pr"] - g["sun"])[n[pick]].sum(1), g["slope"][n[pick]].mean(1)
    nation_of = {name: q[pick] for name, q in s.nations.items()}
    groups = {"all": np.ones(len(pick), bool), **nation_of, "slope under 0.05": slope < 0.05, "400 to 700 mm spare": (spare >= 400) & (spare < 700), "England, slope under 0.05": nation_of["England"] & (slope < 0.05), "England, 400 to 700 mm": nation_of["England"] & (spare >= 400) & (spare < 700)}

    def shares(parts, text):  # parts: name: ground by square
        names, m = list(parts), np.stack(list(parts.values()))
        for where, q in groups.items():
            x = m * q
            if (x.sum(0) > 0).sum() < 8:
                continue
            one = (x * weight).sum(1)
            many = times @ x.T
            many = 100 * many / np.maximum(many.sum(1, keepdims=True), 1e-12)
            lo, hi = np.quantile(many, (0.05, 0.95), 0)
            print(f"  {text}, {where} ({(x.sum(0) > 0).sum()} squares, {one.sum():.0f} squares' worth): " + ", ".join(f"{c} {100 * v / one.sum():.0f} ({p:.0f} to {r:.0f})" for c, v, p, r in zip(names, one, lo, hi, strict=True)), flush=True)

    by = lambda ground_, on: np.bincount(a, ground_ * on, len(pick))  # noqa: E731
    pass_ = lambda ground_, on, ok: f"{100 * (ground_ * weight[a] * (on & ok)).sum() / max((ground_ * weight[a] * on).sum(), 1e-12):.0f} %"  # noqa: E731
    level = z["season"][-10:].mean(0)
    missing = np.maximum(s.deep[pick] - grown, 0)

    def missed_classes(near):
        far = (z["season"] <= near).mean(0) < 0.5
        lost = (d >= deep).any(0) & ~is_deep
        late = ~lost & R["late"]
        never = ~lost & ~late & far
        rest = ~lost & ~late & ~far
        over = warmest[-1] > WARM
        return {"d lost": lost, "c late": late, "a never near": never, "b1 near, too warm": rest & over, "b2 near, too slow": rest & ~over}, over

    print("\nMISSED")
    for text, order, near in (("wettest first", level, NEAR), ("evenly", None, NEAR), ("near is 14 cm", level, 0.14), ("near is 46 cm", level, 0.46)):
        put, none = laid(missing, a, room, ~is_deep, order)
        c, over = missed_classes(near)
        shares({"no room": none} | {name: by(put, q) for name, q in c.items()}, text)
        if text != "wettest first":
            continue
        keep = put, c
    put, c = keep
    start = np.load(Path(arms) / "arm-steady-0.7-start.npz")["deep"][i, k] >= deep
    dry, leaky, sideways = (z[f"alone {name}"][1] > NEAR for name in ("neither", "no leak", "no side"))
    takers = {"air": dry, "leak": ~dry & ~leaky & sideways, "side flow": ~dry & leaky & ~sideways, "either": ~dry & ~leaky & ~sideways, "both": ~dry & leaky & sideways}
    shares({f"{name}": by(put * c["a never near"], q) for name, q in takers.items()}, "takers in a")
    shares({"over the limit": by(put * c["a never near"], over), "under it": by(put * c["a never near"], ~over)}, "a and warmth")
    shares({"deep but for the warm limit": by(put * c["c late"], R["no limit"]), "not": by(put * c["c late"], ~R["no limit"])}, "c late")

    def tell(text, on, w):
        if not (w * on).sum() > 0:
            return
        mean = lambda x: np.average(x[on], weights=(w * weight[a])[on] + 1e-15)  # noqa: E731
        b = {name: [mean(q) for q in z[f"alone {name}"]] for name in ("as it is", "no leak", "no side", "neither")}
        own, h = b["as it is"], np.where(now >= peat.BOG_M, np.nan, 1.0)
        leak = LEAK * 365.25 * np.clip(1 - z["alone as it is"][0] / ARM["depth"], 0, 1)
        side = z["alone as it is"][6] - leak
        print(f"  {text}: water {100 * mean(z['water'][-10:].mean((0, 1))):.0f} cm in the year, {100 * mean(level):.0f} growing season, {100 * mean(z['summer'][-10:].mean(0)):.0f} June to August; alone {100 * own[1]:.0f}, no leak {100 * b['no leak'][1]:.0f}, no side flow {100 * b['no side'][1]:.0f}, neither {100 * b['neither'][1]:.0f}"
              f" | mm a year: rain {own[3]:.0f}, air {own[4] + own[5]:.0f}, leak {mean(leak):.0f}, sideways and over the top {mean(side):.0f} | slope {mean(g['slope'][i, k]):.3f}, way {mean(g['way'][i, k]):.0f} m, warmest month {mean(g['tas'][i].max(1)):.1f}, peat in {np.isnan(h[on]).mean():.0%} of fifths")

    print("\nWATER AND WHERE IT GOES, means over missed ground, last 1,000 years")
    for where, q in groups.items():
        tell(f"missed, {where}", q[a], put)
        tell(f"  a, {where}", q[a] & c["a never near"], put)
    for where, q in groups.items():
        tell(f"bog in place, {where}", q[a] & is_deep, room * np.minimum(s.deep[pick] / np.maximum(grown, 1e-9), 1)[a])

    print("\nCHECKS, share of the class's ground that passes")
    for where, q in groups.items():
        q = q[a]
        named = c["a never near"] & ~dry & q
        print(f"  {where}: a, named leak or side flow: deep on the water with neither {pass_(put, named, R['on neither'])}, with no warm limit besides {pass_(put, named, R['on neither, no limit'])}; a: deep from a start of 0.3 m {pass_(put, c['a never near'] & q, start)}; b1: deep with no limit {pass_(put, c['b1 near, too warm'] & q, R['no limit'])}; b2: deep at 5 cm {pass_(put, c['b2 near, too slow'] & q, R['5 cm'])};"
              f" c: deep from a start of 0.3 m {pass_(put, c['c late'] & q, start)}; d: still deep with nothing washed {pass_(put, c['d lost'] & q, R['kept'])}")
    print(f"  water alone as it is beside the arm's last 1,000 years, growing season: {100 * np.median(np.abs(z['alone as it is'][1] - level)):.1f} cm apart in the middle")

    print("\nWALES")
    wales = nation_of["Wales"]
    extra = np.maximum(grown - s.deep[pick], 0) * wales
    put_x, _ = laid(extra, a, room, is_deep, -level)
    right = room * is_deep * wales[a] - put_x
    bog = d >= peat.BOG_M
    far = ((z["season"] <= NEAR) & bog).sum(0) < 0.5 * bog.sum(0)
    early = ~R["from 6,000"]
    lossy = ~early & ~R["washed"]
    loose = ~early & ~lossy & far
    kinds = {"c early": early, "d loss": lossy, "b growth": loose, "a water": ~early & ~lossy & ~loose}
    groups = {"Wales": wales, "Wales, slope under 0.05": wales & (slope < 0.05)}
    shares({name: by(put_x, q) for name, q in kinds.items()}, "extra")
    shares({name: by(right, q) for name, q in kinds.items()}, "right ground")
    even, _ = laid(extra, a, room, is_deep)
    shares({name: by(even, q) for name, q in kinds.items()}, "extra, evenly")
    for name, w in {"extra": put_x, "right": right, "extra, evenly": even}.items():
        tell(name, is_deep & wales[a], w)
        for cure in ("side 6", "leak 2"):
            print(f"    {cure}: the water over 25 cm down in the growing season on {pass_(w, is_deep & wales[a], z[f'alone {cure}'][1] > NEAR)}")
        print(f"    spare rain {np.average(spare[a], weights=w + 1e-15):.0f} mm, began {np.average(z['start'], weights=w + 1e-15):.0f} years ago, {np.average(now, weights=w + 1e-15):.1f} m deep")

    print("\nWATER UNDER WOLD'S OWN BOGS, cm, last 1,000 years: middle (10 to 90 % of ground) [middle by redrawn blocks]")
    yearly, summer = z["water"][-10:].mean((0, 1)), z["summer"][-10:].mean(0)

    def middle(x, w, q=(0.5,)):
        o = np.argsort(x)
        e = np.cumsum(w[o]) / w.sum()
        return [100 * x[o][min(np.searchsorted(e, v), len(x) - 1)] for v in q]

    for where, q in {"all": np.ones(len(pick), bool), **nation_of}.items():
        for text, on in {"bog of 0.1 m or more": now >= peat.BOG_M, "deep": is_deep}.items():
            on = on & q[a]
            line = []
            for name, x in {"year": yearly, "growing season": level, "June to August": summer}.items():
                lo, mid, hi = middle(x[on], (room * weight[a])[on], (0.1, 0.5, 0.9))
                many = [middle(x[on], (room * t[a])[on])[0] for t in times if (room * t[a])[on].sum() > 0]
                line.append(f"{name} {mid:.0f} ({lo:.0f} to {hi:.0f}) [{np.quantile(many, 0.05):.0f} to {np.quantile(many, 0.95):.0f}]")
            print(f"  {where}, {text}, {on.sum()} fifths: " + "; ".join(line) + (f"; deep with water held at 25 cm {pass_(room, on, R['25 cm'])}, at 14 {pass_(room, on, R['14 cm'])}, at 5 {pass_(room, on, R['5 cm'])}" if text == "deep" else ""))

    print("\nFLAT GROUND, all judged squares of mean slope under 0.05, saved arms")
    full_slope, full_spare = g["slope"][n].mean(1), (g["pr"] - g["sun"])[n].sum(1)
    with np.load(Path(out) / "burns/ways-1225.npz") as w:
        nearer = w["mapped"] / w["hollow"]
    share = lambda name: (np.load(Path(arms) / f"arm-{name}.npz")["deep"][n] >= cut[:, None]).mean(1) * s.free  # noqa: E731
    got = {name: share(name) for name in ("steady-0.7", "steady-0.7-mapped", "bare-1.1", "bare-1.1-mapped")}
    level_ground = s.known & (full_slope < 0.05)
    for text, q in {"all flat": level_ground, "flat, 400 to 700 mm": level_ground & (full_spare >= 400) & (full_spare < 700), "flat, over 700 mm": level_ground & (full_spare >= 700), "flat, map's streams nearer than hollows": level_ground & (nearer < 0.8), "flat, map's streams further": level_ground & (nearer > 1.25), "steeper": s.known & (full_slope >= 0.05)}.items():
        line = []
        for name in ("steady-0.7", "bare-1.1"):
            x = got[f"{name}-mapped"] - got[name]
            many = [100 * x[v[q[v]]].mean() for v in s.draws]
            line.append(f"{name} {100 * got[name][q].mean():.1f} to {100 * got[f'{name}-mapped'][q].mean():.1f}, {100 * x[q].mean():+.1f} ({np.quantile(many, 0.05):+.1f} to {np.quantile(many, 0.95):+.1f})")
        print(f"  {text}, {q.sum()} squares, mapped {100 * s.deep[q].mean():.1f}, map's way over the hollows' {np.median(nearer[q]):.2f}: hollows to mapped streams, " + "; ".join(line))
    L = 2 * g["way"][i, k]
    stream, slide = np.pi**2 * ARM["depth"] / (4 * L**2), g["tan"][i, k] / L
    q = (slope < 0.05)[a] & (put > 0)
    most = ARM["side"] * 1000 * ARM["depth"] * 365.25
    for where, r in {"all flat missed": q, "England": q & nation_of["England"][a], "Scotland": q & nation_of["Scotland"][a]}.items():
        m = lambda x, r=r: np.average(x[r], weights=(put * weight[a])[r])  # noqa: E731
        print(f"  {where}: most that full ground can send sideways, mm a year: towards the stream {m(stream * most):.0f}, down the slope {m(slide * most):.0f}; the leak {LEAK * 365.25:.0f}")


def read(ground, rivals, out, store, countries, arms, kept, control):
    s, g, n, cut, pick, weight = sample(ground, arms, rivals, out, store, countries)
    of = {name: q for name, q in s.nations.items()}
    slope, spare = g["slope"][n].mean(1), (g["pr"] - g["sun"])[n].sum(1)
    groups = {"all": np.ones(len(s.m), bool), **of, "slope under 0.05": slope < 0.05, "400 to 700 mm spare": (spare >= 400) & (spare < 700), "England, slope under 0.05": of["England"] & (slope < 0.05), "England, 400 to 700 mm": of["England"] & (spare >= 400) & (spare < 700)}

    def load(path, pick, weight):
        z = dict(np.load(path))
        assert (z["pick"] == pick).all()
        a, k = z["a"], z["k"]
        q = {"z": z, "a": a, "k": k, "pick": pick, "weight": weight, "i": n[pick][a], "deep": cut[pick][a], "room": s.free[pick][a] / 5, "times": np.stack([np.bincount(v, minlength=len(s.m))[pick] for v in s.draws]) * weight}
        for c in CAPS:
            q[c] = replay(z[f"water {c}"], z["tas"], z["warmest"])[-1] >= q["deep"]
        return q

    def ratio(q, top, under, on=None):  # of ground, %, and its range
        on = np.ones(len(q["pick"]), bool) if on is None else on[q["pick"]]
        x, y = (np.bincount(q["a"], v, len(q["pick"])) * on for v in (top, under))
        if not (y * q["weight"]).sum() > 0:
            return "none"
        many = 100 * (q["times"] @ x) / np.maximum(q["times"] @ y, 1e-9)
        return f"{100 * (x * q['weight']).sum() / (y * q['weight']).sum():.0f} ({np.quantile(many, 0.05):.0f} to {np.quantile(many, 0.95):.0f})"

    m = load(kept, pick, weight)
    z, a, now = m["z"], m["a"], m["z"]["depth"][-1]
    is_deep = now >= m["deep"]
    grown = np.bincount(a, m["room"] * is_deep, len(pick))
    level = z["season"][-10:].mean(0)
    put, none = laid(np.maximum(s.deep[pick] - grown, 0), a, m["room"], ~is_deep, level)
    last = np.arange(len(z["water"]))[-20:][np.arange(len(z["water"])) % 20]
    print("MISSED, with no month read deeper than the layer. %, 5 to 95 by redrawn blocks")
    for c in CAPS:
        lost = (z["depth"] >= m["deep"]).any(0) & ~is_deep
        fixed = ~lost & m[c]
        late = ~lost & ~fixed & (replay(z[f"water {c}"][last], z["tas"][last], z["warmest"][last])[-1] >= m["deep"])
        far = ~lost & ~fixed & ~late & ((z[f"season {c}"] <= NEAR).mean(0) < 0.5)
        rest = ~lost & ~fixed & ~late & ~far
        warm = z["warmest"][-1] > WARM
        total = np.r_[put, none]
        for where, q in groups.items():
            on = q[pick]
            one = lambda v, on=on: np.bincount(a, put * v, len(pick)) * on  # noqa: E731, B023
            parts = {"no room": none * on, "lost": one(lost), "the reading alone": one(fixed), "late": one(late), "never near, over the limit": one(far & warm), "never near, under it": one(far & ~warm), "near, too warm": one(rest & warm), "near, too slow": one(rest & ~warm)}
            x = np.stack(list(parts.values()))
            p, many = (x * weight).sum(1), m["times"] @ x.T
            many = 100 * many / np.maximum(many.sum(1, keepdims=True), 1e-9)
            print(f"  {c} m, {where}: " + ", ".join(f"{t} {100 * v / p.sum():.0f} ({lo:.0f} to {hi:.0f})" for t, v, lo, hi in zip(parts, p, *np.quantile(many, (0.05, 0.95), 0), strict=True)))
        assert np.isclose(total.sum(), np.maximum(s.deep[pick] - grown, 0).sum())
        if c == CAPS[0]:
            kept_far = far
    first = (z["season"] <= NEAR).mean(0) < 0.5
    print("  growing months in which the layer is empty for part or all, %, last 1,000 years: " + ", ".join(f"{w} {ratio(m, put * z['dry'][-10:].mean(0), put, q)}" for w, q in groups.items()))
    print("  as first read `a`, and near 25 cm as read now: " + ", ".join(f"{w} {ratio(m, put * (first & ((z['season 0.35'] <= NEAR).mean(0) >= 0.5)), put * first, q)}" for w, q in groups.items()))

    print("CONTROL: ground turned deep by the reading alone, %")
    r = load(control, *sample(ground, arms, rivals, out, store, countries, control=True)[-2:])
    for c in CAPS:
        print(f"  {c} m: missed ground " + ", ".join(f"{w} {ratio(m, put * m[c], put, q)}" for w, q in groups.items()))
        print("         neither mapped nor grown, " + ", ".join(f"{w} {ratio(r, r['room'] * r[c], r['room'], q)}" for w, q in groups.items()))
        spot = np.bincount(a, m["room"] * (m[c] | is_deep), len(pick))
        add = np.bincount(r["a"], r["room"] * r[c], len(r["pick"]))
        known = {w: q & s.known for w, q in groups.items()}
        print("         deep bog in all, % of ground (mapped; the arm): " + ", ".join(f"{w} {100 * ((spot * weight * q[pick]).sum() + (add * r['weight'] * q[r['pick']]).sum()) / q.sum():.1f} ({100 * s.deep[q].mean():.1f}; {100 * (grown * weight * q[pick]).sum() / q.sum():.1f})" for w, q in known.items()))

    print("WHAT TAKES THE WATER, of ground never near as read now (0.35 m), growing season")
    dry, leaky, sideways = (z[f"alone {name}"][8] > NEAR for name in ("neither", "no leak", "no side"))
    for where, q in groups.items():
        print(f"  {where}: " + ", ".join(f"{t} {ratio(m, put * kept_far * v, put * kept_far, q)}" for t, v in {"air": dry, "leak": ~dry & ~leaky & sideways, "side flow": ~dry & leaky & ~sideways, "either": ~dry & ~leaky & ~sideways, "both": ~dry & leaky & sideways}.items()))
    print("WATER, mm a year, and depth read no deeper than the layer, cm in the growing season. Means over missed ground on mineral soil")
    L = 2 * g["way"][m["i"], m["k"]]
    most = ARM["side"] * 1000 * ARM["depth"] * 365.25 * (np.pi**2 * ARM["depth"] / (4 * L**2) + g["tan"][m["i"], m["k"]] / L)
    own = z["alone as it is"]
    side = np.minimum(most * own[7] / (LEAK * 365.25), own[6])  # own[6] is without the leak, which the table keeps
    for where, q in groups.items():
        w = put * weight[a] * q[pick][a] * (now < peat.BOG_M)
        if w.sum() > 0:
            f = lambda x, w=w: np.average(x, weights=w)  # noqa: E731
            print(f"  {where}: rain {f(own[3]):.0f}, air {f(own[4] + own[5]):.0f}, leak {f(own[7]):.0f}, sideways {f(side):.0f}, off the top {f(own[6] - side):.0f} | as it is {100 * f(own[8]):.0f}, no leak {100 * f(z['alone no leak'][8]):.0f}, no side {100 * f(z['alone no side'][8]):.0f}, neither {100 * f(z['alone neither'][8]):.0f}")
    print("  under wold's deep bogs: " + ", ".join(f"{w} leak {np.average(own[7], weights=(m['room'] * weight[a] * is_deep * q[pick][a]) + 1e-12):.0f}, sideways and off the top {np.average(own[6], weights=(m['room'] * weight[a] * is_deep * q[pick][a]) + 1e-12):.0f}" for w, q in of.items()))

    print("WALES, extra less right ground, and range")
    wales = of["Wales"][pick]
    extra, _ = laid(np.maximum(grown - s.deep[pick], 0) * wales, a, m["room"], is_deep, -level)
    right = m["room"] * is_deep * wales[a] - extra
    for text, x in {"slope": g["slope"][m["i"], m["k"]], "way to a hollow, m": g["way"][m["i"], m["k"]], "spare rain, mm": spare[pick][a], "warmest month": g["tas"][m["i"]].max(1), "deepest water of the growing season, cm": 100 * level, "out of reach at a leak of 2 mm, %": 100 * (z["alone leak 2"][8] > NEAR)}.items():
        e, h = (np.stack([np.bincount(a, w * x, len(pick)), np.bincount(a, w, len(pick))]) for w in (extra, right))
        d = (m["times"] @ e[0]) / (m["times"] @ e[1]) - (m["times"] @ h[0]) / (m["times"] @ h[1])
        print(f"  {text}: {e[0].sum() / e[1].sum():.3g} and {h[0].sum() / h[1].sum():.3g}, {e[0].sum() / e[1].sum() - h[0].sum() / h[1].sum():+.3g} ({np.nanquantile(d, 0.05):+.3g} to {np.nanquantile(d, 0.95):+.3g})")


if __name__ == "__main__":
    {"grow": grow, "sort": sort, "read": read}[sys.argv[1]](*sys.argv[2:])
