"""How large can the steady leak be under wet hill basins, told by what their rivers still carry days after rain in winter (leak_outsider.yaml, seventh round). Building gauges alone; no gauge is named and sums are over ten basins or more.

RANGE is the worktree of exp/leak-range (c9c3ec2), read only: its src and experiments must lead PYTHONPATH, with PYTHONDONTWRITEBYTECODE=1 and NUMBA_CACHE_DIR elsewhere. MAIN is the main checkout, which holds the flows till 22 January 2027.
uv run --with scikit-learn python experiments/leak_low_flows.py pick MAIN KEPT                 the basins, by rule; opens no flow
uv run --with scikit-learn python experiments/leak_low_flows.py books MAIN KEPT RANGE CORES    what the near Britains let down there, month by month
uv run --with scikit-learn python experiments/leak_low_flows.py made KEPT                      made-up rivers of known leak through the same reading
uv run --with scikit-learn python experiments/leak_low_flows.py rivers MAIN KEPT               the gauges beside them; `after` in its place: the same basins on both sides, and summer"""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHUT = {"Plynlimon": (278, 290, 280, 292), "Coalburn": (366, 373, 574, 581), "Allt a' Mharcaidh": (286, 293, 800, 807), "Eddleston": (321, 329, 640, 656)}  # km, a box round each
NEAR = ("c0106", "c0061", "c0075", "b0058")
SPARE, WATER, TOWN, LEAST, LONGEST = 700.0, 0.01, 0.03, 10, 10  # mm a year; shares; km2; the last day of a fall that is read
WINTER = (11, 12, 1, 2, 3)
ROCKS = {"old hard rock": (9, 10, 11, 12, 13, 14, 21, 22, 23, 24), "sandstone, limestone and grit": (1, 2, 3, 6, 16, 18, 19, 20), "mudstone and coal rocks": (4, 5, 7, 8, 17, 25, 26)}


def pick(main, kept):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    main = Path(main)
    notes = json.loads((main / "data/raw/nrfa/notes_build.json").read_text())
    area = {r["id"]: float(r["area_km2"]) for r in csv.DictReader(open(main / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    f = fetch(BRITAIN, "open", str(main / "out/gb-a1ade48-coast/natural")).fields
    with np.load(main / "out/rivers/basins.npz") as z:
        ids, km, pr, pet = z["id"].astype(int).astype(str), z["km2"], z["pr"], z["pet"]
        key = lambda t, p: np.ascontiguousarray(np.concatenate([t, p], 1).astype("f4").round(3) + 0.0).view("V96").ravel()  # noqa: E731
        first = {v.tobytes(): i for i, v in enumerate(key(f["tas"].reshape(-1, 12), f["pr"].reshape(-1, 12)))}
        at = np.array([first.get(v.tobytes(), -1) for v in key(z["tas"], z["pr"])])
    at[~np.isfinite(pr).all(1)] = -1
    r, c = at // 660, at % 660
    east, north = c + 0.5, 1230 - r - 0.5
    shut = np.zeros(len(at), bool)
    for a, b, lo, hi in SHUT.values():
        shut |= (at >= 0) & (east >= a) & (east <= b) & (north >= lo) & (north <= hi)
    left, rows = {}, []
    of = lambda name: np.where(at >= 0, f[name].reshape(-1)[at], np.nan)  # noqa: E731
    lake, rock, drift = of("open_water_fraction"), of("rock_unit"), of("drift_unit")
    for g, w in zip(ids, km, strict=True):
        if g not in notes or g not in area:
            continue
        w = np.where(at >= 0, w, 0) / max(w.sum(), 1e-9)
        placed, n = w.sum(), notes[g]
        w = w / max(placed, 1e-9)
        spare = np.nansum(w * (np.nan_to_num(pr) - np.nan_to_num(pet)).sum(1))
        why = ("over a shut place" if (shut & (w > 0)).any() else "not wet" if spare <= SPARE else "not natural" if not (n["factors-affecting-runoff"] == "N" or n["benchmark"]) else "lochs" if np.nansum(w * lake) > WATER
               else "towns" if (n["lcm2015-built-up-areas"] or 0) > TOWN else "small" if area[g] < LEAST else "ill placed" if placed < 0.9 else "")  # fmt: skip
        left[why] = left.get(why, 0) + 1
        if not why:
            share = [w[np.isin(rock, v)].sum() for v in ROCKS.values()]
            rows.append((int(g), area[g], spare, *share, w[np.isin(drift, (1, 14))].sum(), w[drift == 6].sum(), np.nansum(w * of("elevation"))))
    rows = np.array(rows)
    cell = [at[(km[list(ids).index(str(int(g)))] > 0) & (at >= 0)] for g in rows[:, 0]]
    np.savez_compressed(Path(kept) / "low-basins.npz", rows=rows, cell=np.concatenate(cell), of=np.repeat(np.arange(len(cell)), [len(v) for v in cell]))
    print("build gauges by what leaves them out:", left)
    print(f"{len(rows)} basins in {len(np.unique(rows[:, 0] // 1000))} river areas; tenth, middle and ninth tenth of area, km2 {np.quantile(rows[:, 1], (0.1, 0.5, 0.9)).round()}, spare {np.quantile(rows[:, 2], (0.1, 0.5, 0.9)).round()}, height {np.quantile(rows[:, 8], (0.1, 0.5, 0.9)).round()}")
    for j, name in enumerate([*ROCKS, "till", "mapped peat"]):
        print(f"  {name}: over half of {(rows[:, 3 + j] > 0.5).sum()} basins, {100 * rows[:, 3 + j].mean():.0f} % of ground")


def drained(job):
    """One near Britain's fifths under today's air and its own peat: leak by month, mm a day; what its layer holds full, mm; its side flow when full, mm a day."""
    name, seed, i, k, folder, ground = job
    import error_bars as eb
    import whole_range as wr

    from wold.engine import Engine, Places
    from wold.engine.params import CANOPY
    from wold.history import nation, peat

    g = eb.load(ground)
    w, was, n = wr.values(np.load(Path(folder) / f"{name}.npz")["u"]), np.load(Path(folder) / f"full-{name}-{seed}.npz")["deep"][i, k].astype(float), len(i)
    one, texture = np.ones((n, 1)), g["texture"][i][:, None]
    shed = 1000 * w["side_under"] * w["depth"] * (g["tan"][i, k] / (2 * g["way"][i, k]) + np.pi**2 * w["depth"] / (16 * g["way"][i, k] ** 2))
    takes = np.where(was >= peat.BOG_M, np.minimum(w["leak"] + shed, peat.passes(was, w["thin_days"], w["deep_days"])), w["leak"])
    p = Places([""] * n, ["lower_slope"], one, peat.SOIL_M * one, 100 * one, 0.5 * one, texture, bog=np.zeros(n, bool), plain_m=np.zeros(n), to_channel=g["way"][i, k], slope=g["tan"][i, k][:, None],
               perch=w["depth"] * one, perch_leak=1000.0 * one, peat_m=0 * one, peat_pass=takes[:, None], slab_k=w["side"] * one)  # fmt: skip
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(10))
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    e.reshape(bog=(was[None] >= peat.BOG_M)[..., None], **peat.ground(was[None], peat.SOIL_M, texture))
    high = 1 + (w["rain"] - 1) * np.clip(g["elevation"][i] / eb.HILL_M, 0, 1)
    now = {"tas": g["tas"][i].astype(float), "pr": g["pr"][i] * high[:, None], "pet": g["sun"][i] * np.where(was >= peat.BOG_M, w["thirst_bog"], w["thirst_ground"])[:, None]}
    rng = np.random.default_rng(seed)
    for _ in range(5):
        e.year(peat.weather(now, 1, rng))
    e._recession = e._recession * 1e9  # the table keeps what leaks, so that it can be told
    got, empty, open_ = [], e.state["table"].copy(), np.zeros(n)
    for _ in range(20):
        e.state["table"][:] = empty  # else 20 years of leak fill the ground and press on the layer
        before, book = empty[0].copy(), e.books[0].copy()
        t = e.year(peat.weather(now, 1, rng), keep=True)["months"]["table"][0]
        got.append(np.diff(np.concatenate([before[:, None], t], -1), axis=-1))
        rain, caught, drunk, stream = (e.books[0] - book)[:, :4].T
        open_ += (rain - caught - drunk - stream - got[-1].sum(-1)) / 20
    if np.abs(open_).max() > 15:  # mm a year, as the soil's own store may change
        raise ValueError(f"the books are out by {np.abs(open_).max():.0f} mm a year")
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    room = np.vectorize(_held)(e._base, e._held_yield, e._loose).reshape(n)
    own = 1000 * w["side"] * w["depth"] * (g["tan"][i, k] / (2 * g["way"][i, k]) + np.pi**2 * w["depth"] / (16 * g["way"][i, k] ** 2))
    return name, seed, np.mean(got, 0) / days, takes, room, own, was, (np.array(got) / days).astype("f4")


def _held(base, given, loose):
    from wold.engine.core import _full

    return _full(base, given, loose) if base > 0 else 0.0


def now(u, i, k, was, engine, years):
    """`years` of today's air, after five to settle, over fifths k of squares i that keep `was` m of peat, by draw `u` and an engine of its own. The share of months of 5.5 degC or more with water within 0.3 m, and how many such months."""
    import error_bars as eb
    import whole_range as wr

    from wold.engine import Places
    from wold.engine.params import CANOPY
    from wold.history import nation, peat

    g, w, n = eb.GROUND, wr.values(u), len(i)
    one, texture = np.ones((n, 1)), g["texture"][i][:, None]
    shed = 1000 * w["side_under"] * w["depth"] * (g["tan"][i, k] / (2 * g["way"][i, k]) + np.pi**2 * w["depth"] / (16 * g["way"][i, k] ** 2))
    takes = np.where(was >= peat.BOG_M, np.minimum(w["leak"] + shed, peat.passes(was, w["thin_days"], w["deep_days"])), w["leak"])
    p = Places([""] * n, ["lower_slope"], one, peat.SOIL_M * one, 100 * one, 0.5 * one, texture, bog=np.zeros(n, bool), plain_m=np.zeros(n), to_channel=g["way"][i, k], slope=g["tan"][i, k][:, None],
               perch=w["depth"] * one, perch_leak=1000.0 * one, peat_m=0 * one, peat_pass=takes[:, None], slab_k=w["side"] * one)  # fmt: skip
    e = engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(10))
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    e.reshape(bog=(was[None] >= peat.BOG_M)[..., None], **peat.ground(was[None], peat.SOIL_M, texture))
    high = 1 + (w["rain"] - 1) * np.clip(g["elevation"][i] / eb.HILL_M, 0, 1)
    air = {"tas": g["tas"][i].astype(float), "pr": g["pr"][i] * high[:, None], "pet": g["sun"][i] * np.where(was >= peat.BOG_M, w["thirst_bog"], w["thirst_ground"])[:, None]}
    rng, grows, wet = np.random.default_rng(0), air["tas"] >= 5.5, np.zeros(n)
    for y in range(5 + years):
        m = e.year(peat.weather(air, 1, rng))["water_depth"][0, :, 0]
        if y >= 5:
            wet += ((m <= 0.3) & grows).sum(-1) / years
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError(f"the books are out by {np.abs(e.residual()).max()} mm")
    return wet / np.maximum(grows.sum(-1), 1), grows.sum(-1)


def books(main, kept, folder, cores):
    ground, whole = str(Path(folder) / "out/prepared.npz"), str(Path(folder) / "out/whole")
    with np.load(ground) as z:
        where, there, free = {int(a) * 660 + int(b): n for n, (a, b) in enumerate(z["at"])}, z["there"], z["free"]
    with np.load(Path(kept) / "low-basins.npz") as z:
        cell, of = z["cell"], z["of"]
    row = np.array([where.get(int(v), -1) for v in cell])
    print(f"{(row >= 0).sum()} sampled squares in {len(np.unique(of[row >= 0]))} of {of.max() + 1} basins")
    squares = np.unique(row[row >= 0])
    a, k = np.nonzero(there[squares])
    i = squares[a]
    with ProcessPoolExecutor(int(cores)) as pool:
        got = list(pool.map(drained, [(name, s, i, k, whole, ground) for name in NEAR for s in (0, 1)]))
    save = {"i": i, "k": k, "row": row, "of": of, "free": free}
    for name, seed, leak, takes, room, own, was, years in got:
        save |= {f"{name}-{seed}-{v}": x for v, x in (("leak", leak), ("takes", takes), ("room", room), ("own", own), ("was", was), ("years", years))}
        cold = leak[:, [m - 1 for m in WINTER]].mean(1)
        print(f"{name} seed {seed}: peat of 0.1 m or more on {100 * np.mean(was >= 0.1):.0f} % of fifths; lets down {leak.mean() * 365.25:.0f} mm a year, {cold.mean():.2f} mm a day in November to March, {leak[:, 5:8].mean():.2f} in June to August;"
              f" bare ground {cold[was < 0.1].mean():.2f}; layer holds {np.median(room):.0f} mm, sheds {np.median(own):.1f} (5 to 95 %: {np.quantile(own, 0.05):.1f} to {np.quantile(own, 0.95):.1f}) mm a day when full")  # fmt: skip
    np.savez_compressed(Path(kept) / "low-books.npz", **save)


def falls(q, month):
    """Flow on each day of every winter fall, (falls, days 0 to LONGEST): a run of days with none above the day before, from its first and highest day, as engine_flow.yaml has it; 5 days or more."""
    out, n = [], len(q)
    ok = np.isfinite(q) & (q > 0)
    j = 0
    while j < n - 1:
        m = j
        while m + 1 < n and ok[m] and ok[m + 1] and q[m + 1] <= q[m]:
            m += 1
        if m - j >= 5 and month[j] in WINTER:
            v = np.full(LONGEST + 1, np.nan)
            v[: min(m - j, LONGEST) + 1] = q[j : min(m, j + LONGEST) + 1]
            out.append(v)
        j = max(m, j + 1)
    return np.array(out).reshape(-1, LONGEST + 1)


def read(q, month):
    """Middle fall's flow on days 3, 5, 7 and 10; the winter flow passed on nine days in ten; the winter flow under the line of five-day lows; all flow, year round; the flow of June to August passed on nine days in ten."""
    v, cold = falls(q, month), np.isin(month, WINTER) & np.isfinite(q)
    at = [np.nanmedian(v[:, d]) if np.isfinite(v[:, d]).sum() >= 10 else np.nan for d in (3, 5, 7, 10)]
    return np.array([*at, np.quantile(q[cold], 0.1), line(q)[cold].mean(), np.nanmean(q), np.nanquantile(q[np.isin(month, (6, 7, 8))], 0.1)])


def line(q):
    n = len(q) // 5
    b = np.where(np.isfinite(q[: 5 * n]), q[: 5 * n], np.inf).reshape(n, 5)
    low, at = b.min(1), np.arange(n) * 5 + b.argmin(1)
    turn = np.r_[False, (0.9 * low[1:-1] < low[:-2]) & (0.9 * low[1:-1] < low[2:]), False] & np.isfinite(low)
    return np.minimum(np.interp(np.arange(len(q)), at[turn], low[turn]), np.where(np.isfinite(q), q, np.inf))


SAID = ("day 3", "day 5", "day 7", "day 10", "winter nine in ten", "winter line", "all", "summer nine in ten")


def made(kept):
    days = np.arange("1990-01-01", "2010-01-01", dtype="datetime64[D]")
    month, rng = days.astype("datetime64[M]").astype(int) % 12 + 1, np.random.default_rng(0)
    swing = np.cos(2 * np.pi * (month - 1) / 12)
    print("made-up rivers: 1,800 mm of rain in wet and dry spells, a layer of S mm that leaks L mm a day while wet; what it cannot hold runs off in 1 and 8 days, two thirds and a third; the leak comes out in T days\nread: " + ", ".join(SAID) + " | true winter leak")
    for room in (15, 40):
        for leak in (0.5, 1.0, 2.4, 4.0):
            for slow in (0, 5, 20, 45):
                wet, p = False, np.zeros(len(days))
                for d in range(len(days)):
                    wet = rng.random() < (0.78 + 0.05 * swing[d] if wet else 0.33 + 0.07 * swing[d])
                    p[d] = rng.gamma(0.75, 11.0 * (1 + 0.3 * swing[d])) if wet else 0
                dry, s, a, b, c, q, gone = 1.5 - 1.2 * swing, room, 0.0, 0.0, 0.0, np.zeros(len(days)), np.zeros(len(days))
                for d in range(len(days)):
                    s = max(s + p[d] - dry[d], 0)
                    gone[d] = min(s, leak)
                    s -= gone[d]
                    over, s = max(s - room, 0), min(s, room)
                    a, b, c = a + over * 2 / 3, b + over / 3, c + gone[d]
                    x, y, z = a * (1 - np.exp(-1)), b * (1 - np.exp(-1 / 8)), c * (1 - np.exp(-1 / slow)) if slow else c
                    a, b, c, q[d] = a - x, b - y, c - z, x + y + z
                print(f"  S {room}, L {leak}, T {slow}: " + ", ".join(f"{v:.2f}" for v in read(q[365:], month[365:])) + f" | {gone[np.isin(month, WINTER)].mean():.2f}")


def seen_of(main, rows):
    with np.load(Path(main) / "data/raw/nrfa/daily_build.npz") as z:
        where, every = {int(g): n for n, g in enumerate(z["id"])}, z["q"]
    month = np.arange("2000-01-01", "2025-01-01", dtype="datetime64[D]").astype("datetime64[M]").astype(int) % 12 + 1
    seen = np.full((len(rows), 8), np.nan)
    for n, r in enumerate(rows):
        q = every[where[int(r[0])]].astype(float) * 86.4 / r[1]
        if np.isfinite(q).mean() >= 0.6:
            seen[n] = read(q, month)
    return seen


def after(main, kept):
    """Looked at after the verdict: the same basins on both sides, and each Britain's leak, year by year, through a store that empties in so many days."""
    with np.load(Path(kept) / "low-basins.npz") as z:
        rows = z["rows"]
    seen, b = seen_of(main, rows), np.load(Path(kept) / "low-books.npz")
    spot, on = np.full(int(b["i"].max()) + 1, -1), b["row"] >= 0
    spot[np.unique(b["i"])] = np.arange(len(np.unique(b["i"])))
    square, basin = spot[b["row"][on]], b["of"][on]
    here = np.array([n for n in np.unique(basin) if np.isfinite(seen[n]).all()])
    areas, rng = rows[here, 0] // 1000, np.random.default_rng(1)
    sets = [np.flatnonzero(areas == a) for a in np.unique(areas)]
    draws = [np.concatenate([sets[v] for v in rng.integers(len(sets), size=len(sets))]) for _ in range(2000)]
    ends = lambda v: f"{v.mean():.2f} ({np.quantile([v[i].mean() for i in draws], 0.05):.2f} to {np.quantile([v[i].mean() for i in draws], 0.95):.2f})"  # noqa: E731
    print(f"{len(here)} basins with both, {len(sets)} river areas. River: day 10 {ends(seen[here, 3])}, winter nine in ten {ends(seen[here, 4])}, summer nine in ten {ends(seen[here, 7])}")
    length = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    month = np.tile(np.repeat(np.arange(1, 13), length), 20)
    for name in NEAR:
        for slow in (20, 45, 90):
            got = []
            for s in (0, 1):
                y = b[f"{name}-{s}-years"]  # years, fifths, months
                each = np.stack([np.bincount(spot[b["i"]], v) for v in y.transpose(0, 2, 1).reshape(240, -1)], 1) / np.bincount(spot[b["i"]])[:, None]
                c = np.stack([each[square[basin == n]].mean(0) for n in here])
                store, out = c.mean(1) * slow, np.empty((len(here), len(month)))
                for d in range(len(month)):
                    store = store + c[:, d // 365 * 12 + month[d] - 1]
                    out[:, d] = store * (1 - np.exp(-1 / slow))
                    store = store - out[:, d]
                out = out[:, 365:]
                cold, hot = np.isin(month[365:], WINTER), np.isin(month[365:], (6, 7, 8))
                got.append([out[:, cold].mean(1), np.quantile(out[:, cold], 0.1, 1), np.quantile(out[:, hot], 0.1, 1)])
            w = np.mean(got, 0)
            print(f"  {name}, leaked water waits {slow} days: winter {ends(w[0])}, its lowest tenth {ends(w[1])}, summer's lowest tenth {ends(w[2])} | wold less river: day 10 {ends(w[0] - seen[here, 3])}, winter nine in ten {ends(w[1] - seen[here, 4])}, summer {ends(w[2] - seen[here, 7])}")


def rivers(main, kept):
    with np.load(Path(kept) / "low-basins.npz") as z:
        rows = z["rows"]
    seen = seen_of(main, rows)
    use = np.isfinite(seen).all(1)
    rows, seen, rng = rows[use], seen[use], np.random.default_rng(1)
    b = np.load(Path(kept) / "low-books.npz")
    told, spot = {}, np.full(int(b["i"].max()) + 1, -1)
    spot[np.unique(b["i"])] = np.arange(len(np.unique(b["i"])))
    on = b["row"] >= 0
    basin, square = b["of"][on], spot[b["row"][on]]
    many = np.bincount(b["i"] * 0 + spot[b["i"]])
    each = lambda v: np.bincount(spot[b["i"]], v) / many  # noqa: E731
    grow = np.exp(np.linspace(np.log(0.05), np.log(12), 120))
    for name in NEAR:
        for s in (0, 1):
            g = {v: b[f"{name}-{s}-{v}"] for v in ("leak", "takes", "room", "own", "was")}
            bare, at = g["was"] < 0.1, np.array([m - 1 for m in WINTER])
            steady, rate = g["leak"][:, at].mean(1), np.median(g["takes"][bare])
            held = lambda x, d, g=g, bare=bare: (lambda take: each(np.clip(g["room"] - (d - 1) * (take + g["own"]), 0, take)))(np.where(bare, x, np.minimum(g["takes"], x)))  # noqa: E731
            told[name, s] = {"months": each(steady), "summer": each(g["leak"][:, 5:8].mean(1)), "rate": rate, "at once": {x or "own": np.stack([held(x or rate, d) for d in (3, 5, 7, 10)]) for x in (None, 1, 2, 4)},
                             "if": np.stack([each(np.where(bare, np.minimum(x, steady * np.maximum(x / rate, 1)), np.minimum(steady, x))) for x in grow])}  # fmt: skip
    groups = {"all": np.ones(len(rows), bool)} | {name: rows[:, 3 + j] > 0.5 for j, name in enumerate(ROCKS)} | {"over half till": rows[:, 6] > 0.5, "under a quarter till and peat": rows[:, 6] + rows[:, 7] < 0.25}
    ids = np.flatnonzero(use)
    for name, q in groups.items():
        if q.sum() < 10:
            print(f"{name}: {q.sum()} basins, too few to tell")
            continue
        areas = rows[q, 0] // 1000
        sets = [np.flatnonzero(areas == a) for a in np.unique(areas)]
        draws = [np.concatenate([sets[v] for v in rng.integers(len(sets), size=len(sets))]) for _ in range(2000)]
        ends = lambda v, draws=draws: np.quantile([v[i].mean() for i in draws], (0.05, 0.95))  # noqa: E731
        print(f"\n{name}: {q.sum()} basins, {len(sets)} river areas; spare {rows[q, 2].mean():.0f} mm a year, river {seen[q, 6].mean() * 365.25:.0f} ({' to '.join(f'{v * 365.25:.0f}' for v in ends(seen[q, 6]))})")
        for j, what in enumerate(SAID[:6]):
            v = seen[q, j]
            lo, hi = ends(v)
            print(f"  {what}: mean {v.mean():.2f} ({lo:.2f} to {hi:.2f}) mm a day; middle {np.median(v):.2f}, tenths {np.quantile(v, 0.1):.2f} and {np.quantile(v, 0.9):.2f}; over 1, 2, 4: {[round(float(100 * np.mean(v > x))) for x in (1, 2, 4)]} % of basins")
        in_ = np.isin(basin, ids[q])
        pool = lambda v, in_=in_: np.array([v[square[in_ & (basin == n)]].mean() for n in np.unique(basin[in_])]).mean()  # noqa: E731
        print(f"  wold, in {len(np.unique(basin[in_]))} of them with sampled squares ({in_.sum()} squares):")
        for name_ in NEAR:
            a, c = told[name_, 0], told[name_, 1]
            curve = np.array([pool((x + y) / 2) for x, y in zip(a["if"], c["if"], strict=True)])
            most = np.array([ends(seen[q, j])[1] * 1.15 for j in range(8)])
            agree = {SAID[j]: [np.interp(x, curve, grow) if x < curve[-1] else np.inf for x in (seen[q, j].mean(), most[j])] for j in (3, 4, 5)}
            print(f"    {name_}, leak {a['rate']:.2f}. Through a slow store: winter {pool((a['months'] + c['months']) / 2):.2f}, summer {pool((a['summer'] + c['summer']) / 2):.2f}, for at most {most[3]:.2f}, {most[4]:.2f}, {most[5]:.2f} and, summer, {most[7]:.2f}; leak of bare ground the rivers allow, middle and most: " + "; ".join(f"{k} {v[0]:.2f}, {v[1]:.2f}" for k, v in agree.items()))
            for x in a["at once"]:
                v = [pool((a["at once"][x][d] + c["at once"][x][d]) / 2) for d in range(4)]
                print(f"      out at once, leak {x}: days 3, 5, 7, 10 {', '.join(f'{y:.2f}' for y in v)}, for at most {', '.join(f'{y:.2f}' for y in most[:4])}: {'over on day ' + ' and '.join(str((3, 5, 7, 10)[d]) for d in range(4) if v[d] > most[d]) if any(y > m for y, m in zip(v, most, strict=False)) else 'allowed'}")


if __name__ == "__main__":
    {"pick": pick, "books": books, "made": made, "rivers": rivers, "after": after}[sys.argv[1]](*sys.argv[2:])
