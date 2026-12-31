"""Where the quick outlet opens, taken from the map: yield times the height of low ground over the stream (experiments/hold_from_ground.yaml).

uv run python experiments/hold_from_ground.py paper STORE BASINS.npz     # what two readings of the map give, by ground, and how wet plains would stand. Nothing is scored
uv run python experiments/hold_from_ground.py set STORE BASINS.npz NRFA_FOLDER     # slow and quick, on slice 8's setting half
uv run python experiments/hold_from_ground.py british STORE     # England's build wells, known
uv run python experiments/hold_from_ground.py draw     # new Dutch wells from maps and dates; writes hold_from_ground_wells.csv
uv run python experiments/hold_from_ground.py rehearse [STORE BASINS.npz NRFA_FOLDER]     # the two tests below on what is opened: Dutch wells, or rivers
uv run python experiments/hold_from_ground.py dutch    # THE TEST on the new wells
uv run python experiments/hold_from_ground.py rivers STORE BASINS.npz NRFA_FOLDER     # THE TEST on the archive's test gauges
"""

import csv
import itertools
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import engine_flow as ef
import two_outlets as two

from wold.engine.params import TEXTURES

LOW = ("floodplain", "valley_floor", "lower_slope", "mid_slope", "upper_slope", "steep")  # not the bank: its top stands over the channel it holds


def ground(store, path):
    """The squares of two_outlets.water in the build basins: places, fields, rows and columns."""
    from daily_flows import places
    from wold.history.guard import BRITAIN

    from wold.engine.site import read_cells
    from wold.store import fetch

    d, use = np.load(path), np.load(two.WATER)["use"]
    f = fetch(BRITAIN, "open", store).fields
    row, col = np.divmod(places(d, f)[use], 660)
    return *read_cells(store, BRITAIN, row, col), row, col


def heights(p) -> dict[str, np.ndarray]:
    """m over the stream. `lowest`: the lowest dry habitat with ground in the square. `wettest tenth`: the height under which a tenth of the square's dry land lies, habitat by habitat."""
    k = [p.habitats.index(h) for h in LOW]
    a, z = p.area[:, k], np.where(p.area[:, k] > 0, p.height[:, k], np.inf)
    order = np.argsort(z, 1)
    lies = np.cumsum(np.take_along_axis(a, order, 1), 1) / np.maximum(a.sum(1, keepdims=True), 1e-12)
    tenth = np.take_along_axis(np.take_along_axis(z, order, 1), (lies >= 0.1).argmax(1)[:, None], 1)[:, 0]
    return {"lowest": z.min(1), "wettest tenth": tenth}


def valley(store) -> tuple[np.ndarray, np.ndarray]:
    """For every square of Britain the height over the stream, m, of the lowest of its floodplain, valley floor and lower slope; where it has none, that of the nearest square that has. And which have none."""
    from scipy.ndimage import distance_transform_edt
    from wold.history.guard import BRITAIN

    from wold.store import fetch, load_manifest

    f, names = fetch(BRITAIN, "open", store).fields, [c["name"] for c in load_manifest(store, "open")["classes"]]
    k = [names.index(h) for h in LOW[:3]]
    share, z = np.nan_to_num(f["site_fraction[class]"][..., k]), f["height_over_stream[class]"][..., k]
    low = np.where((share > 0) & np.isfinite(z), z, np.inf).min(-1)
    none = ~np.isfinite(low)
    return low[tuple(distance_transform_edt(none, return_distances=False, return_indices=True))].astype(float), none


def holds(store, path) -> tuple[np.ndarray, int]:
    """The hold from the map, mm, for the squares of two_outlets.water; a square that is all water has no soil of its own and takes silt loam, as the checks' soil has it. And how many of those there are."""
    from daily_flows import places
    from wold.history.guard import BRITAIN

    from wold.engine.site import read_cells
    from wold.store import fetch, load_manifest

    d, use, f = np.load(path), np.load(two.WATER)["use"], fetch(BRITAIN, "open", store).fields
    row, col = np.divmod(places(d, f)[use], 660)
    dry = [i for i, c in enumerate(load_manifest(store, "open")["classes"]) if not c["treeless"]]
    land = np.nan_to_num(f["site_fraction[class]"][row, col][:, dry]).sum(-1) > 0
    y = np.full(len(use), TEXTURES["silt_loam"][3])
    y[land] = yields(read_cells(store, BRITAIN, row[land], col[land])[0])
    return 1000 * y * valley(store)[0][row, col], int((~land).sum())


def yields(p) -> np.ndarray:
    return (np.vectorize(lambda t: TEXTURES[t][3])(p.texture) * p.area).sum(1)


def paper():
    from wold.sources.ground import BEDROCK, SUPERFICIAL

    p, f, row, col = ground(*sys.argv[2:4])
    z = np.load(two.WATER)
    y, h, bed, sup = yields(p), heights(p), np.nan_to_num(f["bedrock_class"]).astype(int), np.nan_to_num(f["superficial_class"]).astype(int)
    low, none = valley(sys.argv[2])
    h["nearest valley"], bare = low[row, col], none[row, col]
    names = lambda table, i: table[i] if not isinstance(table, dict) else table.get(i, str(i))  # noqa: E731
    top = 1000 * y * (p.area * p.height).sum(1)
    k = p.habitats.index("floodplain")
    groups = {"all": y > 0, "bare chalk": z["chalk"]}
    for i in np.unique(bed[sup == 0]):
        groups[f"bare {names(BEDROCK, i)}"] = (bed == i) & (sup == 0)
    for i in np.unique(sup[sup > 0]):
        groups[f"under {names(SUPERFICIAL, i)}"] = sup == i
    groups["floodplain on a third or more"] = p.area[:, k] >= 1 / 3
    q = lambda v: " ".join(f"{x:6.0f}" for x in np.percentile(v[np.isfinite(v)], [10, 50, 90]))  # noqa: E731
    print("squares of the build basins. Yield; hold by each reading, mm, 10, 50 and 90 % of squares; the engine's own full table, mm, middle; low height, m, middle")
    for name, on in groups.items():
        if on.sum() >= 200:
            print(f"  {name:36s}{on.sum():6d}  {np.median(y[on]):.2f}  lowest {q(1000 * (y * h['lowest'])[on])}   tenth {q(1000 * (y * h['wettest tenth'])[on])}   nearest valley {q(1000 * (y * h['nearest valley'])[on])}   no valley {bare[on].mean():4.0%}   full {np.median(top[on]):6.0f}   {np.median(h['lowest'][on]):.2f}")
    print("which habitat is the lowest:", {n: f"{np.mean(np.where(p.area[:, [p.habitats.index(x) for x in LOW]] > 0, p.height[:, [p.habitats.index(x) for x in LOW]], np.inf).argmin(1) == j):.0%}" for j, n in enumerate(LOW)})
    flat = f["slope"] < 0.5
    print(f"flat squares, under half a degree: {flat.sum()}, hold by the lowest {q(1000 * (y * h['lowest'])[flat])}; squares the tide reaches: {int((np.asarray(p.sea) > -np.inf).sum()) if p.sea is not None else 0}")
    print("\nfloodplain under slow 90 and quick 3 days: depth to the table in December to February and May to August, m, middle; share of plains with it within 0.3 m in winter, by yearly rain")
    has, rain = p.area[:, k] > 0.02, z["rain"]
    for name, hold in (("lowest", 1000 * y * h["lowest"]), ("wettest tenth", 1000 * y * h["wettest tenth"]), ("nearest valley", 1000 * y * h["nearest valley"]), ("150 mm", np.full(len(y), 150.0)), ("one outlet, 45 days", None)):
        kept, _, worst = two.run(z["gain"], 45.0 if hold is None else 90.0, np.full(len(y), two.NEVER) if hold is None else np.maximum(hold, 0.0), 3.0)
        if worst.max() > 1e-7:
            raise ValueError("the books do not balance")
        month = kept.reshape(len(y), -1, 12).mean(1) / 1000 / y[:, None]
        w, s = (np.maximum(p.height[:, k] - month[:, m].mean(1), 0) for m in ([11, 0, 1], [4, 5, 6, 7]))
        print(f"  {name:20s}", "  ".join(f"{t}, {int((has & on).sum())}: {np.median(w[has & on]):.2f} {np.median(s[has & on]):.2f} {np.average((w < 0.3)[has & on], weights=p.area[has & on, k]):4.0%}" for t, on in
                                      (("under 650 mm", rain < 650), ("650 to 800", (rain >= 650) & (rain < 800)), ("800 to 1200", (rain >= 800) & (rain < 1200)), ("over 1200", rain >= 1200))))


def choose():
    """Slow and quick for the hold from the map, on slice 8's setting half; then the three arms on slice 8's other half, which has been read."""
    r = two.Rivers(sys.argv[3], sys.argv[4])
    p, _, row, col = ground(*sys.argv[2:4])
    hold = np.where(r.chalk, two.NEVER, 1000 * yields(p) * valley(sys.argv[2])[0][row, col])
    np.savez(two.OUT / "hold_from_ground.npz", hold=hold)

    def flow(slow, h, quick):
        _, out, worst = two.run(r.gain, float(slow), h, float(quick))
        if worst.max() > 1e-7:
            raise ValueError("the books do not balance")
        return r.year(out)

    near = (r.w[r.on] > 0).any(0)
    w, gain = r.w, r.gain
    r.w, r.gain = w[:, near], np.ascontiguousarray(gain[near])
    tried = {v: two.loss(r, flow(v[0], hold[near], v[1]), r.on) for v in itertools.product(two.SLOW, two.QUICK)}
    r.w, r.gain = w, gain
    best = sorted(tried, key=tried.get)
    print("least on the setting half (slow, quick days):", [(v, round(tried[v], 3)) for v in best[:6]])
    for j, name in enumerate(("slow", "quick")):
        print(f"  {name}, the best with each held:", {x: round(min(t for v, t in tried.items() if v[j] == x), 2) for x in (two.SLOW, two.QUICK)[j]})
    (two.OUT / "hold_from_ground.json").write_text(json.dumps(dict(zip(("slow", "quick"), best[0], strict=True))))
    fixed = np.where(r.chalk, two.NEVER, 150.0)
    arms = {"hold from the map": flow(best[0][0], hold, best[0][1]), "hold 150 mm, slice 8": flow(90, fixed, 3), "one outlet, 45 days": flow(45, np.full(len(gain), two.NEVER), 1)}
    for t, on in {"setting half": r.on, "slice 8's other half, KNOWN": ~r.on, "of it under 800 mm": ~r.on & (r.rain < 800), "of it chalk": ~r.on & (r.rock == 0)}.items():
        print(f"  {t}, {on.sum()}")
        for name, v in arms.items():
            r.say(name, v, on)


NEW = "hold_from_ground_wells.csv"


def draw():
    """Building wells over 1 km from every one opened, by map and dates alone, as standing_table.choose: turn by turn over the squares, two to a 1 km cell at most."""
    import dutch_table as dt
    import dutch_table_get as get

    wells, opened = get.building(), []
    for name in ("dutch_table_wells.csv", "standing_table_wells.csv"):
        get.LIST = name
        opened += get.chosen()
    ox, oy = (np.array([float(r[k]) for r in opened]) for k in ("x_rd", "y_rd"))
    far = {i for i, r in wells.items() if np.hypot(ox - float(r["x_rd"]), oy - float(r["y_rd"])).min() > 1000}
    where = dict(zip(wells, get.Soil().at([float(r["x_rd"]) for r in wells.values()], [float(r["y_rd"]) for r in wells.values()]), strict=True))
    records = defaultdict(lambda: defaultdict(list))
    for r in json.loads((get.OUT / "tubes.json").read_text()):
        g = float(wells[r["well"]]["ground_m_nap"])
        if r["well"] in far and g - r["top"] >= 0 and g - r["bottom"] <= 5 and r["first"] and r["last"]:
            records[r["well"]][r["tube"], round(g - r["top"], 2), round(g - r["bottom"], 2)].append((r["first"][:10], r["last"][:10]))
    mark, pool = (lambda *a: get._hash("two outlets", *a)), defaultdict(lambda: defaultdict(list))
    for i in sorted(far, key=mark):
        kind, text, unit = where[i]
        tubes = [k for k, spans in records[i].items() if get._winters(spans) >= 5]
        if kind != "not mapped" and kind not in dt.CLAY and tubes:
            pool[kind if kind in ("sand", "peaty") else "rest"][wells[i]["square"]].append((i, min(tubes, key=lambda k: (k[2], k[0])), kind, text, unit))
    print(f"{len(opened)} opened; {len(far)} unread over 1 km from any of them;", {k: (sum(map(len, by.values())), len(by)) for k, by in pool.items()}, "with five winters: wells, squares")
    taken, cells = [], Counter()
    cell = lambda i: tuple(int(float(wells[i][k]) // 1000) for k in ("x_rd", "y_rd"))  # noqa: E731
    for kind, many in (("sand", 260), ("peaty", 100), ("rest", 40)):
        n, queue = 0, sorted(pool[kind], key=mark)
        while n < many and queue:
            for s in list(queue):
                at = pool[kind][s]
                while at and cells[cell(at[0][0])] >= 2:
                    at.pop(0)
                if not at:
                    queue.remove(s)
                elif n < many:
                    cells[cell(at[0][0])] += 1
                    taken.append(at.pop(0))
                    n += 1
    with open(get.HERE / NEW, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["bro_id", "tube", "square", "half", "x_rd", "y_rd", "ground_m_nap", "screen_top_m", "screen_bottom_m", "ground", "texture", "soil"])
        for i, tube, kind, text, unit in sorted(taken):
            r = wells[i]
            out.writerow([i, tube[0], r["square"], "new", r["x_rd"], r["y_rd"], r["ground_m_nap"], tube[1], tube[2], kind, text, unit])
    print(len(taken), Counter(t[2] for t in taken), "in squares", dict(Counter(wells[t[0]]["square"] for t in taken)))


def dutch(new=True):
    """The frozen rule, wold and the line on the new wells; `rehearse` runs the same code on the second opened list. The line is set on opened wells only."""
    import dutch_table as dt
    import dutch_table_get as get
    import one_store as one
    import standing_table as st

    n = json.loads((two.OUT / "hold_from_ground.json").read_text())
    kept = {}
    for name in ("dutch_table_wells.csv", "standing_table_wells.csv", *([NEW] if new else [])):
        get.LIST, dt.KEPT = name, get.OUT if name == "dutch_table_wells.csv" else get.OUT / Path(name).stem
        d, seen = dt.ready()
        kept[name] = d, seen, st.off_clay(d)
    fit = list(kept.values())[:2] if new else list(kept.values())[:1]
    d, seen, q = list(kept.values())[-1]
    sq = d["square"][q]
    seen = {k: v[q] for k, v in seen.items()}
    x = np.concatenate([np.minimum(e["over_main"][k], dt.HIGH) for e, _, k in fit])
    target = np.concatenate([np.column_stack([s["year"], s["swing"]])[k] for _, s, k in fit])
    at = np.column_stack([np.ones(q.sum()), np.minimum(d["over_main"][q], dt.HIGH)])
    made = np.maximum(at @ np.stack([dt.least(np.column_stack([np.ones(len(x)), x]), target[:, k]) for k in range(13)], 1), 0)
    w = one.Wells({k: d[k] for k in one.NEEDS}, q, curve="Rawls", air="measured")
    full = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), w.z.shape).copy())  # noqa: E731
    out, _, worst = one.columns(one.TABLE_FIRST, *w.weather, w.cap, w.cap_top, w.top_roots, w.reach_to, w.hyd, w.curve, w.z, full(n["slow"] / w.sy), full(n["quick"] / w.sy), full(w.z - w.under))
    arms = {"line": {"year": made[:, :12], "swing": made[:, 12]}, "wold": {k: v[q] for k, v in dt.made_by(d, q).items()},
            "two outlets": dt.summary(np.where(np.isnan(d["seen"][q]), np.nan, out.reshape(len(out), dt.N, 12)[:, dt.SEEN]))}
    err = {k: np.abs(m["year"] - seen["year"]).mean(1) for k, m in arms.items()}
    print(f"{q.sum()} of {len(q)} wells kept, {len(set(sq))} squares. Mean error of the mean year's months (middle), m. Numbers {n}")
    for name, m in arms.items():
        one.say(name, m, seen, sq, arms["line"])
    for g in ("sand", "peaty"):
        on = d["soil"][q] == g
        print(f"  {g}, {on.sum()}:", {k: round(float(v[on].mean()), 3) for k, v in err.items()})
    less = dt.drawn(err["two outlets"] - err["wold"], sq)
    print("two outlets less wold {:+.3f} ({:+.3f} to {:+.3f});".format(*less), f"MARK, 0.05 or more under and clear of nought: {less[0] <= -0.05 and less[2] < 0}; books {worst.max():.1e}, met {worst.max() < 1e-7}")


def rivers(part="test"):
    """The frozen rule at the gauges of `part`; needs `two_outlets.water` for them, made here."""
    ef.PART, two.WATER = part, two.OUT / f"two_outlets_water_{part}.npz"
    store, path, folder = sys.argv[2:5]
    if not two.WATER.exists():
        two.water()
    n, r = json.loads((two.OUT / "hold_from_ground.json").read_text()), two.Rivers(path, folder)
    hold, lakes = holds(store, path)
    hold = np.where(r.chalk, two.NEVER, hold)
    print(f"{len(hold)} squares, {lakes} of them all water")
    flow = lambda slow, h, quick: r.year(two.run(r.gain, float(slow), h, float(quick))[1])  # noqa: E731
    held = np.array(list(two.rivers.RECORDED.values()))[r.group][:, None]
    mean = r.gain.reshape(len(r.gain), -1, 12).mean(1)
    arms = {"hold from the map": flow(n["slow"], hold, n["quick"]), "one outlet, 45 days": flow(45, np.full(len(hold), two.NEVER), 1),
            "the checks' rule": r.year((1 - held) * mean + held * two.rivers.wait(mean, two.rivers.RECORDED_DAYS))}
    whole = np.isfinite(r.real).all(1)
    sets = {"all": whole, "chalk": whole & (r.rock == 0), "under 800 mm": whole & (r.rain < 800), "over 1500 mm": whole & (r.rain >= 1500)}
    for t, on in sets.items():
        print(f"  {part}, {t}, {on.sum()}")
        for name, v in arms.items():
            r.say(name, v, on)
    area, rng = np.array([int(i) // 1000 for i in r.ids])[whole], np.random.default_rng(1)
    less = (r.miss(arms["hold from the map"])[1] - r.miss(arms["one outlet, 45 days"])[1])[whole]
    by = [less[area == a] for a in np.unique(area)]
    draws = [np.median(np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))])) for _ in range(2000)]
    bias = r.miss(arms["hold from the map"])[0][whole]
    print(f"each month, map less one outlet, middle river {np.median(less):+.3f} ({np.percentile(draws, 5):+.3f} to {np.percentile(draws, 95):+.3f} over river areas). MARKS: months {np.percentile(draws, 95) < 0}; winter over summer within 1.3 and two in three within 1.5: "
          f"{np.exp(np.median(np.abs(bias))) <= 1.3 and np.mean(np.abs(bias) <= np.log(1.5)) >= 2 / 3}")


def british():
    """The build wells of England, known: slice 8's comparison with the hold from the map."""
    import rock_water as rw
    from c2_4_water_table import SWING_ROCKS, compare, over_stream, pumped, summary

    data = SimpleNamespace(part="build", file=lambda name: Path("checks/data") / name)
    n = json.loads((two.OUT / "hold_from_ground.json").read_text())
    d, depth, guess, swing, swung = compare(data)
    at, place = ({r["id"]: r for r in csv.DictReader(open(data.file(f)))} for f in ("wells.csv", "wells_place.csv"))
    over = over_stream(d, np.array([float(at[i]["datum"]) for i in d["id"]]))
    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    ok = ~pumped(full) & ~np.isnan(np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]]))
    y = np.array([sum(a * TEXTURES[t][3] for a, t in zip(row, tex, strict=True)) / row.sum() for row, tex in zip(d["area"].astype(float), d["texture"].astype(str), strict=True)])
    row, col = (np.array([int(v) for v in x]) for x in zip(*((1230 - 1 - float(at[i]["y"]) // 1000, float(at[i]["x"]) // 1000) for i in d["id"]), strict=True))
    hold = np.where(d["rock"].astype(str) == "chalk", two.NEVER, 1000 * y * valley(sys.argv[2])[0][row, col])
    s = two.run(np.ascontiguousarray(rw.recharge(d).astype(float)), float(n["slow"]), hold, float(n["quick"]), 24)[0][:, 12:].reshape(d["level"].shape) / 1000 / y[:, None, None]
    got = summary(np.where(np.isnan(d["level"]), np.nan, s))
    rock = d["rock"][ok].astype(str)
    for name, deep, sw in (("engine now", guess[:, 0], swung), ("hold from the map", np.maximum(over - got[0], 0), got[2])):
        right = np.digitize(depth[ok, 0], [1, 3]) == np.digitize(deep[ok], [1, 3])
        by = {k: round(float(np.median(sw[ok][np.isin(rock, v)]) / np.median(swing[ok][np.isin(rock, v)])), 2) for k, v in SWING_ROCKS.items() if np.isin(rock, v).sum() >= 10}
        print(f"  {name:20s}{right.sum()} of {ok.sum()} in the right class, {right.mean():.1%}; swing over measured {by}, mean log miss {np.mean(np.abs(np.log(list(by.values())))):.3f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(4)
    {"set": choose, "rehearse": lambda: rivers("build") if len(sys.argv) > 2 else dutch(new=False)}.get(sys.argv[1], globals().get(sys.argv[1]))()
