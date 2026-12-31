"""A water table that stands up between streams: one column of wold's soil at each Dutch well, over a table with a slow drain to the main water and a quick
one to the ditches (experiments/standing_table.yaml).

uv run python experiments/standing_table.py build    # every rule on the opened wells, numbers set with each square left out in turn
uv run python experiments/standing_table.py settle   # the numbers of the rule taken, and how far it hangs on what was assumed
uv run python experiments/standing_table.py choose   # new wells from maps and dates; writes standing_table_wells.csv
uv run python experiments/standing_table.py test     # the frozen rule on the new wells; `dry` runs the same code on opened ones
uv run python experiments/standing_table.py moves    # less rain, and forest for grass
"""

import csv
import itertools
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dutch_table as dt
import dutch_table_get as get

from wold.engine import water as eq
from wold.engine.params import DAYS, TEXTURES, VALUE
from wold.engine.storage import available_water

STEPS = 20
BETA = VALUE["root_beta"]


@nb.njit(parallel=True)
def columns(pr, pet, white, thaw, catch, demand, cap, cap_top, top_roots, deep, hyd, sy, z, slow, quick, ditch):
    """Months of each column, (wells, months). `z` is the ground, m over the main water. The table (m over that water) loses its height over `slow` days to it, and takes
    water from it when under it; and, when over `ditch` (m), what it stands over it over `quick` days. Over the ground water runs off.
    Returns the month's mean depth, m, and by month mm of drainage to the table less what roots draw from it, to the main water, to ditches, off the top, evaporation; and the books' largest error, mm."""
    n, months = pr.shape
    out, flux, worst = np.empty((n, months)), np.zeros((n, months, 5)), np.zeros(n)
    dtm, days = 1.0 / STEPS, DAYS / STEPS
    for i in nb.prange(n):
        top, sub, snow, level = cap_top[i], cap[i] - cap_top[i], 0.0, min(0.5 * z[i], max(ditch[i], 0.0))
        start = top + sub + 1000 * sy[i] * level
        rain = lost = 0.0
        k, hb, lam = hyd[i]
        for m in range(months):
            total = 0.0
            for _ in range(STEPS):
                p, e0 = pr[i, m] * dtm, pet[i, m] * dtm
                reach = eq.rise_max(z[i] - level - deep[i], k, hb, lam) * days
                top, sub, snow, held, e, _d, rise, drain, _s, _t = eq.detailed(top, sub, snow, p, e0, white[i, m], thaw[i, m], catch, demand, cap[i], cap_top[i], top_roots[i], reach, dtm)
                gain = (drain - rise) / 1000
                # backward in time: sy (new - old) = gain - days (new / slow + max(new - ditch, 0) / quick)
                new = (sy[i] * level + gain) / (sy[i] + days / slow[i])
                fast = 0.0
                if new > ditch[i]:
                    new = (sy[i] * level + gain + days * ditch[i] / quick[i]) / (sy[i] + days / slow[i] + days / quick[i])
                    fast = days * (new - ditch[i]) / quick[i]
                main = days * new / slow[i]
                off = max(new - z[i], 0.0) * sy[i]
                new = min(new, z[i])
                total += z[i] - (level + new) / 2
                level = new
                rain += p
                lost += held + e + 1000 * (main + fast + off)
                for q, v in enumerate((1000 * gain, 1000 * main, 1000 * fast, 1000 * off, held + e)):
                    flux[i, m, q] += v
            out[i, m] = total / STEPS
        worst[i] = abs(start + rain - lost - (top + sub + snow + 1000 * sy[i] * level))
    return out, flux, worst


def spread(v) -> np.ndarray:
    return np.ascontiguousarray(v.reshape(len(v), -1), float)


class Wells:
    """The wells `on` of `d`, with what the column needs. `soil` "wold" holds 150 mm a metre for plants, "measured" what British cores of that texture do (`wold.engine.storage`). `rain` multiplies the rain; `forest` puts closed crowns over the soil, else grass."""

    def __init__(self, d, on, rain: float = 1.0, forest: bool = False, soil: str = "measured"):
        self.d, self.on = d, on
        tas, cover = d["tas"][on], float(forest)
        self.catch, self.demand = VALUE["interception"] * cover, 1.0
        self.weather = spread(rain * d["pr"][on]), spread(d["pet"][on]), spread(eq.snow_share(tas, "month_mean")), spread(np.broadcast_to(eq.thaw(tas, np.full((1, 1, 1), cover)), tas.shape))
        n = int(on.sum())
        self.deep = np.full(n, 1.45)  # m of soil, as wold has on ground this flat
        self.cap, self.cap_top = VALUE["awc_mm_m"] * self.deep, np.full(n, VALUE["awc_mm_m"] * VALUE["top_m"])
        if soil == "measured":
            both = np.array([available_water(t, 1.45) for t in d["own_texture"][on]])
            self.cap_top, self.cap = both[:, 0].copy(), both.sum(1)
        self.top_roots = (1 - BETA ** (100 * VALUE["top_m"])) / (1 - BETA ** (100 * self.deep))
        look = np.array([TEXTURES[t] for t in d["own_texture"][on]])
        self.hyd, self.sy = np.ascontiguousarray(look[:, [2, 0, 1]]), look[:, 3]
        self.z = np.maximum(d["over_main"][on], 0.05)
        # The nearest ditch of any kind, wet or dry, and the height of its edge or foot over the main water
        nearer = np.where(np.nan_to_num(d["dry_m"][on], nan=1e9) < d["any_m"][on], d["over_dry"][on], d["over_any"][on])
        self.under = np.where(np.isfinite(nearer), nearer, d["over_any"][on])  # m from the ground down to it
        self.x_ditch = np.maximum(np.fmin(d["dry_m"][on], d["any_m"][on]), 2.0)
        self.half_ditch = np.maximum(self.x_ditch, 500 / np.maximum(d["dry_km"][on] + d["any_km"][on], 0.25))
        self.x = np.maximum(d["main_m"][on], 5.0)
        self.half = np.maximum(self.x, 500 / np.maximum(d["main_km"][on], 0.25))  # m from water to the divide, from the length of main water in 500 m about

    def run(self, slow, quick=1e9, ditch=1e6, sy=None):
        n = len(self.z)
        full = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), (n,)).copy())  # noqa: E731
        return columns(*self.weather, self.catch, self.demand, self.cap, self.cap_top, self.top_roots, self.deep, self.hyd, full(self.sy if sy is None else sy), self.z, full(slow), full(quick), full(ditch))

    def depth(self, **how) -> np.ndarray:
        out, _, worst = self.run(**how)
        if worst.max() > 1e-7:
            raise ValueError(f"books off by {worst.max():.1e} mm")
        return out.reshape(len(out), dt.N, 12)[:, dt.SEEN]

    def strip(self, t: float) -> np.ndarray:
        """Days: height over flow at the well, `x` m from the water, in ground that carries `t` m2 a day and takes even rain as far as the divide."""
        return np.maximum(self.x * (2 * self.half - self.x) / (2 * t), 1.0)

    def ditches(self, t: float) -> np.ndarray:
        """The same between ditches, wet and dry together."""
        return np.maximum(self.x_ditch * (2 * self.half_ditch - self.x_ditch) / (2 * t), 1.0)


T = (10, 20, 40, 80, 150, 300, 600, 1200, 3000)  # m2 a day
SLOW = (50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)  # days, height over flow
QUICK = (5, 10, 20, 40, 80, 150, 300, 600, 1200)
DEEP = (0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0)  # m under the ground at which ditches start
CUT = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8)  # m from the lowest ground at a ditch's edge down to its water or bed
MIDDLE = 40.0  # m2 a day, some 10 m of sand at 4 m a day: prior
YIELD = (0.05, 0.07, 0.1, 0.14, 0.2, 0.26)


RULES = {
    "one drain, memory and yield": ((SLOW, YIELD), lambda w, c, y: {"slow": c, "sy": y}),
    "ground alone": ((T,), lambda w, t: {"slow": w.strip(t)}),
    "ground and yield": ((T, YIELD), lambda w, t, y: {"slow": w.strip(t), "sy": y}),
    "two drains, set depth": ((SLOW, DEEP), lambda w, c, a: {"slow": c, "quick": 100.0, "ditch": w.z - a}),
    "two drains, mapped ditch": ((SLOW, QUICK), lambda w, c, q: {"slow": c, "quick": q, "ditch": w.z - w.under}),
    "ground carries to both": ((T,), lambda w, t: {"slow": w.strip(t), "quick": w.ditches(t), "ditch": w.z - w.under}),
    "to both, ditches cut deeper": ((T, CUT), lambda w, t, a: {"slow": w.strip(t), "quick": w.ditches(t), "ditch": w.z - w.under - a}),
    "slow, and ground to ditches": ((SLOW, T), lambda w, c, t: {"slow": c, "quick": w.ditches(t), "ditch": w.z - w.under}),
    "slow, ditches cut deeper": ((SLOW, CUT), lambda w, c, a: {"slow": c, "quick": w.ditches(MIDDLE), "ditch": w.z - w.under - a}),
    "ground, ditch at set depth": ((T, DEEP), lambda w, t, a: {"slow": w.strip(t), "quick": 100.0, "ditch": w.z - a}),
    "ground and mapped ditch": ((T, QUICK), lambda w, t, q: {"slow": w.strip(t), "quick": q, "ditch": w.z - w.under}),
}


def off_clay(d) -> np.ndarray:
    return d["ok"] & np.isfinite(d["over_main"]) & ~np.isin(d["soil"], dt.CLAY)


def left_square(square, error: np.ndarray) -> np.ndarray:
    """For each well, which of the tried settings (first axis of `error`) is best on all other squares."""
    pick = np.empty(len(square), int)
    for s in set(square):
        pick[square == s] = np.argmin(error[:, square != s].mean(1))
    return pick


def tried(w: Wells, name: str, seen) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    grids, how = RULES[name]
    values, year, swing = list(itertools.product(*grids)), [], []
    for v in values:
        s = dt.summary(np.where(np.isnan(w.d["seen"][w.on]), np.nan, w.depth(**how(w, *v))))
        year.append(s["year"])
        swing.append(s["swing"])
    year = np.array(year)
    return values, year, np.array(swing), np.abs(year - seen["year"][w.on]).mean(-1)


def line(d, q, seen, key="over_main") -> dict:
    """The line in height over the main water, each square's wells said from the others."""
    out = {"year": np.full((len(q), 12), np.nan), "swing": np.full(len(q), np.nan)}
    e = d | {"over_any": np.nan_to_num(d[key])}
    for s in set(d["square"][q]):
        on = q & (d["square"] == s)
        for k, v in dt.rules(e, on, q & ~on, seen)["height over water, line"].items():
            out[k][on] = v
    return out


def say(name, m, seen, q, square, against, note=""):
    v, e = dt.marks(m, seen, q), np.abs(m["year"] - seen["year"]).mean(1)
    print(f"  {name:28s}{e[q].mean():.3f} ({np.median(e[q]):.2f})  depth {v['depth']:.2f} lean {v['lean']:+.2f}  winter {v['winter']:.2f}  swing {v['swing']:.2f}  peak {v['peak']:.2f}  within 1 {v['within 1']:.2f}  less line "
          + "{:+.3f} ({:+.2f} to {:+.2f})".format(*dt.drawn((e - against)[q], square[q])), note)


def build():
    d, seen = dt.ready()
    q = off_clay(d)
    sq = d["square"]
    arms = {"line": line(d, q, seen), "line, nearest ditch": line(d, q, seen, "over_any"), "wold": dt.made_by(d, q)}
    against = np.abs(arms["line"]["year"] - seen["year"]).mean(1)
    print(f"{q.sum()} opened wells off clay in {len(set(sq[q]))} squares; numbers and lines set with the well's own square left out. Mean (middle) error of the mean year's months, m")
    for name, m in arms.items():
        say(name, m, seen, q, sq, against)
    for soil in ("wold", "measured"):
        w = Wells(d, q, soil=soil)
        print(f" soil water: {soil}")
        for name in RULES:
            values, year, swing, error = tried(w, name, seen)
            pick, at = left_square(sq[q], error), np.arange(q.sum())
            m = {"year": dt.whole(d, q, year[pick, at]), "swing": dt.whole(d, q, swing[pick, at])}
            best = values[int(np.argmin(error.mean(1)))]
            say(name, m, seen, q, sq, against, f"all: {best} {error.mean(1).min():.3f}; picks {sorted({values[p] for p in pick})}")



def rule(w: Wells, slow: float, cut: float, carries: float = MIDDLE) -> dict:
    """The rule taken: a slow drain that never stops, and the ditches' own once the table stands over their water."""
    return {"slow": slow, "quick": w.ditches(carries), "ditch": w.z - w.under - cut}


def settle():
    d, seen = dt.ready()
    q = off_clay(d)
    w = Wells(d, q)
    base = np.abs(line(d, q, seen)["year"] - seen["year"]).mean(1)[q].mean()

    def mark(w=w, slow=800, cut=0.1, carries=MIDDLE, sy=None):
        s = dt.summary(np.where(np.isnan(d["seen"][q]), np.nan, w.depth(**rule(w, slow, cut, carries), sy=sy)))
        return f"{np.abs(s['year'] - seen['year'][q]).mean() - base:+.3f} ({np.median(s['swing']) / np.median(seen['swing'][q]):.2f})"

    print("less the line (m), and swing over measured. Numbers here are set on the wells they are scored on")
    print("slow drain, days, across; ditches cut deeper, m, down")
    grid = (400, 600, 800, 1000, 1300, 1600, 2400)
    print(" " * 6, *(f"{c:>14d}" for c in grid))
    for a in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        print(f"{a:6.2f}", *(f"{mark(slow=c, cut=a):>14s}" for c in grid))
    print("ground carries to ditches, m2 a day:", {t: mark(carries=t) for t in (5, 10, 20, 40, 100, 400)})
    print("yield times:", {k: mark(sy=w.sy * k) for k in (0.5, 0.7, 1.0, 1.3)})
    old = Wells(d, q, soil="wold")
    print("wold's soil water:", mark(w=old))


def choose():
    """From building wells more than 1 km from any opened one: 260 on sand, 100 on peaty ground, 40 on the rest off clay, turn by turn over the squares, two to a 1 km cell at most."""
    wells, opened = get.building(), get.chosen()
    ox, oy = (np.array([float(r[k]) for r in opened]) for k in ("x_rd", "y_rd"))
    where = dict(zip(wells, get.Soil().at([float(r["x_rd"]) for r in wells.values()], [float(r["y_rd"]) for r in wells.values()]), strict=True))
    far = {i for i, r in wells.items() if np.hypot(ox - float(r["x_rd"]), oy - float(r["y_rd"])).min() > 1000}
    records = defaultdict(lambda: defaultdict(list))
    for r in json.loads((get.OUT / "tubes.json").read_text()):
        g = float(wells[r["well"]]["ground_m_nap"])
        if r["well"] in far and g - r["top"] >= 0 and g - r["bottom"] <= 5 and r["first"] and r["last"]:
            records[r["well"]][r["tube"], round(g - r["top"], 2), round(g - r["bottom"], 2)].append((r["first"][:10], r["last"][:10]))
    pool = defaultdict(lambda: defaultdict(list))
    mark = lambda *a: get._hash("standing", *a)  # noqa: E731
    for i in sorted(far, key=mark):
        kind, text, unit = where[i]
        tubes = [k for k, spans in records[i].items() if get._winters(spans) >= 5]
        if kind != "not mapped" and tubes:
            pool[kind if kind in ("sand", "peaty", *dt.CLAY) else "rest"][wells[i]["square"]].append((i, min(tubes, key=lambda k: (k[2], k[0])), kind, text, unit))
    print(len(far), "unread wells over 1 km from any opened;", {k: {s: len(v) for s, v in sorted(by.items())} for k, by in pool.items()})
    taken, cells = [], Counter()
    for kind, many in (("sand", 260), ("peaty", 100), ("rest", 40)):
        n, queue = 0, sorted(pool[kind], key=mark)
        while n < many and queue:
            for s in list(queue):
                at = pool[kind][s]
                cell = lambda i: tuple(int(float(wells[i][k]) // 1000) for k in ("x_rd", "y_rd"))  # noqa: E731
                while at and cells[cell(at[0][0])] >= 2:
                    at.pop(0)
                if not at:
                    queue.remove(s)
                elif n < many:
                    cells[cell(at[0][0])] += 1
                    taken.append(at.pop(0))
                    n += 1
    with open(get.HERE / "standing_table_wells.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["bro_id", "tube", "square", "half", "x_rd", "y_rd", "ground_m_nap", "screen_top_m", "screen_bottom_m", "ground", "texture", "soil"])
        for i, tube, kind, text, unit in sorted(taken):
            r = wells[i]
            out.writerow([i, tube[0], r["square"], "new", r["x_rd"], r["y_rd"], r["ground_m_nap"], tube[1], tube[2], kind, text, unit])
    print(len(taken), Counter(t[2] for t in taken), "squares", len({wells[t[0]]["square"] for t in taken}), Counter(wells[t[0]]["square"] for t in taken))



FROZEN = {"slow": 1000.0, "cut": 0.1}  # days, and m; set on the opened wells


def fresh() -> tuple[dict, dict]:
    get.LIST = "standing_table_wells.csv"
    dt.KEPT = get.OUT / "standing_table_wells"
    return dt.ready()


def test(new=fresh):
    old, old_seen = dt.ready()
    fit = off_clay(old)
    d, seen = new()
    why = dt.left_out(d)
    q, sq = off_clay(d), d["square"]
    print(f"{q.sum()} of {len(q)} wells kept, in {len(set(sq[q]))} squares; left out", {k: int(v.sum()) for k, v in why.items()}, "no water height", int((~np.isfinite(d["over_main"]) | ~np.isfinite(d["over_any"])).sum()))
    print(f"measured, middle: depth {np.median(seen['middle'][q]):.2f}, winter {np.median(seen['winter'][q]):.2f}, swing {np.median(seen['swing'][q]):.2f}; winter within 1 m {np.mean(seen['winter'][q] < 1):.2f}")
    w = Wells(d, q)
    out, _, worst = w.run(**rule(w, **FROZEN))
    s = dt.summary(np.where(np.isnan(d["seen"][q]), np.nan, out.reshape(len(out), dt.N, 12)[:, dt.SEEN]))
    arms = {"standing table": {k: dt.whole(d, q, s[k]) for k in ("year", "swing")}, "wold": dt.made_by(d, q)}
    for name, key, one in (("line", "over_main", False), ("line, nearest ditch", "over_any", False), ("one depth", "over_main", True)):
        x, y = (np.zeros((len(e["ok"]), 1)) if one else np.minimum(np.nan_to_num(e[key]), dt.HIGH)[:, None] for e in (old, d))
        target = np.column_stack([old_seen["year"], old_seen["swing"]])[fit]
        made = np.array([(lambda c: np.maximum(c[0] + c[-1] * y[q, 0] * (not one), 0))(dt.least(np.hstack([np.ones((fit.sum(), 1)), x[fit]])[:, : 1 if one else 2], target[:, k])) for k in range(13)]).T
        arms[name] = {"year": dt.whole(d, q, made[:, :12]), "swing": dt.whole(d, q, made[:, 12])}
    error = {k: np.abs(m["year"] - seen["year"]).mean(1) for k, m in arms.items()}
    for group, g in (("all", q), ("sand", q & (d["soil"] == "sand")), ("peaty", q & (d["soil"] == "peaty")), ("rest", q & ~np.isin(d["soil"], ("sand", "peaty")))):
        if g.sum() < 5:
            continue
        print(f"{group}, {g.sum()} wells in {len(set(sq[g]))} squares: mean (middle) error of the mean year's months, m")
        for name, m in arms.items():
            say(name, m, seen, g, sq, error["line"])
    less = {k: dt.drawn((error["standing table"] - error[k])[q], sq[q]) for k in arms if k != "standing table"}
    print("standing table less each:", {k: "{:+.3f} ({:+.3f} to {:+.3f})".format(*v) for k, v in less.items()}, "books", f"{worst.max():.1e} mm")
    ratio = float(np.median(s["swing"]) / np.median(seen["swing"][q]))
    print("marks: beats wold, range clear", less["wold"][2] < 0, "| beats the line", less["line"][0] < 0, "| swing", round(ratio, 2), 0.7 <= ratio <= 1.4, "| books", worst.max() < 1e-7)


def dry():
    test(dt.ready)


def moves():
    """No measurement stands beside this. The opened wells off clay, 1991 to 2024: rain a fifth less in every month, and closed crowns for grass, with leaves catching wold's share of the rain."""
    d, _ = dt.ready()
    q = off_clay(d)
    first = None
    for name, how in (("as it was", {}), ("rain a fifth less", {"rain": 0.8}), ("forest", {"forest": True}), ("both", {"rain": 0.8, "forest": True})):
        w = Wells(d, q, **how)
        out, flux, _ = w.run(**rule(w, **FROZEN))
        s = dt.summary(out.reshape(len(out), dt.N, 12)[:, dt.SEEN])
        first = first or s
        fell = {k: np.percentile(s[k] - first[k], [10, 50, 90]).round(2).tolist() for k in ("winter", "summer", "swing")}
        print(f"{name:18s} depth winter {np.median(s['winter']):.2f} summer {np.median(s['summer']):.2f} swing {np.median(s['swing']):.2f}; deeper by, 10, 50 and 90 %: {fell}; mm a year to the table, main water, ditches, off the top, evaporation",
              (flux.mean(0).sum(0) / dt.N).round().astype(int).tolist())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(4)
    globals()[sys.argv[1]]()
