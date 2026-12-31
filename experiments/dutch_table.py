"""wold's water table on shallow Dutch wells, beside simple rules (experiments/dutch_table.yaml).

uv run python experiments/dutch_table.py months   # weather and levels to months, no model
uv run python experiments/dutch_table.py look     # what the records look like and what each rule leaves out, no model
uv run python experiments/dutch_table.py score    # wold as it stands, and simple rules set on the fit half
uv run python experiments/dutch_table.py change   # one thing changed at a time, set on the fit half
uv run python experiments/dutch_table.py doubts   # written after the result: what it hangs on
uv run python experiments/dutch_table.py borrow   # written after the result: what in the height rule does the work
"""

import csv
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dutch_table_get import KEPT, OUT, YEARS, chosen
from pyproj import Transformer

from wold.engine import Engine, Places
from wold.engine.params import RIVER_LAID
from wold.habitat import CLASSES
from wold.sources.climate import thornthwaite

FIRST = 1988  # three years for the model to settle
N = YEARS[1] - FIRST + 1
SUMMER, WINTER = [5, 6, 7, 8], [11, 0, 1, 2]  # as check 2.4
SEEN = slice(YEARS[0] - FIRST, None)


def weather(x, y) -> dict[str, np.ndarray]:
    """Months at each well, (wells, years, 12): warmth and Makkink evaporation of the nearest station with 25 days or more, rain of the nearest three by distance squared."""
    place, day = {}, defaultdict(lambda: np.full((N, 12, 3, 2), 0.0))
    for path in sorted(OUT.glob("knmi_main_*.csv")):
        for line in open(path):
            if m := re.match(r"# (\d{3})\s+([\d.]+)\s+([\d.]+)\s+", line):
                place[int(m[1])] = float(m[2]), float(m[3])
            elif not line.startswith("#") and line.strip():
                f = [v.strip() for v in line.split(",")]
                a = day[int(f[0])][int(f[1][:4]) - FIRST, int(f[1][4:6]) - 1]
                for k, v in enumerate(f[2:5]):
                    if v:
                        a[k] += max(float(v), 0.0) if k else float(v), 1
    ids = [s for s in day if s in place]
    a = np.stack([day[s] for s in ids])
    mean = np.where(a[..., 1] >= 25, a[..., 0] / np.maximum(a[..., 1], 1), np.nan) / 10
    long = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    sx, sy = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True).transform(*np.array([place[s] for s in ids]).T)
    far = np.hypot(np.asarray(x)[:, None] - sx, np.asarray(y)[:, None] - sy) / 1000
    out = {}
    for k, (name, many) in enumerate((("tas", 1), ("pr", 3), ("ev", 1))):
        v = mean[..., k]
        w = np.where(np.isfinite(v)[None], 1 / np.maximum(far, 1)[..., None, None] ** 2, 0.0)
        rank = np.argsort(np.argsort(-w, 1, kind="stable"), 1)
        w = np.where(rank < many, w, 0.0)
        out[name] = (w * np.nan_to_num(v)[None]).sum(1) / w.sum(1) * (long if k else 1)
    out["far"] = np.sort(far, 1)[:, 0]
    return out


def records() -> tuple[np.ndarray, np.ndarray, Counter]:
    """Monthly mean level of each well's tube, m over NAP, (wells, years, 12), of each day's mean; days read in each month; and what the files call their readings."""
    rows = chosen()
    level, days, words = np.full((len(rows), N, 12), np.nan), np.zeros((len(rows), N, 12), int), Counter()
    for i, r in enumerate(rows):
        by = defaultdict(list)
        for path in sorted((OUT / "levels").glob(f"{r['bro_id']}_{r['tube']}_*.csv")):
            for f in csv.reader(open(path)):
                if len(f) < 2 or not re.match(r"\d{4}-\d\d-\d\d", f[0]) or not f[1]:
                    continue
                words[path.stem.split("_")[-1], f[2] if len(f) > 2 else ""] += 1
                if FIRST <= int(f[0][:4]) <= YEARS[1] and not (len(f) > 2 and f[2] in ("afgekeurd",)):
                    by[f[0][:10]].append(float(f[1]))
        month = defaultdict(list)
        for d, v in by.items():
            month[int(d[:4]) - FIRST, int(d[5:7]) - 1].append(np.mean(v))
        for (y, m), v in month.items():
            level[i, y, m], days[i, y, m] = np.mean(v), len(v)
    return level, days, words


def months():
    rows = chosen()
    x, y = (np.array([float(r[k]) for r in rows]) for k in ("x_rd", "y_rd"))
    w = weather(x, y)
    print("weather, yearly means over wells:", {k: np.round(w[k].mean((0, 1)).sum() / (12 if k == "tas" else 1), 1) for k in ("tas", "pr", "ev")}, "gaps", {k: int(np.isnan(w[k]).sum()) for k in ("tas", "pr", "ev")}, "station km", np.percentile(w["far"], [50, 90]).round())
    level, days, words = records()
    print(words)
    np.savez(KEPT / "months.npz", id=np.array([r["bro_id"] for r in rows]), level=level, days=days, **w)


def load() -> dict:
    rows = chosen()
    d = {k: v for name in ("months", "ground") for k, v in np.load(KEPT / f"{name}.npz").items()}
    banks = np.load(KEPT / "banks.npz")
    for k, kind in (("x_rd", float), ("y_rd", float), ("ground_m_nap", float), ("screen_top_m", float), ("screen_bottom_m", float), ("half", str), ("square", str)):
        d[k] = np.array([kind(r[k]) for r in rows])
    d["soil"] = np.array([r["ground"] for r in rows])
    d["own_texture"] = np.array([r["texture"] for r in rows])
    d["lidar"] = banks["well"]
    for k in ("any", "main", "dry"):
        d[f"over_{k}"] = np.maximum(d["ground_m_nap"] - banks[k], 0.0)
    lat = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True).transform(d["x_rd"], d["y_rd"])[1]
    ev = d["ev"]
    d["pet"] = thornthwaite(d["tas"].mean(1), lat)[:, None] * ev / ev.mean(1, keepdims=True)  # wold's own evaporation, with the years' departures as measured
    full = (~np.isnan(d["level"][:, SEEN])).sum(-1, keepdims=True) >= 8
    d["seen"] = d["ground_m_nap"][:, None, None] - np.where(full, d["level"][:, SEEN], np.nan)  # depth, m
    return d


def summary(depth: np.ndarray) -> dict[str, np.ndarray]:
    """Of monthly depths (wells, years, 12): the mean year's middle, summer and winter depth, its month of highest water, and the middle yearly swing."""
    year = np.nanmean(depth, 1)
    return {"year": year, "middle": year.mean(1), "summer": year[:, SUMMER].mean(1), "winter": year[:, WINTER].mean(1),
            "peak": np.argmin(np.where(np.isnan(year), np.inf, year), 1), "swing": np.nanmedian(np.nanmax(depth, -1) - np.nanmin(depth, -1), 1)}


def _late(d) -> tuple[np.ndarray, np.ndarray]:
    """Check 2.4's two signs of a pumped well: highest in July to November; or a trend over the record of more than twice the yearly swing."""
    s, each = summary(d["seen"]), np.nanmean(d["seen"], -1)
    t = np.arange(each.shape[1])
    drift = np.array([abs(np.polyfit(t[~np.isnan(v)], v[~np.isnan(v)], 1)[0]) * np.ptp(t[~np.isnan(v)]) if (~np.isnan(v)).sum() > 2 else np.nan for v in each])
    return np.isin(s["peak"], [6, 7, 8, 9, 10]), drift > 2 * s["swing"]


def left_out(d) -> dict[str, np.ndarray]:
    """Why a well is left out. Set from the records and maps, before wold was run."""
    seen, s = d["seen"], summary(d["seen"])
    level = d["ground_m_nap"][:, None, None] - seen
    late, drift = _late(d)
    stuck = np.nanmean(np.where(np.isnan(seen), np.nan, level <= (d["ground_m_nap"] - d["screen_bottom_m"])[:, None, None] + 0.1), (1, 2))
    return {
        "short record": (np.isfinite(seen).any(-1).sum(1) < 5) | ~np.isfinite(s["year"]).all(1),
        "ground height in doubt": ~(np.abs(d["ground_m_nap"] - d["lidar"]) <= 0.5),
        "dry tube": stuck > 0.05,
        "highest in July to November": late,
        "drift": drift,
        "still water": s["swing"] < 0.1,
        "over the ground": s["winter"] < -0.25,
    }


def look():
    d = load()
    why = left_out(d)
    s, bad = summary(d["seen"]), np.any(list(why.values()), 0)
    print("wells", len(bad), "kept", (~bad).sum(), {k: int(v.sum()) for k, v in why.items()})
    print("alone", {k: int((v & (np.sum(list(why.values()), 0) == 1)).sum()) for k, v in why.items()})
    q5 = lambda v: np.nanpercentile(v, [5, 25, 50, 75, 95]).round(2).tolist() if len(v) else []  # noqa: E731
    print("years", q5(np.isfinite(d["seen"]).any(-1).sum(1)), "days read a month", q5(d["days"][d["days"] > 0]))
    for h in ("fit", "check"):
        for g in sorted(set(d["soil"])):
            q = (d["half"] == h) & (d["soil"] == g) & ~bad
            print(f"{h:5s} {g:18s} {q.sum():3d} of {((d['half'] == h) & (d['soil'] == g)).sum():3d}  squares {len(set(d['square'][q])):2d}", end="  ")
            print("summer", q5(s["summer"][q]), "winter", q5(s["winter"][q]), "swing", q5(s["swing"][q]), "screen top", q5(d["screen_top_m"][q]))


def places(d, on) -> Places:
    """wold's 1 km cells under the wells `on`, open water left out, as `engine.site.read` makes them from a British store."""
    names = [c["name"] for c in CLASSES]
    area = np.where([c["treeless"] for c in CLASSES], 0.0, d["site_fraction"][on]).astype(float)
    area /= area.sum(1, keepdims=True)
    river = np.isin(names, ("riverbank", "floodplain"))
    texture = np.where(river, RIVER_LAID, d["texture"][on][:, None]).astype(object)
    peat = d["peat"][on] > 0.5
    bog = peat & (d["pr"][on].mean(1).sum(-1) > d["pet"][on].mean(1).sum(-1))
    return Places([str(i) for i in d["id"][on]], names, area, d["soil_depth"][on].astype(float), d["height_over_stream"][on].astype(float),
                  np.tile([float(c["wetness"] or 0) for c in CLASSES], (on.sum(), 1)), texture, bog=bog, fen=peat & ~bog, to_channel=np.maximum(d["to_channel"][on], 25.0))


def own(d, on) -> np.ndarray:
    """The well over the stream wold's square drains to, as `c2_4_water_table.over_stream`."""
    p = places(d, on)
    return np.maximum(d["ground_m_nap"][on] - (d["cell_z"][on] - (p.area * p.height).sum(1)), 0.0)


def wold(d, on, over=None, shape="flat", memory=None, yields=None, floor=False) -> dict:
    """wold's depth to the table at the wells `on`, (wells, years, 12), in the months that were measured. `over` is the wells' height over the stream, wold's own if not given;
    `memory` (days) and `yields` stand in for the engine's, by well or one for all; `floor` takes the water that the well's own habitat holds where that is nearer the surface."""
    p, over = places(d, on), own(d, on) if over is None else over
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", table_shape=shape)
    if memory is not None:
        e._recession = np.broadcast_to(np.asarray(memory, float), e._recession.shape).copy()
    if yields is not None:
        e._yield = np.broadcast_to(np.asarray(yields, float), e._yield.shape).copy()
        e._top = 1000 * e._yield * (p.area * p.height).sum(-1)
    years = [e.year({k: d[k][on][None, :, y] for k in ("tas", "pr", "pet")}, keep=True) for y in range(N)][SEEN]
    level = e.table_level(over, np.stack([y["months"]["table"][0] for y in years], 1))
    depth = np.maximum(over[:, None, None] - level, 0.0)
    if floor:
        held = np.stack([y["water_depth"][0][np.arange(on.sum()), d["kind"][on]] for y in years], 1)
        based = e._base[np.arange(on.sum()), d["kind"][on]] > 0
        depth = np.where(based[:, None, None] & np.isfinite(held), np.minimum(held, depth), depth)
    return {"depth": np.where(np.isnan(d["seen"][on]), np.nan, depth), "residual": float(np.abs(e.residual()).max()), "yield": e._yield, "level": level}


CLAY = ("boulder clay", "other old clay")
GROUPS = {"sand": ["sand"], "boulder clay": ["boulder clay"], "peaty": ["peaty"], "other old clay": ["other old clay"]}


def least(x, y) -> np.ndarray:
    """Weights of the straight line with the least mean absolute error."""
    from scipy.optimize import linprog

    n, k = x.shape
    r = linprog(np.r_[np.zeros(k), np.ones(2 * n)], A_eq=np.hstack([x, np.eye(n), -np.eye(n)]), b_eq=y, bounds=[(None, None)] * k + [(0, None)] * (2 * n), method="highs")
    return r.x[:k]


def simple(d, ok, seen) -> dict[str, dict]:
    """`rules` for the wells `ok`, set on the fit half, each clay by itself."""
    out = defaultdict(lambda: {"year": np.full((len(ok), 12), np.nan), "swing": np.full(len(ok), np.nan)})
    for q in (~np.isin(d["soil"], CLAY), *(d["soil"] == c for c in CLAY)):
        for name, m in rules(d, ok & q, ok & q & (d["half"] == "fit"), seen).items():
            for k, v in m.items():
                out[name][k][ok & q] = v
    return dict(out)


def rules(d, on, fit, seen) -> dict[str, dict]:
    """The simple rules, each set on the wells `fit` and said for the wells `on`: the twelve months of the mean year, and the swing."""
    out = {}
    group = np.array([g if g in GROUPS else "rest" for g in d["soil"]])
    kinds = sorted(set(group[on]) | set(group[fit]))
    dummies = lambda q: np.stack([group[q] == k for k in kinds], 1).astype(float)  # noqa: E731
    height = lambda q: np.minimum(d["over_any"][q], HIGH)[:, None]  # noqa: E731
    one = lambda q: np.ones((q.sum(), 1))  # noqa: E731
    forms = {"one depth": one, "ground": dummies, "height over water, line": lambda q: np.hstack([one(q), height(q)]), "height and ground": lambda q: np.hstack([dummies(q), height(q)])}
    target = np.column_stack([seen["year"], seen["swing"]])
    for name, x in forms.items():
        ok = np.isfinite(x(fit)).all(1)
        w = np.stack([least(x(fit)[ok], target[fit][ok, k]) for k in range(13)], 1)
        made = np.maximum(x(on) @ w, 0)
        out[name] = {"year": made[:, :12], "swing": made[:, 12]}
    out["height over water"] = {"year": np.repeat(d["over_any"][on][:, None], 12, 1), "swing": np.zeros(on.sum())}
    return out


HIGH = 5.0  # m over the water beyond which a line in height stays level


def marks(made: dict, seen: dict, q) -> dict[str, float]:
    """Over the wells `q`: middle and mean error of the middle depth, its lean, error of winter and of the mean year's months, swing over the swing measured, months out in the peak, and share right on winter water within 0.5 and 1 m."""
    year = made["year"][q]
    win, middle = year[:, WINTER].mean(1), year.mean(1)
    peak = np.argmin(year, 1)
    out = {"n": int(q.sum()), "depth": np.median(np.abs(middle - seen["middle"][q])), "depth mean": np.mean(np.abs(middle - seen["middle"][q])), "lean": np.median(middle - seen["middle"][q]),
           "winter": np.median(np.abs(win - seen["winter"][q])), "months": np.mean(np.abs(year - seen["year"][q])), "swing": np.median(made["swing"][q]) / np.median(seen["swing"][q]),
           "swing error": np.median(np.abs(made["swing"][q] - seen["swing"][q])),
           "peak": np.mean(np.abs((peak - seen["peak"][q] + 6) % 12 - 6) <= 1) if (np.ptp(year, 1) > 0).any() else np.nan}
    for m in (0.5, 1.0):
        out[f"within {m:g}"] = np.mean((win < m) == (seen["winter"][q] < m))
    return out


def table(arms: dict[str, dict], seen, d, parts=("check",)):
    keys = ["depth", "depth mean", "lean", "winter", "months", "swing", "swing error", "peak", "within 0.5", "within 1"]
    for h in parts:
        for g, soils in ({"all but clay": ["sand", "peaty", "river or sea clay", "loam and loess", "other"]} | GROUPS).items():
            q = d["ok"] & (d["half"] == h) & np.isin(d["soil"], soils)
            if q.sum() < 5:
                continue
            print(f"\n{h}, {g}: {q.sum()} wells in {len(set(d['square'][q]))} squares; measured depth {np.median(seen['middle'][q]):.2f}, winter {np.median(seen['winter'][q]):.2f}, swing {np.median(seen['swing'][q]):.2f}, "
                  f"winter within 0.5 m {np.mean(seen['winter'][q] < 0.5):.2f}, 1 m {np.mean(seen['winter'][q] < 1):.2f}")
            print(" " * 34 + "  ".join(f"{k:>11s}" for k in keys))
            for name, made in arms.items():
                m = marks(made, seen, q)
                print(f"  {name:32s}" + "  ".join(f"{m[k]:11.2f}" for k in keys))


def whole(d, ok, values: np.ndarray) -> np.ndarray:
    out = np.full((len(ok), *values.shape[1:]), np.nan)
    out[ok] = values
    return out


def made_by(d, ok, **how) -> dict:
    s = summary(wold(d, ok, **how)["depth"])
    return {k: whole(d, ok, s[k]) for k in ("year", "swing")}


def ready() -> tuple[dict, dict]:
    d = load()
    d["ok"] = ~np.any(list(left_out(d).values()), 0) & np.isfinite(d["over_any"])
    return d, summary(d["seen"])


def score():
    d, seen = ready()
    arms = {"wold": made_by(d, d["ok"]), "wold, held water too": made_by(d, d["ok"], floor=True)} | simple(d, d["ok"], seen)
    table(arms, seen, d, ("fit", "check"))


MEMORIES = (10, 20, 45, 90, 180, 365, 730, 1460)  # days
YIELDS = (0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3)
SPACED = (0.1, 0.3, 1, 3, 10, 30, 100)  # days, over yield times the square of the ditches' spacing in hundreds of metres


def spacing(d, on) -> np.ndarray:
    """Hundreds of metres between ditches with water, from their length in 500 m about the well; at most 2 km."""
    return np.minimum(10 / np.maximum(d["any_km"][on], 0.5), 20)


def changes(d, on) -> dict[str, dict]:
    """One change each to wold's table, by name: what it hands to `wold`, for every value tried."""
    p = places(d, on)
    y = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")._yield
    return {
        "memory": {v: {"memory": v} for v in MEMORIES},
        "yield": {v: {"yields": v} for v in YIELDS},
        "sloped": {"": {"shape": "sloped"}},
        "from the nearest ditch": {"": {"over": d["over_any"][on]}},
        "memory by ditch spacing": {v: {"memory": np.clip(v * y * spacing(d, on) ** 2, 1, 3650)} for v in SPACED},
    }


def change():
    """Each value on the fit half; the best there, by the error of the mean year's months, on the check half. Sand and its like are set apart from each clay."""
    d, seen = ready()
    ok = d["ok"]
    made = {(name, v): made_by(d, ok, **how) for name, tried in changes(d, ok).items() for v, how in tried.items()}
    fit = ok & (d["half"] == "fit")
    best = defaultdict(lambda: {"year": np.full((len(ok), 12), np.nan), "swing": np.full(len(ok), np.nan)})
    for group, q in (("all but clay", ~np.isin(d["soil"], CLAY)), *((c, d["soil"] == c) for c in CLAY)):
        print(f"\n{group}, fit half, {(fit & q).sum()} wells: error of the mean year's months (m), swing over measured")
        for name in dict.fromkeys(k[0] for k in made):
            tried = {v: marks(m, seen, fit & q) for (n, v), m in made.items() if n == name}
            print(f"  {name:26s}", "  ".join(f"{v}: {m['months']:.3f} ({m['swing']:.2f})" for v, m in tried.items()))
            pick = min(tried, key=lambda v: tried[v]["months"])
            for k in ("year", "swing"):
                best[name][k][q] = made[name, pick][k][q]
    arms = {"wold": made_by(d, ok), **best}
    arms |= simple(d, ok, seen)
    table(arms, seen, d)
    print("\nerror of the mean year's months less wold's, check half: mean and 90 % range over whole squares drawn again")
    error = {k: np.abs(m["year"] - seen["year"]).mean(1) for k, m in arms.items()}
    for group, q in (("all but clay", ~np.isin(d["soil"], CLAY)), ("boulder clay", d["soil"] == "boulder clay")):
        q = q & ok & (d["half"] == "check")
        for k in arms:
            if k != "wold":
                print(f"  {group:14s} {k:32s} {'{:+.2f} ({:+.2f} to {:+.2f})'.format(*drawn(error[k][q] - error['wold'][q], d['square'][q]))}")


def drawn(diff: np.ndarray, square: np.ndarray, many: int = 4000) -> tuple[float, float, float]:
    names, at = np.unique(square, return_inverse=True)
    total, n = np.bincount(at, diff), np.bincount(at)
    pick = np.random.default_rng(0).integers(0, len(names), (many, len(names)))
    v = total[pick].sum(1) / n[pick].sum(1)
    return float(diff.mean()), *(float(x) for x in np.quantile(v, (0.05, 0.95)))


def doubts():
    """Written after the scores were seen. The height rule against wold and each change with its value from the fit half, over other choices of wells and of water."""
    d, seen = ready()
    ok, fit, check = d["ok"], d["half"] == "fit", d["half"] == "check"
    dry = ~np.any([v for k, v in left_out(d).items() if k != "dry tube"], 0) & np.isfinite(d["over_any"])
    late = ~np.any([v for k, v in left_out(d).items() if k not in ("highest in July to November", "drift")], 0) & np.isfinite(d["over_any"])
    n = len(ok)

    def errors(on, groups, over="over_any") -> dict[str, np.ndarray]:
        e = d | {"over_any": d[over]}
        out = {"wold": made_by(e, on), "from the ditch": made_by(e, on, over=e["over_any"][on])}
        out["yield"] = {"year": np.full((n, 12), np.nan)}
        for q, v in ((~np.isin(d["soil"], CLAY), 0.03), (d["soil"] == "boulder clay", 0.02), (d["soil"] == "other old clay", 0.08)):
            if (on & q).any():
                out["yield"]["year"][on & q] = made_by(e, on & q, yields=v)["year"][on & q]
        out["line"] = {"year": np.full((n, 12), np.nan)}
        for q in groups:
            out["line"]["year"][on & q] = rules(e, on & q, on & q & fit, seen)["height over water, line"]["year"]
        return {k: np.abs(m["year"] - seen["year"]).mean(1) for k, m in out.items()}

    sand, till, old = ~np.isin(d["soil"], CLAY), d["soil"] == "boulder clay", d["soil"] == "other old clay"
    apart = (sand, till, old)
    base = errors(ok, apart)
    sets = {"as scored": (base, ok), "dry tubes kept": (errors(dry, apart), dry), "late and drifting wells kept": (errors(late, apart), late)}
    water = ok & np.isfinite(d["over_main"])
    sets["water 3 m or wider, or main"] = (errors(water, apart, "over_main"), water)
    sets["well under 3 m over its ditch"] = (base, ok & (d["over_any"] < 3))
    sets["ditch within 100 m"] = (base, ok & (d["any_m"] < 100))
    sets["screen starts within 1.2 m"] = (base, ok & (d["screen_top_m"] <= 1.2))
    sets["screen starts deeper"] = (base, ok & (d["screen_top_m"] > 1.2))
    print("check half: mean (middle) error of the mean year's months, m; then the line less wold, less wold from the ditch and less the yield, with 90 % ranges over squares")
    for name, (e, on) in sets.items():
        for group, q in (("all but clay", sand), ("boulder clay", till)):
            q = q & on & check
            if q.sum() < 5:
                print(f"{name:32s}{group:14s}{q.sum():4d} wells: too few")
                continue
            print(f"{name:32s}{group:14s}{q.sum():4d}", "  ".join(f"{k} {e[k][q].mean():.2f} ({np.median(e[k][q]):.2f})" for k in e), " | ",
                  "  ".join("{:+.2f} ({:+.2f} to {:+.2f})".format(*drawn(e["line"][q] - e[k][q], d["square"][q])) for k in ("wold", "from the ditch", "yield")))
    print("\nby check square, all but clay: wells, wold, from the ditch, line")
    for sq in sorted(set(d["square"][ok & check & sand])):
        q = ok & check & sand & (d["square"] == sq)
        print(" ", sq, q.sum(), *(f"{base[k][q].mean():.2f}" for k in ("wold", "from the ditch", "line")))
    print("\nlines set on the fit half: depth = a + b times height over the ditch, by month from January")
    for name, q in (("all but clay", sand), ("sand", d["soil"] == "sand"), ("boulder clay", till), ("other old clay", old)):
        q = q & ok & fit
        w = np.stack([least(np.column_stack([np.ones(q.sum()), np.minimum(d["over_any"][q], HIGH)]), seen["year"][q, m]) for m in range(12)])
        print(f"  {name:14s} a", w[:, 0].round(2), "b", w[:, 1].round(2))
    q = ok & check & sand
    print("\nheight over water, check, all but clay: 5 to 95 %", np.percentile(d["over_any"][q], [5, 25, 50, 75, 95]).round(2), " wold's own", np.percentile(whole(d, ok, own(d, ok))[q], [5, 25, 50, 75, 95]).round(2))
    from scipy.stats import spearmanr

    print("rank order with measured depth: over the ditch {:.2f}, over water 3 m or wider {:.2f}, over wold's stream {:.2f}".format(
        *(spearmanr(v[q], seen["middle"][q], nan_policy="omit")[0] for v in (d["over_any"], d["over_main"], whole(d, ok, own(d, ok))))))


def borrow():
    """Written after the scores were seen, so a lead and no test. Is it the ditch that makes the height rule good, or its line? And can wold's sloped table make that line with a longer memory?"""
    d, seen = ready()
    ok = d["ok"] & np.isfinite(d["over_main"])
    mine = whole(d, ok, own(d, ok))
    over = {"nearest water": d["over_any"], "water 3 m or wider": d["over_main"], "wold's stream": mine}
    fit, check = ok & (d["half"] == "fit"), ok & (d["half"] == "check")
    for name, g in (("all but clay", ~np.isin(d["soil"], CLAY)), ("boulder clay", d["soil"] == "boulder clay")):
        q, f, c = ok & g, fit & g, check & g
        arms = {"wold": made_by(d, q)}
        for k, h in over.items():
            m = rules(d | {"over_any": np.nan_to_num(h)}, q, f, seen)["height over water, line"]
            arms[f"line, {k}"] = {a: whole(d, q, v) for a, v in m.items()}
        for k, h in over.items():
            for shape in ("flat", "sloped"):
                tried = {(t, y): made_by(d, q, over=h[q], shape=shape, memory=t, yields=y) for t in (45, 180, 730) for y in (0.05, 0.1, 0.2)}
                best = min(tried, key=lambda v: marks(tried[v], seen, f)["months"])
                arms[f"{shape}, {k}, {best[0]} d, {best[1]}"] = tried[best]
        print(f"\n{name}, check half, {c.sum()} wells: error of the mean year's months, mean (middle); winter; swing over measured; winter within 1 m right; less wold")
        error = {k: np.abs(m["year"] - seen["year"]).mean(1) for k, m in arms.items()}
        for k, m in arms.items():
            v = marks(m, seen, c)
            print(f"  {k:44s}{error[k][c].mean():.2f} ({np.median(error[k][c]):.2f})  {v['winter']:.2f}  {v['swing']:.2f}  {v['within 1']:.2f}  " + "{:+.2f} ({:+.2f} to {:+.2f})".format(*drawn(error[k][c] - error["wold"][c], d["square"][c])))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]]()
