"""Water tubes that ran dry, read as `at least this deep`, and the held floodplain scored again on them (dry_tubes.yaml). Building: every set here is spent.

uv run python experiments/dry_tubes.py marks RIPARIAN_ZIP            # each tube: months measured, months dry
uv run python experiments/dry_tubes.py score RIPARIAN_ZIP STORE      # `held_floodplain` on and off at the five floodplains (WOLD_RAW_PATH set)
uv run python experiments/dry_tubes.py others RIPARIAN_ZIP BOXFORD WHIM_ZIP   # the same fault in the other open sets"""

import csv
import io
import re
import sys
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SITES = {"T": "Tarland", "R": "Robberby", "I": "Invercauld", "CR": "Carlisle"}
SUMMER, WINTER = (5, 6, 7, 8, 9), (12, 1, 2)
GAP, HALF = 0.02, 0.5  # an hour is dry within so many metres of the foot; a month or season is `at least` when more than this share of its hours is dry
STILL_DAYS, STILL_M, LOW_M = 14, 0.005, 0.10  # or: daily means move less than STILL_M over STILL_DAYS, no higher than LOW_M over the lowest the tube ever read


@dataclass
class Tube:
    name: str
    own: bool  # has a sensor of its own; else the record is a neighbour's, shifted
    foot: float  # depth of the sensor under the ground, m
    when: np.ndarray  # datetime64[h]
    depth: np.ndarray  # m under the ground, as read
    river: np.ndarray  # depth of the river's surface under the same ground, m

    def dry(self, gap: float = GAP, still: bool = True) -> np.ndarray:
        """Hours at which the water stood at the sensor or under it."""
        out = self.depth > self.foot - gap
        return out | self.still() if still else out

    def still(self) -> np.ndarray:
        day, at = np.unique(self.when.astype("datetime64[D]"), return_inverse=True)
        ok = np.isfinite(self.depth)
        n = np.bincount(at, ok)
        mean = np.where(n >= 18, np.bincount(at, np.where(ok, self.depth, 0)) / np.maximum(n, 1), np.nan)
        flat = np.zeros(len(day), bool)
        for i in range(len(day) - STILL_DAYS + 1):
            w = mean[i : i + STILL_DAYS]
            if np.isfinite(w).all() and np.ptp(w) < STILL_M and w.max() > np.nanmax(self.depth) - LOW_M:
                flat[i : i + STILL_DAYS] = True
        return flat[at] & ok


def middle(depth, dry, share: float = HALF) -> tuple[float, float]:
    """The middle depth as the least and the most it can be: the same number twice where measured, no upper end where too many hours were dry."""
    ok = np.isfinite(depth)
    if not ok.any():
        return np.nan, np.nan
    d = float(np.median(depth[ok]))
    return d, np.inf if dry[ok].mean() > share else d


def together(ends) -> tuple[float, float]:
    """The middle of several tubes, each known as (least, most)."""
    a = np.array([e for e in ends if np.isfinite(e[0])])
    return float(np.median(a[:, 0])), float(np.median(a[:, 1]))


def miss(said: float, ends: tuple[float, float]) -> float:
    """How far a depth lies outside what the tube allows. A dry tube faults only water that is too near the ground."""
    return max(ends[0] - said, said - ends[1], 0.0)


def tubes(path, sites=tuple(SITES)) -> dict[str, list[Tube]]:
    """Hourly depths of the sites named; no other column's values are read."""
    z = zipfile.ZipFile(path)
    name = lambda end: next(n for n in z.namelist() if n.endswith(end))  # noqa: E731
    meta = {r["Header"].strip(): r for r in csv.DictReader(io.StringIO(z.read(name("metadata.csv")).decode("utf-8-sig", "replace"))) if r["Header"]}
    f = csv.reader(io.TextIOWrapper(z.open(name("_data.csv")), "utf-8-sig"))
    head = [x.strip() for x in next(f)]
    site = lambda x: x.split("_")[0].rstrip("0123456789")  # noqa: E731
    use = [i for i, x in enumerate(head) if site(x) in sites and ("WT" in x or "RiverSt" in x)]
    when, rows = [], []
    for r in f:
        a, b, c, h = map(int, re.match(r"(\d+)[/-](\d+)[/-](\d+)\D+(\d+)", r[0] if ":" in r[0] else r[0] + " 0").groups())
        y, m, d = (a, b, c) if a > 1900 else (c, b, a)
        when.append(f"{y:04d}-{m:02d}-{d:02d}T{h:02d}")
        rows.append([float(r[i]) if i < len(r) and re.fullmatch(r"-?\d+(\.\d+)?", r[i].strip()) else np.nan for i in use])
    when, v = np.array(when, "datetime64[h]"), np.array(rows)
    at = {head[i]: v[:, k] for k, i in enumerate(use)}
    out = {}
    for s in sites:
        river = next(x for h, x in at.items() if site(h) == s and "RiverSt" in h)
        cols = {re.match(rf"{s}\d", h)[0]: h for h in at if re.match(rf"{s}\d", h) and "WT" in h}
        ground = {k: float(meta[h]["Height_at_soil_surface"]) for k, h in cols.items()}
        foot = {k: float(meta[h]["Height_of_WT_sensor"] or "nan") for k, h in cols.items()}
        kind = {k: meta[h]["Data_measuring_device"] for k, h in cols.items()}
        got = []
        for k, h in cols.items():
            lent = re.match(r"Pos (\d)", kind[k])
            if np.isnan(foot[k]):  # a neighbour's record moved by one height: its foot moves with it
                foot[k] = foot[s + lent[1]] + float(np.nanmedian(at[h] - at[cols[s + lent[1]]]))
            got.append(Tube(k, not lent, ground[k] - foot[k], when, ground[k] - at[h], ground[k] - river))
        out[SITES.get(s, s)] = got
    return out


def season(t: Tube, months, **rule) -> tuple[float, float]:
    share = rule.pop("share", HALF)
    on = np.isin(t.when.astype("datetime64[M]").astype(int) % 12 + 1, months)
    return middle(t.depth[on], t.dry(**rule)[on], share)


def by_month(t: Tube, share: float = HALF, **rule) -> dict[str, tuple[float, float]]:
    """Each month with 20 days or more of hours, as (least, most)."""
    m, dry, out = t.when.astype("datetime64[M]"), t.dry(**rule), {}
    for k in np.unique(m):
        on = (m == k) & np.isfinite(t.depth)
        if on.sum() >= 480:
            out[str(k)] = middle(t.depth[on], dry[on], share)
    return out


def tell(e) -> str:
    return f"{e[0]:.2f}" if e[1] - e[0] < 0.005 else f"at least {e[0]:.2f}" if np.isinf(e[1]) else f"{e[0]:.2f} to {e[1]:.2f}"


RULES = {"as set": {}, "gap 1 cm": {"gap": 0.01}, "gap 5 cm": {"gap": 0.05}, "gap 10 cm": {"gap": 0.10}, "height only": {"still": False}, "a tenth dry": {"share": 0.1}, "a quarter dry": {"share": 0.25}}


def marks():
    sets = tubes(sys.argv[2])
    print("depth m, middle hour, summer | winter; months measured and dry; hours dry by height, and those only standing still adds; dry hours with the river over the sensor")
    for site, ts in sets.items():
        for t in ts:
            m = by_month(t)
            on = {n: [v for k, v in m.items() if int(k[5:]) in q] for n, q in (("s", SUMMER), ("w", WINTER))}
            count = lambda v: f"{sum(np.isfinite(e[1]) for e in v)}+{sum(np.isinf(e[1]) for e in v)}"  # noqa: E731
            h, ok = t.dry(still=False), np.isfinite(t.depth)
            wet = h & (t.river < t.foot - 0.05)
            print(f"  {site:11s}{t.name:4s}{'own ' if t.own else 'lent'} foot {t.foot:.2f}  {tell(season(t, SUMMER)):13s}| {tell(season(t, WINTER)):13s} months summer {count(on['s'])}, winter {count(on['w'])};"
                  f" dry {h[ok].mean():.0%} and {(t.still() & ~h)[ok].mean():.1%}; river higher {wet.sum() / max(h.sum(), 1):.0%}")
    for which in ("all six", "own sensor only"):
        print(f"\nthe middle of a site's tubes, {which}, by rule, summer | winter")
        for r, kw in RULES.items():
            print(f"  {r:14s}", "  ".join(f"{s} {tell(together([season(t, SUMMER, **kw) for t in ts if t.own or which[0] == 'a']))} | {tell(together([season(t, WINTER, **kw) for t in ts if t.own or which[0] == 'a']))}" for s, ts in sets.items()))


BOXFORD = ((0.18, 0.18), (0.11, 0.11))  # river_soil_water.yaml; middle of 15 tubes in peat
FLAT = {"0.5 m, all year": 0.5, "1 m, all year": 1.0, "10 m, all year": 10.0}


def score():
    from silt_water import SITES as PLACES

    from wold.engine import Engine, Record, Weather
    from wold.engine.core import STEPS
    from wold.engine.site import read
    from wold.sources import Raw
    from wold.sources.records import terraclimate
    from wold.store import fetch

    sets, said, monthly = tubes(sys.argv[2]), {}, {}
    for name, ((x0, y0, x1, y1), high, at, (first, last), _) in PLACES.items():
        f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", sys.argv[3]).fields
        r, c = np.nonzero((high is None) | ((np.abs(f["elevation"] - (high or 0)) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05)))
        p, g = read([sys.argv[3]] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
        w = terraclimate(Raw.default(download=False), *at)
        on = (w["years"] >= first) & (w["years"] <= last)
        rec = Record.of([{k: v[on] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == len(on)}])
        n, h = len(rec.years), p.habitats.index("floodplain")
        weather = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
        for arm, held in (("on", True), ("off", False)):
            for steps in (20, 4):
                e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", bog=False, held_floodplain=held, steps=STEPS | {"detailed": steps})
                out = [e.year(weather.year(y), keep=True) for y in range(n)][-3 if name == "Boxford" else -2 :]
                if np.abs(e.residual()).max() > 1e-7:
                    raise ValueError("the books do not balance")
                d = np.stack([y["months"]["deep"][0, :, h] for y in out])  # years, squares, months
                said[arm, steps, name] = tuple(np.median(np.median(np.moveaxis(d[..., [m - 1 for m in q]], 1, 0).reshape(d.shape[1], -1), 1)) for q in (SUMMER, WINTER))
                said[arm, steps, name, "mean"] = tuple(np.median(d[..., [m - 1 for m in q]].mean((0, 2))) for q in (SUMMER, WINTER))
                monthly[arm, steps, name] = {f"{rec.years[n - len(d) + y]}-{m + 1:02d}": float(np.median(d[y, :, m])) for y in range(len(d)) for m in range(12)}
    for k, v in FLAT.items():
        said |= {(k, 20, s): (v, v) for s in PLACES}

    def seen(site, q, own=False, **rule):
        return BOXFORD[q] if site == "Boxford" else together([season(t, (SUMMER, WINTER)[q], **rule) for t in sets[site] if t.own or not own])

    print("as scored before: seasons' means, a dry tube taken as a depth")
    before = {s: PLACES[s][4] if s not in ("Invercauld", "Carlisle") else {"Invercauld": (0.77, 0.64), "Carlisle": (0.78, 0.37)}[s] for s in PLACES}
    for arm in ("on", "off"):
        a = np.array([[abs(said[arm, 20, s, "mean"][q] - before[s][q]) for q in (0, 1)] for s in PLACES])
        print(f"  {arm:4s}", {s: tuple(np.round(said[arm, 20, s, 'mean'], 2).tolist()) for s in PLACES}, "mean miss", np.round(a.mean(0), 2), f"both {a.mean():.2f}; the two test sites {a[3:].mean():.2f}")
    print("the same figures, a dry tube one-sided:", {arm: f"{np.mean([miss(said[arm, 20, s, 'mean'][q], seen(s, q)) for s in PLACES for q in (0, 1)]):.2f}; the two test sites {np.mean([miss(said[arm, 20, s, 'mean'][q], seen(s, q)) for s in ('Invercauld', 'Carlisle') for q in (0, 1)]):.2f}" for arm in ("on", "off")})
    for q, what in enumerate(("summer", "winter")):
        print(f"\n{what}, one-sided. measured:", {s: tell(seen(s, q)) for s in PLACES})
        for arm, steps in [("on", 20), ("off", 20), ("on", 4), ("off", 4), *((k, 20) for k in FLAT)]:
            a = {s: miss(said[arm, steps, s][q], seen(s, q)) for s in PLACES}
            v = np.array(list(a.values()))
            print(f"  {arm:16s}{steps:3d} steps  says", [round(float(said[arm, steps, s][q]), 2) for s in PLACES], "misses", np.round(v, 2), f"mean {v.mean():.2f}", "each left out", np.round([(v.sum() - x) / 4 for x in v], 2))
        print("  the same by rule, on and off, mean and the count of single sites left out at which `on` is nearer")
        for r, kw in RULES.items():
            for own in (False, True):
                a, b = (np.array([miss(said[arm, 20, s][q], seen(s, q, own, **kw)) for s in PLACES]) for arm in ("on", "off"))
                print(f"    {r:14s}{'own' if own else 'all'}  {a.mean():.2f} {b.mean():.2f}  {int(sum((a.sum() - x) < (b.sum() - y) for x, y in zip(a, b, strict=True)))} of 5")
        print("  tubes with a sensor of their own: measured or dry, and which arm each stands nearer to, by over 0.1 m")
        total = np.zeros(5, int)
        for s, ts in sets.items():
            n = np.zeros(5, int)
            for t in ts:
                if t.own:
                    e = season(t, (SUMMER, WINTER)[q])
                    a, b = (miss(said[arm, 20, s][q], e) for arm in ("on", "off"))
                    n += [np.isfinite(e[1]), np.isinf(e[1]), b - a > 0.1, a - b > 0.1, abs(a - b) <= 0.1]
            total += n
            print(f"    {s:11s} measured {n[0]}, dry {n[1]}; nearer to on {n[2]}, to off {n[3]}, cannot tell {n[4]}")
        print("    all four    measured {}, dry {}; nearer to on {}, to off {}, cannot tell {}".format(*total))
        print("  the same months of 2023 and 2024, measured months only, own sensors: mean miss on and off, m, and months")
        for s, ts in sets.items():
            got = [(monthly["on", 20, s][k], monthly["off", 20, s][k], e[0]) for t in ts if t.own for k, e in by_month(t).items() if np.isfinite(e[1]) and k in monthly["on", 20, s] and int(k[5:]) in (SUMMER, WINTER)[q]]
            if got:
                a = np.array(got)
                print(f"    {s:11s} {np.abs(a[:, 0] - a[:, 2]).mean():.2f} {np.abs(a[:, 1] - a[:, 2]).mean():.2f}  {len(a)}; lean {np.mean(a[:, 0] - a[:, 2]):+.2f} {np.mean(a[:, 1] - a[:, 2]):+.2f} (over 0 is too deep)")
            else:
                print(f"    {s:11s} no month measured")


def others():
    """Readings at the bottom of the hole in the other sets that are open and on disk. Where no foot is printed, the lowest the tube ever read stands in for it."""
    for site, ts in tubes(sys.argv[2], ("AR", "DF")).items():
        for t in ts:
            if t.own:
                print(f"  {'Allt Roy' if site == 'AR' else 'Dun Fell':9s}{t.name} foot {t.foot:.2f}, summer {tell(season(t, SUMMER))}, winter {tell(season(t, WINTER))}, hours dry {t.dry()[np.isfinite(t.depth)].mean():.0%}")
    where = Path(sys.argv[3])
    ground = {r["id"].lower(): float(r["Ground level"]) for r in csv.DictReader((where / "Piezometer_Datums_Ground_Levels.csv").open(encoding="utf-8-sig"))}
    for what in ("Peat", "Gravel"):
        with (where / f"{what}_Piezometer_Logged_Heads.csv").open(encoding="utf-8-sig") as f:
            head = [x.strip().lower() for x in next(f).split(",")]
            rows = [r for r in csv.reader(f) if r and r[0]]
        when, at = np.unique(np.array([f"{r[0][6:10]}-{r[0][3:5]}-{r[0][:2]}T{r[0][11:13]}" for r in rows], "datetime64[h]"), return_inverse=True)
        for k, name in enumerate(head[1:], 1):
            v = np.array([float(r[k]) if k < len(r) and r[k] else np.nan for r in rows])
            ok = np.isfinite(v)
            with np.errstate(invalid="ignore"):
                v = np.bincount(at, np.where(ok, v, 0)) / np.where((n := np.bincount(at, ok)) > 0, n, np.nan)
            if name in ground and np.isfinite(v).sum() > 1000:
                d = ground[name] - v
                t = Tube(name, True, float(np.nanmax(d)), when, d, d)
                print(f"  Boxford {what.lower():7s}{name:4s} deepest {t.foot:.2f}, summer {tell(season(t, SUMMER))}, winter {tell(season(t, WINTER))}, hours within 2 cm of the deepest {t.dry(still=False)[np.isfinite(d)].mean():.1%}, standing still {t.still().sum() / np.isfinite(d).sum():.1%}")
    z = zipfile.ZipFile(sys.argv[4])
    with z.open(next(n for n in z.namelist() if n.endswith("whim_met_2002_2023.csv"))) as f:
        rows = csv.reader(io.TextIOWrapper(f, "latin-1"))
        i = next(rows).index("WTD_(cm)")
        v = np.array([float(r[i]) for r in rows if re.fullmatch(r"-?\d+(\.\d+)?", r[i].strip())]) / 100
    print(f"  Whim: {len(v)} readings, deepest {np.nanmax(v):.2f} m, within 2 cm of it {np.mean(v > np.nanmax(v) - 0.02):.3%}")
    data = Path(__file__).parents[1] / "checks/data"
    part = {r["id"]: r for r in csv.DictReader((data / "wells.csv").open())}
    d = np.load(data / "wells.npz")
    if any(part[i]["part"] == "sealed" for i in d["id"]):
        raise ValueError("sealed wells in the file")
    level = d["level"].reshape(len(d["id"]), -1).astype(float)
    n, low = np.isfinite(level).sum(1), np.nanmin(level, 1)
    at = (level < low[:, None] + 0.02).sum(1)
    flat = at / n > 0.1
    deep = np.array([float(part[i]["datum"]) for i in d["id"]]) - np.nanmean(level[:, [k for k in range(level.shape[1]) if k % 12 in (5, 6, 7, 8)]], 1)
    kind = np.digitize(deep, (1, 3))
    print(f"  boreholes of check 2.4: {len(n)}; over a tenth of months within 2 cm of the lowest: {flat.sum()}; of them by summer class (under 1 m, 1 to 3, deeper): {np.bincount(kind[flat], minlength=3)}, of all {np.bincount(kind, minlength=3)}")
    for i in np.nonzero(flat)[0][np.argsort(-(at / n)[flat])][:12]:
        print(f"    {part[d['id'][i]]['name'][:28]:30s}{part[d['id'][i]]['part']:6s} {n[i]} months, {at[i]} at the lowest, summer depth {deep[i]:.2f} m, whole swing {np.nanmax(level[i]) - low[i]:.2f} m, borehole {part[d['id'][i]]['deep'] or 'not given'}")
    from hinxworth import HOLE, HOLE_M

    print(f"  Hinxworth: deepest reading {max(HOLE) * 0.0254:.2f} m in a hole of {HOLE_M} m")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(Path(__file__).parent))
    {"marks": marks, "score": score, "others": others}[sys.argv[1]]()
