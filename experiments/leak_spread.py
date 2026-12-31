"""Ground named tight as a mixture of leaks, spread as conductivity was measured, with one learnt length that water runs sideways (leak_spread.yaml). Building data only.

WOLD_RAW_PATH set, NUMBA_NUM_THREADS=1. PATHS = WELLS STORE UNITS LINES as wet_days.py, SIDE the learnt length in m, or `stream`. Nothing printed is a single place's value
uv run python experiments/leak_spread.py spread                                     the shares by kind of ground
uv run python experiments/leak_spread.py rehearse PATHS                             made-up wells: could a true mixture pass?
uv run python experiments/leak_spread.py wells PATHS                                the wells; prints the length to use after
uv run python experiments/leak_spread.py pits PATHS LANDIS_FOLDER SIDE
uv run python experiments/leak_spread.py stations PATHS SITES.json DAILY_FOLDER SIDE
uv run python experiments/leak_spread.py months PATHS BASINS.npz FLOWS OUT.npz SIDE   the 195 building rivers, SIDE `none` for no layer. NUMBA_NUM_THREADS=3
uv run python experiments/leak_spread.py rivers NONE.npz SPREAD.npz
uv run python experiments/leak_spread.py land PATHS LANDIS_FOLDER SIDE                Britain by winter's rain, and what one mean depth would lose"""

import sys
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import layer_elsewhere as le  # noqa: E402
import wet_layer as wl  # noqa: E402
from pits_gley import NEAR_CM, WINTER, ahead  # noqa: E402

from wold.engine.held import LETS_DOWN, QUARTER, SPREAD, SUBSOIL  # noqa: E402

LEAKS = np.array([0.15, 0.7, 3.0, 12.0])  # mm a day, one for each part; ground that lets down more than EDGES[-1] is free
EDGES = np.r_[np.sqrt(LEAKS[1:] * LEAKS[:-1]), LEAKS[-1] * np.sqrt(LEAKS[-1] / LEAKS[-2])]
DEPTHS = (0.25, 0.5)  # m, half the ground each: the quarters of the depth of tight layers in building pits (wet_layer.yaml)
SIDES = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, np.inf)  # m from drain to drain over the layer; inf: wold's own streams


def shares(units):
    """The part of the ground at each of LEAKS, (leaks, places): how likely the slower of the subsoil and the ground below lets down so little, as `held_up` has it."""
    out = np.zeros((len(LEAKS), len(units)))
    for k in np.unique(units):
        if k not in wl.TIGHT:
            continue
        if k in LETS_DOWN:
            low, middle, high = LETS_DOWN[k]
            below, soil = NormalDist(np.log(middle), np.log(high / low) / 2 / QUARTER), NormalDist(np.log(SUBSOIL[k]), SPREAD)
            under = np.array([1 - (1 - below.cdf(v)) * (1 - soil.cdf(v)) for v in np.log(EDGES / 1000)])
        else:
            under = np.ones(len(EDGES))  # lake and sea clay let down less than any winter's rain
        out[:, units == k] = np.diff(under, prepend=0.0)[:, None]
    return out


def mixed(p, u, side: float):
    from wold.engine.site import parted

    q = parted(p, [(s / len(DEPTHS), z, k) for s, k in zip(shares(u), LEAKS, strict=True) for z in DEPTHS])
    return q if np.isinf(side) else replace(q, slab_length=np.full(q.area.shape, side))


def side_of(text: str) -> float:
    return np.inf if text == "stream" else float(text)


class Mixed(le.wl.Judge):
    """The wells' judge, with a grid of lengths in place of leaks and depths."""

    def __init__(self, *paths):
        wl.LEAKS, wl.DEPTHS = (), ()
        super().__init__(*paths)
        self.each = {v: self.parts(v) for v in SIDES}  # (parts, places, lines)
        self.grid = {v: np.einsum("kp,kpl->pl", self.weight, d) for v, d in self.each.items()}

    def parts(self, side):
        s, p, n = self.s, self.s.p, len(DEPTHS)
        s.p = p if np.isinf(side) else replace(p, slab_length=np.full(p.area.shape, side))
        s_u = shares(self.unit)
        kinds = [(w / n, z, k) for w, k in zip(s_u, LEAKS, strict=True) for z in DEPTHS]
        # `days` parts the places, which copies the length to every part
        d = s.days(parts=kinds, **wl.HOW)
        s.p = p
        wet = np.isin(s.land, ("riverbank", "floodplain"))
        for peat in (p.bog, p.fen):
            if peat is not None:
                wet |= np.asarray(peat, bool).reshape(len(wet), -1).any(1)
        w = np.where(wet, 0.0, np.stack([k[0] for k in kinds]))
        self.weight = np.concatenate([1 - w.sum(0)[None], w])[:, self.here]
        return np.stack([self.mean(s.of(self.rows, q)) for q in d])


def rehearse(j: Mixed):
    rng = np.random.default_rng(1)
    print(f"{len(j.here)} places; the mixture says, by length, mean days within 40 | 70 cm (no well read):", {k: v.mean(0).round(0).tolist() for k, v in j.grid.items()})
    for true in (20.0, 80.0):
        for own in (0, 30):
            met, less = 0, []
            for _ in range(60):
                pick = np.array([rng.choice(len(j.weight), p=np.clip(w, 0, 1) / np.clip(w, 0, 1).sum()) for w in j.weight.T])
                real = np.clip(j.each[true][pick, np.arange(len(pick))] + rng.normal(0, own, j.seen.shape), 0, 365)
                _, d, _, s = j.beside(j.learnt(real)[0], real, j.line(real))
                met += (s >= 0.9).all()
                less.append(d)
            print(f"  true length {true:.0f} m, each well on one part of its square, own miss {own} days: mark met in {met} of 60; mean miss less the line's {np.mean(less, 0).round(0)}")


def wells(j: Mixed):
    out, chosen, whole = j.learnt(j.seen)
    print(f"{len(j.here)} places in {len(np.unique(j.square))} squares. Length learnt, by squares left out {dict(chosen)}; on all {whole}")
    wl.tell(j, j.seen, {"wold as it is": j.wold, "one number for all": wl.wd.guess(j.seen, j.square), "the spread, length learnt": out, "the spread, wold's streams": j.grid[np.inf]})
    print("  mean miss by length:", {k: np.abs(v - j.seen).mean(0).round(0).tolist() for k, v in j.grid.items()})
    d = [np.abs(out - j.seen)[q].mean(0) - np.abs(j.wold - j.seen)[q].mean(0) for q in j.again]
    print(f"  less than wold without a layer in {np.mean(np.array(d) < 0, 0)} of redraws")
    own = np.abs(j.each[whole] - j.seen).sum(2)
    own[j.weight <= 0.02] = np.inf
    best = own.argmin(0)
    print(f"  told only: were each well on the part of its square nearest to it, mean miss {np.abs(j.each[whole][best, np.arange(len(best))] - j.seen).mean(0).round(0)}")
    for k in ((0, 1), (1, 2), (0, 2)):
        a, b = (j.each[whole][1 + len(DEPTHS) * i + 1] for i in k)
        print(f"     parts at {LEAKS[k[0]]} and {LEAKS[k[1]]} mm a day, layer at {DEPTHS[1]} m: mean days {a.mean(0).round(0)} and {b.mean(0).round(0)}; the slower is wet at least as long at {np.mean(a >= b - 1):.0%} of places")


def run(p, g, u, side):
    """Winter's and each month's depth to water of the average year under the mixture: places as parted, and (places, parts x habitats, months)."""
    from wold.engine import Engine

    q = p if side is None else mixed(p, u, side)
    e = Engine(q, ["detailed"], ["simple"], ["off"], cover="grass", **({} if side is None else wl.HOW))
    now = {k: g[k].astype(float)[None] for k in ("tas", "pr", "pet")}
    for _ in range(le.SPIN):
        out = e.year(now)
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    return replace(q, habitats=[h.split(",")[0] for h in q.habitats]), out["water_depth"][0]


def wet_share(p, deep, months, cm):
    return le.over_land(p, 1.0 * (deep[..., months].mean(-1) <= cm / 100))


def pits(store, units, lines, landis, side):
    from wold import held_up

    at, rows, yes = le.pit_rows(landis, store)
    p, g, u = le.places(store, units, lines, *at.T)
    on = np.isin(u, wl.TIGHT)
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    f = fetch(BRITAIN, "open", units).fields
    p0, d0 = run(p, g, u, None)
    p1, d1 = run(p, g, u, side_of(side))
    arms = {"held_up, the plain guess": np.nan_to_num(held_up(f["drift_unit"][tuple(at.T)], f["rock_unit"][tuple(at.T)], g["pr"], g["pet"])), "winter's rain": (g["pr"] - g["pet"])[:, WINTER].sum(1),
            "wold without": -le.over_land(p0, np.minimum(d0[..., WINTER].mean(-1), 20)), "the spread": wet_share(p1, d1, WINTER, NEAR_CM)}
    square = np.array([int(q["EAST_NSI"] // 20000) * 1000 + int(q["NORTH_NSI"] // 20000) for q in rows])
    again = le.redraw(square, 300)
    for what, q in (("on ground named tight", on), ("all", np.ones(len(on), bool))):
        got = {k: np.array([ahead(v[i][q[i]], yes[i][q[i]]) for i in again]) for k, v in arms.items()}
        print(f"  {what}, {q.sum()} building pits, {yes[q].mean():.0%} gleyed: chance that a gleyed pit ranks over another; the spread less it, and the share of redraws where the spread is over it")
        for k, v in arms.items():
            d = got["the spread"] - got[k]
            print(f"     {k:26s} {ahead(v[q], yes[q]):.3f} ({np.quantile(got[k], 0.05):.3f} to {np.quantile(got[k], 0.95):.3f}); {d.mean():+.3f} ({np.quantile(d, 0.05):+.3f} to {np.quantile(d, 0.95):+.3f}), {np.mean(d > 0):.0%}")
    print(f"  of named squares the spread has {arms['the spread'][on].mean():.0%} wet, for {yes[on].mean():.0%} of pits gleyed")


def stations(store, units, lines, sites, daily, side):
    """As layer_elsewhere.py stations, with the mixture's share of ground."""
    was = le.average, le.over_land
    kept = {}

    def average(p, g, u, layer):
        q, d = run(p, g, u, side_of(side) if layer else None)
        kept["p"] = q
        return d, None

    le.average = average
    le.over_land = lambda p, v: was[1](kept["p"], v)
    le.stations(store, units, lines, sites, daily)
    le.average, le.over_land = was


def months(store, units, lines, basins, flows, out, side):
    le.laid = lambda p, u: mixed(p, u, side_of(side))
    le.months(store, units, lines, basins, flows, "build", "none" if side == "none" else "layer", out)


def rivers(none, layer):
    import csv

    le.rivers(none, layer)
    a, b = np.load(none), np.load(layer)
    where = {int(q["id"]): q for q in csv.DictReader(open(Path(__file__).parents[1] / "checks/data/river_gauges.csv"))}
    square = np.array([int(float(where[int(i)]["easting"]) // 50_000) * 100 + int(float(where[int(i)]["northing"]) // 50_000) for i in a["ids"]])
    real = a["real"]
    same = np.stack([np.median(real[square != s], 0) for s in square])
    out = {k: np.abs(m - real).mean(1) for k, m in {"the same months for all, from other squares": same / same.mean(1, keepdims=True), "wold without": a["made"], "the spread": b["made"]}.items()}
    again = le.redraw(square)
    for k, v in out.items():
        print(f"     {k:44s} months out {np.median(v):.3f}; the spread nearer in {np.mean([np.median(out['the spread'][q]) < np.median(v[q]) for q in again]):.0%} of redraws")


BANDS = ((-99, 100), (100, 150), (150, 200), (200, 300), (300, 500), (500, 9999))


def land(store, units, lines, landis, side):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    every = 6
    f = fetch(BRITAIN, "open", store).fields
    ok = np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1) & (np.nan_to_num(f["land_fraction"]) >= 0.5) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.2)
    ok &= np.add.outer(np.arange(ok.shape[0]) % every, 10 * (np.arange(ok.shape[1]) % every)) == 0
    r, c = np.nonzero(ok)
    p, g, u = le.places(store, units, lines, r, c)
    named, spare, north = np.isin(u, wl.TIGHT), (g["pr"] - g["pet"])[:, WINTER].sum(1), 1229 - r
    p0, d0 = run(p, g, u, None)
    p1, d1 = run(p, g, u, side_of(side))
    was, now = wet_share(p0, d0, WINTER, NEAR_CM), wet_share(p1, d1, WINTER, NEAR_CM)
    at, _, yes = le.pit_rows(landis, store)
    _, pg, pu = le.places(store, units, lines, *at.T)
    ps, pn = (pg["pr"] - pg["pet"])[:, WINTER].sum(1), np.isin(pu, wl.TIGHT)
    print(f"{len(r)} squares, one in {every**2}: wet within {NEAR_CM} cm in winter without {was.mean():.3f}, with {now.mean():.3f}; north of 580 km {was[north >= 580].mean():.2f} and {now[north >= 580].mean():.2f}; other ground than named {was[~named].mean():.2f} and {now[~named].mean():.2f}")
    print("  named ground by spare rain of December to March, mm: wet without, with; pits gleyed")
    for a, b in BANDS:
        q, z = named & (spare >= a) & (spare < b), pn & (ps >= a) & (ps < b)
        print(f"     {a:4d} to {b:4d}  {was[q].mean():.3f} {now[q].mean():.3f}, {q.sum()} squares; {yes[z].mean():.3f}, {z.sum()} pits")
    print("  by kind: wet with; pits gleyed")
    for k, n in Counter(u[named]).most_common():
        z = pu == k
        if n >= 20 and z.sum() >= 20:
            print(f"     {k:18s} {now[u == k].mean():.2f}; {yes[z].mean():.2f}, {z.sum()} pits")
    H = len(p.habitats)
    n = p1.area.shape[1] // H
    area, w = p1.area.reshape(len(r), n, H), np.minimum(d1[..., WINTER].mean(-1), 20).reshape(len(r), n, H)
    h = p.habitats.index("lower_slope")
    q = named & (area[..., h].sum(1) > 0)
    part = area[q][..., h] / area[q][..., h].sum(1, keepdims=True)
    deep = np.where(part > 0, w[q][..., h], 0.0)  # a part with no ground has no depth
    if not np.isfinite(deep).all():
        raise ValueError("ground without a depth to water")
    mean, mid = (part * deep).sum(1), (part > 0) & (deep <= NEAR_CM / 100)
    print(f"  lower slopes of {q.sum()} named squares, winter. By parts {(part * mid).sum(1).mean():.0%} of the ground is wet within {NEAR_CM} cm. By one mean depth a kind of land {np.mean(mean <= NEAR_CM / 100):.0%} is; the middle square's mean depth is {np.median(mean):.1f} m")
    told = lambda k: round(float((part * mid)[:, k].sum() / part[:, k].sum()), 2)  # noqa: E731
    print("     the wet share of the parts, by leak:", {f"{k} mm": told(slice(1 + len(DEPTHS) * i, 1 + len(DEPTHS) * (i + 1))) for i, k in enumerate(LEAKS)}, "free", told(slice(0, 1)))
    print(f"     capped at 20 m; at the middle square the wettest part stands at {np.median(np.where(part > 0, deep, 99).min(1)):.2f} m and the driest at {np.median(deep.max(1)):.1f} m")


def spread():
    print("mm a day let down by each part, and the share of ground there; the rest is free")
    print(f"  {'':24s}" + "".join(f"{k:7.2f}" for k in LEAKS) + "   free")
    for k in wl.TIGHT:
        s = shares(np.array([k]))[:, 0]
        print(f"  {k:24s}" + "".join(f"{v:7.2f}" for v in s) + f"{1 - s.sum():7.2f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
    what, a = sys.argv[1], sys.argv[2:]
    if what in ("rehearse", "wells"):
        {"rehearse": rehearse, "wells": wells}[what](Mixed(*a[:4]))
    elif what in ("spread", "rivers"):
        {"spread": spread, "rivers": rivers}[what](*a)
    else:
        {"pits": pits, "stations": stations, "months": months, "land": land}[what](*a[1:])
