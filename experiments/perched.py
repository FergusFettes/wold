"""Water perched on tight subsoil, against gleyed soil in the pits and the swing of rivers (perched.yaml).

uv run python experiments/perched.py pits STORE LINES LANDIS_FOLDER     (a minute; build pits)
uv run python experiments/perched.py rivers BASINS.npz LANDIS_FOLDER     (a minute; build gauges, WOLD_RAW_PATH set)"""

import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from wold.history.guard import BRITAIN
from wold.history.start import to_channel
from pits_gley import NEAR_CM, WINTER, YEARS, ahead, pits
from scipy.stats import rankdata, spearmanr

from wold.engine import Engine, Record, Weather
from wold.engine.site import parted, read_cells
from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch

TILLS = np.array([0.102, 0.01, 0.051, 1.3, 0.054, 0.015, 0.12, 0.151, 0.027, 0.0012, 0.006, 0.004, 0.004]) * 1000  # mm a day, in place, MacDonald et al. 2012, table 1
THIRDS = (1 / 6, 1 / 2, 5 / 6)
LEAKS = {"tight end": [0.04] * 3, "loose end": list(np.quantile(TILLS, THIRDS))}  # tight: unweathered till, Iowa Geological Survey 2007, TIS 51, p. 19
FEW = 20  # pits at which a kind of ground counts for as much as the mean of all; prior


def kept(folder: Path) -> list[dict]:
    return [r for r in pits(folder, "build") if str(r["SUBGROUP"]).split(".")[0] not in ("9", "10") and r["DISTURBED"] != "Y" and r["DGLEY"] is not None]


def kind(cover, rock) -> np.ndarray:
    """The cover, or the rock where none is mapped."""
    return np.where(np.asarray(cover) == "none_mapped", rock, cover)


def shares(kinds, tight) -> dict[str, float]:
    """The share of pits with a tight layer, by kind of ground, drawn to the mean where pits are few."""
    mean = tight.mean()
    return {"": mean} | {k: (tight[kinds == k].sum() + FEW * mean) / ((kinds == k).sum() + FEW) for k in np.unique(kinds)}


def ground(rows, f):
    at = np.array([(1229 - int(r["NORTHING"] // 1000), int(r["EASTING"] // 1000)) for r in rows])
    ok = np.isfinite(f["pr"][at[:, 0], at[:, 1]]).all(1) & np.isfinite(f["pet"][at[:, 0], at[:, 1]]).all(1) & (np.nansum(f["site_fraction[class]"][at[:, 0], at[:, 1]][:, 1:], 1) > 0.2)
    return at[ok], [r for r, k in zip(rows, ok, strict=True) if k]


def by_pit(rows):
    deep = np.array([r["DSPL"] if r["DSPL"] is not None else 999 for r in rows], float)
    half = np.array([int(hashlib.sha256(f"half:{int(r['EAST_NSI'] // 20000)}:{int(r['NORTH_NSI'] // 20000)}".encode()).hexdigest(), 16) % 2 for r in rows])
    return deep, half


def main_pits(store: str, lines: str, folder: str) -> None:
    f = fetch(BRITAIN, "open", store).fields
    at, rows = ground(kept(Path(folder)), f)
    deep, half = by_pit(rows)
    tight, yes = deep < 999, np.array([r["DGLEY"] for r in rows], float) <= NEAR_CM
    p, g = read_cells(store, BRITAIN, at[:, 0], at[:, 1])
    slope = g["slope[class]"] if "slope[class]" in g else np.repeat(g["slope"][:, None], p.area.shape[1], 1)
    p = replace(p, to_channel=to_channel(lines, at), slope=np.tan(np.radians(np.nan_to_num(slope))))
    kinds, share, depth = kind(g["cover"], g["rock"]), np.zeros(len(rows)), np.zeros((2, 3))
    for h in (0, 1):  # learnt on one half of the squares, used on the other
        s = shares(kinds[half != h], tight[half != h])
        share[half == h] = [s.get(k, s[""]) for k in kinds[half == h]]
        depth[h] = np.quantile(deep[tight & (half != h)], THIRDS) / 100
    print(f"{len(rows)} pits, {yes.mean():.0%} gleyed; layer at {depth.mean(0).round(2)} m; leaks {{}}".format({k: np.round(v, 2).tolist() for k, v in LEAKS.items()}))
    square = np.array([int(r["EAST_NSI"] // 20000) * 1000 + int(r["NORTH_NSI"] // 20000) for r in rows])
    where = {b: np.flatnonzero(square == b) for b in np.unique(square)}
    print(f"  the share alone {ahead(share, yes):.3f}; flatness of the pit {ahead(-np.array([r['SLOPE'] for r in rows], float), yes):.3f}")
    c = {k: g[k].astype(float) for k in ("tas", "pr", "pet")}
    w = Weather(*c.values(), Record(np.arange(1), *(c[k][None] for k in ("tas", "pr", "pet"))), np.zeros((1, 1), int), np.zeros(1, int), ["off"])
    for name, leak in {"as now": None, **LEAKS}.items():
        q = p if leak is None else parted(p, [(share / 9, z, v) for z in depth.mean(0) for v in leak])
        e = Engine(q, ["detailed"], ["simple"], ["off"], cover="grass")
        for _ in range(YEARS):
            d = e.year(w.year(0))["water_depth"][0]
        winter = d[..., WINTER].mean(-1)
        near = np.nansum(q.area * (winter <= NEAR_CM / 100), 1)
        mean = np.nansum(q.area * np.minimum(winter, 20), 1)
        if leak is None:
            now, flat = rankdata(-mean), rankdata(-g["slope"])
            print(f"  no water rule, ranks added: share and wold as now {ahead(rankdata(share) + now, yes):.3f}; share and flatness of the square {ahead(rankdata(share) + flat, yes):.3f}")
        else:
            rng, blocks = np.random.default_rng(0), np.unique(square)
            more = []
            for _ in range(300):
                k = np.concatenate([where[b] for b in rng.choice(blocks, len(blocks))])
                more.append(ahead(-mean[k], yes[k]) - ahead((rankdata(share) + now)[k], yes[k]))
            print(f"  {name}: over ranks added {np.mean(more):+.3f}, nine in ten of redrawn squares {np.quantile(more, [0.05, 0.95]).round(3)}")
        print(f"  {name:10s} share wet in winter {ahead(near, yes):.3f}, mean winter depth {ahead(-mean, yes):.3f}; {near.mean():.0%} of ground wet")
        if leak is not None:
            H = p.area.shape[1]
            a, x = q.area[:, H:], d[:, H:]
            m = [np.nansum(a[..., None] * (x <= NEAR_CM / 100), (0, 1)) / a.sum()]
            print("             tight ground with water within 40 cm, by month", " ".join(f"{v:.2f}" for v in m[0]))
            if len(set(leak)) > 1:
                for j in range(3):
                    on = np.concatenate([np.arange(H) + H * (3 * i + j + 1) for i in range(3)])
                    print(f"             leak {leak[j]:6.1f} mm a day: December to March {np.nansum(q.area[:, on] * (winter[:, on] <= NEAR_CM / 100)) / q.area[:, on].sum():.2f}")


def main_rivers(path: str, folder: str) -> None:
    import csv

    from autumn_rise import ROOT, climb, nearest, one_wait, runoff, seen, winter

    from wold import rivers
    from wold.sources import Raw

    d = np.load(path)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    tas, pr, pet = (share @ np.where(ok[:, None], np.nan_to_num(d[c].astype(float)), 0) / (share @ ok)[:, None] for c in ("tas", "pr", "pet"))
    rows = kept(Path(folder))
    f = fetch(BRITAIN, "open", STORE).fields
    at, rows = ground(rows, f)
    deep, _ = by_pit(rows)
    enum = lambda v, names: np.array(names)[np.nan_to_num(v).astype(int)]  # noqa: E731
    s = shares(kind(enum(f["superficial_class"][at[:, 0], at[:, 1]], SUPERFICIAL), enum(f["bedrock_class"][at[:, 0], at[:, 1]], BEDROCK)), deep < 999)
    tight = share @ np.array([s.get(v, s[""]) for v in kind(enum(d["superficial_class"], SUPERFICIAL), enum(d["bedrock_class"], BEDROCK))])
    months, group = seen(ids), rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
    part = np.stack([share[:, group == j].sum(1) for j in range(len(rivers.WAITS))], 1)
    basin = np.array([int(i) // 1000 for i in ids])
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    q = runoff(tas, pr, pet, nearest(Raw.default(download=False), x, y), "off")
    want, real = winter(months), climb(months)
    print(f"{len(ids)} build gauges; tight share of their basins {np.percentile(tight, [10, 50, 90]).round(2)}")
    rain = pr.sum(1)
    sets = {"all": rain > 0, "England and Wales": y < 540_000, "chalk and lime left out": part[:, :2].sum(1) < 0.2, "England and Wales, no chalk or lime": (y < 540_000) & (part[:, :2].sum(1) < 0.2)}
    out = {}
    for name, w in (("rule by rock", part), ("less the tight share", part * (1 - tight)[:, None]), ("less one share for all", part * (1 - tight.mean()))):
        out[name], p, _ = one_wait(q, w, want, basin)
        print(f"{name}: shares that wait {dict(zip(rivers.WAITS, p[:-1].round(2).tolist(), strict=True))}, {p[-1]:.0f} days")
    for t, on in sets.items():
        print(f"{t}, {on.sum()} gauges")
        for name, v in out.items():
            miss, late = np.log(winter(v) / want)[on], (climb(v) - real)[on]
            shape = np.abs(v / v.mean(1, keepdims=True) - months / months.mean(1, keepdims=True)).mean(1)[on]
            print(f"  {name:22s} winter over summer {np.exp(np.median(np.abs(miss))):.3f} out, within 1.5 {np.mean(np.abs(miss) <= np.log(1.5)):.0%}; month by month {np.median(shape):.3f}; late {np.median(late):+.2f} months | likeness of tight share with swing missed {spearmanr(tight[on], -miss).statistic:+.2f}, with months late {spearmanr(tight[on], late).statistic:+.2f}")


STORE = str(Path.home() / "worldtree/personal/wold/out/gb-01851de/natural")

if __name__ == "__main__":
    {"pits": main_pits, "rivers": main_rivers}[sys.argv[1]](*sys.argv[2:])
