"""Rain that passes a soil not yet full, against building rivers and wells by month (rain_passes.yaml).

uv run python experiments/rain_passes.py rivers BASINS.npz FLOWS     FLOWS by river_leak.py fetch; BASINS the squares of each basin, from the river net and wold-gb
uv run python experiments/rain_passes.py fields BASINS.npz FLOWS LAND.json
uv run python experiments/rain_passes.py wells"""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold import hub
from wold.engine import Engine, Places, Record, Weather
from wold.engine.site import _places
from wold.store import load_manifest

ROOT = Path(__file__).parents[1]
FIRST, AUTUMN, SUMMER = 2001, slice(8, 11), slice(5, 8)
ARMS = {"as it is": {}, "power 1": dict(passes=1.0), "power 2": dict(passes=2.0), "power 4": dict(passes=4.0)}
LEFT = {f"rain left over, power {k}": dict(passes=-float(k)) for k in (1, 2)} | {"rain left over, power 1, less thirst": dict(passes=-1.0, thirst=0.8)}  # of the rain that evaporation leaves, as GR4J has it
CONTROLS = {"less thirst": dict(thirst=0.8), "thinner soil": dict(depth=0.5), "less thirst, power 2": dict(thirst=0.8, passes=2.0), "less thirst, power 4": dict(thirst=0.8, passes=4.0)}  # the same water by other roads


def wells():
    with np.load(ROOT / "checks/data/wells.npz") as z:
        d = {k: z[k] for k in z.files}
    return d, {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells.csv"))}


def years(p, normal, record, box, keep=lambda e: e.sent[0].copy(), soil="simple", **how):
    """What `keep` takes from each year of the record, (places, years, ...); the first year is run twice."""
    r = Record(record["years"], *(record[f"year_{k}"][:, box].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, [soil], ["simple"], ["off"], cover="grass", **how)
    w = Weather(*(np.asarray(normal[k], float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    e.year(w.year(0))
    out = []
    for y in range(len(r.years)):
        e.year(w.year(y))
        out.append(keep(e))
    return np.stack(out, 1)


def flows(path: Path, km2: float, first: int, n: int) -> np.ndarray:
    """Flow by year and month, mm; months with under 25 days are nan."""
    q = np.zeros((n, 12, 2))
    for row in path.read_text().split():
        day, v = row.split(",")
        y = int(day[:4]) - first
        if 0 <= y < n:
            q[y, int(day[5:7]) - 1] += (float(v) * 86.4 / km2, 1)
    return np.where(q[..., 1] >= 25, q[..., 0] / np.maximum(q[..., 1], 1) * 30.44, np.nan)


def turn(v):
    """When in the year it is highest, months from January, by the first harmonic."""
    return -np.angle((v * np.exp(-2j * np.pi * np.arange(12) / 12)).sum(-1)) * 12 / (2 * np.pi)


def later(a, b):
    return (a - b + 6) % 12 - 6


def basins(path: str):
    d, about = wells()
    with np.load(path) as z:
        f, sq, of, inside, weight = {k[2:]: z[k] for k in z.files if k.startswith("f ")}, z["sq"], z["of"], z["in_sq"], z["weight"]
    ok = np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0)
    f, sq = {k: v[ok] for k, v in f.items()}, sq[ok]
    about_store = Path(path).with_suffix(".json")  # kept beside the squares, so a run asks nothing of the server
    if not about_store.exists():
        about_store.write_text(json.dumps(load_manifest(hub.data().store, "open")))
    release = json.loads(about_store.read_text())
    p, g = _places((("wold-gb", str(s), release, {k: v[i] for k, v in f.items()}) for i, s in enumerate(sq)), "named", "mapped")
    xy = np.array([[float(about[str(i)]["x"]), float(about[str(i)]["y"])] for i in d["id"]])
    at = np.stack([(sq % 660 + 0.5) * 1000, 1_230_000 - (sq // 660 + 0.5) * 1000], 1)
    box = d["weather"][[np.hypot(*(xy - a).T).argmin() for a in at]]
    return p, g, d, box, sq, of, inside, weight


def rivers(path: str, where: str, *more: str) -> None:

    from wold.history.start import to_channel

    p, g, d, box, sq, of, inside, weight = basins(path)
    way = to_channel(str(next(Path.home().glob(".cache/wold/*/britain-recorded-*.npz"), None) or hub.data().rivers), np.stack([sq // 660, sq % 660], 1))
    p = replace(p, to_channel=way)
    area = {r["id"]: float(r["km2"]) for r in csv.DictReader(open(ROOT / "checks/data/leak_basins.csv"))}
    index, n, first = {s: i for i, s in enumerate(sq)}, len(d["years"]), int(d["years"][0])
    ids = np.unique(of)
    seen = np.stack([flows(Path(where) / f"{i}.csv", area[i], first, n) for i in ids])
    seen[:, d["years"] < FIRST] = np.nan
    use = np.isfinite(seen).sum((1, 2)) >= 120
    print(f"{use.sum()} rivers, {len(sq)} squares")
    for name, how in (LEFT if len(more) else ARMS | CONTROLS).items():
        how = dict(how)
        thirst, depth = how.pop("thirst", 1.0), how.pop("depth", 1.0)
        sent = years(replace(p, soil_depth=p.soil_depth * depth), {**g, "pet": np.asarray(g["pet"]) * thirst}, d, box, **how)
        told = np.full(seen.shape, np.nan)
        for k, i in enumerate(ids):
            on = of == i
            j = np.array([index.get(s, -1) for s in inside[on]])
            w = np.where(j >= 0, weight[on], 0)
            told[k] = np.tensordot(w / w.sum(), sent[j], 1)
        a, b = seen[use], np.where(np.isfinite(seen), told, np.nan)[use]
        A, B = np.nanmean(a, 1), np.nanmean(b, 1)
        amount, a_, b_ = B.sum(1) / A.sum(1), A / A.sum(1, keepdims=True), B / B.sum(1, keepdims=True)
        fall = [np.nanmean(v[..., AUTUMN], -1) for v in (a, b)]
        like = [np.corrcoef(x[m], y[m])[0, 1] for x, y in zip(*fall, strict=True) if (m := np.isfinite(x) & np.isfinite(y)).sum() >= 10]
        print(f"{name:10} told over seen {np.median(amount):.2f}, tenths {np.quantile(amount, 0.1):.2f} {np.quantile(amount, 0.9):.2f}; Sep-Nov {a_[:, AUTUMN].sum(1).mean():.3f} seen {b_[:, AUTUMN].sum(1).mean():.3f} told;"
              f" Jun-Aug {a_[:, SUMMER].sum(1).mean():.3f} {b_[:, SUMMER].sum(1).mean():.3f}; later by {np.median(later(turn(b_), turn(a_))):.2f} months; month miss {12 * np.abs(a_ - b_).mean():.3f}; autumns alike {np.median(like):.2f}")
        dry = np.nanmean(a, 1).sum(1) < 300
        by = [np.nanmean(v[..., AUTUMN], 1).sum(1) for v in (a, b)]
        full = [np.where(np.isfinite(v).all(-1), v.sum(-1), np.nan) for v in (a, b)]
        swing = [np.nanstd(v, 1) / np.nanmean(v, 1) for v in full]
        print(f"           {dry.sum()} dry basins: year {np.median(A[dry].sum(1)):.0f} mm seen {np.median(B[dry].sum(1)):.0f} told, Sep-Nov {np.median(by[0][dry]):.0f} and {np.median(by[1][dry]):.0f}; wetter: {np.median(A[~dry].sum(1)):.0f} and {np.median(B[~dry].sum(1)):.0f}, {np.median(by[0][~dry]):.0f} and {np.median(by[1][~dry]):.0f};"
              f" year to year swing, dry, {np.nanmedian(swing[0][dry]):.2f} and {np.nanmedian(swing[1][dry]):.2f}")
        print("           " + ("seen " + " ".join(f"{v:.2f}" for v in 12 * a_.mean(0)) + "\n           " if name == "as it is" else "") + "told " + " ".join(f"{v:.2f}" for v in 12 * b_.mean(0)))


CROP = np.array([0.6, 0.6, 0.8, 1.0, 1.15, 1.1, 0.7, 0.35, 0.35, 0.35, 0.45, 0.55])  # winter cereal's thirst over grass's, by month, after FAO-56
TOWN = 0.4


def fields(path: str, where: str, land: str) -> None:
    """Rivers with their basins' own crops and towns. LAND: the station list of the National River Flow Archive's open service, all fields, as json."""
    from wold.history.start import to_channel

    info = {str(s["id"]): s for s in json.loads(Path(land).read_text())}
    use_of = lambda i: np.array([info[i].get(f"lcm2015-{k}") or 0 for k in ("cropland", "built-up-areas")])  # noqa: E731
    p, g, d, box, sq, of, inside, weight = basins(path)
    p = replace(p, to_channel=to_channel(str(next(Path.home().glob(".cache/wold/*/britain-recorded-*.npz"), None) or hub.data().rivers), np.stack([sq // 660, sq % 660], 1)))
    area = {r["id"]: float(r["km2"]) for r in csv.DictReader(open(ROOT / "checks/data/leak_basins.csv"))}
    ids, index, mine = np.unique(of), {s: i for i, s in enumerate(sq)}, np.zeros((len(sq), 2))
    for i in sorted(ids, key=lambda i: -area[i]):  # a square in two basins has the land of the smaller
        mine[[index[s] for s in inside[of == i] if s in index]] = use_of(i)
    thirst = 1 + mine[:, :1] * (CROP - 1) + mine[:, 1:] * (TOWN - 1)
    seen = np.stack([flows(Path(where) / f"{i}.csv", area[i], int(d["years"][0]), len(d["years"])) for i in ids])
    seen[:, d["years"] < FIRST] = np.nan
    use = np.isfinite(seen).sum((1, 2)) >= 120
    seen, ids = seen[use], ids[use]
    A, crops = np.nanmean(seen, 1), np.array([use_of(i)[0] for i in ids])
    dry = A.sum(1) < 300
    print(f"{len(ids)} rivers; {dry.sum()} dry, {(dry & (crops > 0.6)).sum()} of them mostly crops")
    for land_name, k in (("grass", 1.0), ("fields", thirst)):
        for name, power in (("as it is", 0.0), ("left over, power 1", -1.0), ("left over, power 2", -2.0), ("all rain, power 2", 2.0)):
            sent, told = years(p, {**g, "pet": np.asarray(g["pet"]) * k}, d, box, passes=power), []
            for i in ids:
                on = of == i
                j = np.array([index.get(s, -1) for s in inside[on]])
                w = np.where(j >= 0, weight[on], 0)
                told.append(np.tensordot(w / w.sum(), sent[j], 1))
            told = np.where(np.isfinite(seen), np.array(told), np.nan)
            B = np.nanmean(told, 1)
            miss = 12 * np.abs(A / A.sum(1, keepdims=True) - B / B.sum(1, keepdims=True)).mean(1)
            full = [np.where(np.isfinite(v).all(-1), v.sum(-1), np.nan) for v in (seen, told)]
            swing = [np.nanmedian((np.nanstd(v, 1) / np.nanmean(v, 1))[dry]) for v in full]
            say = [f"{title} {np.median(A[m].sum(1)):.0f} and {np.median(B[m].sum(1)):.0f} mm a year, {np.median(A[m][:, AUTUMN].sum(1)):.0f} and {np.median(B[m][:, AUTUMN].sum(1)):.0f} in autumn" for title, m in (("dry", dry), ("wetter", ~dry)) if m.any()]
            print(f"{land_name + ', ' + name:28} each month out {miss.mean():.3f}; seen and told: {'; '.join(say)}; swing, dry, {swing[0]:.2f} and {swing[1]:.2f}", flush=True)


def tables() -> None:
    sys.path.insert(0, str(ROOT / "checks"))
    from c2_4_water_table import pumped

    d, about = wells()
    on = np.array([about[str(i)]["part"] == "build" for i in d["id"]])
    d = {k: v[on] if len(v) == len(on) else v for k, v in d.items()}
    seen = d["level"].astype(float)
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"], rock=[str(r) for r in d["rock"]])
    free = ~pumped(seen)
    deep = np.array([float(about[str(i)]["datum"]) for i in d["id"]]) - np.nanmean(seen, (1, 2))
    for name, how in (ARMS | {"table by rock": dict(rock_table=True), "by rock, power 2": dict(rock_table=True, passes=2.0), "by rock, power 4": dict(rock_table=True, passes=4.0)}).items():
        r = Record(d["years"], *(d[f"year_{k}"][:, d["weather"]].astype(float) for k in ("tas", "pr", "pet")))
        e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **how)
        w = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
        got = [e.year(w.year(y), keep=True)["months"]["table"][0] for y in range(len(r.years))]
        told = np.where(np.isfinite(seen), np.stack(got[1:], 1), np.nan)
        cycle = [np.nanmean(v - np.nanmean(v, -1, keepdims=True), 1) for v in (seen, told)]
        up = [(c - c.min(-1, keepdims=True)) / np.maximum(np.ptp(c, axis=-1)[:, None], 1e-9) for c in cycle]  # how far up its yearly range the level is
        flat = [v.reshape(len(v), -1) for v in (seen, told)]
        like = np.array([np.corrcoef(a[m], b[m])[0, 1] if (m := np.isfinite(a) & np.isfinite(b)).sum() > 60 else np.nan for a, b in zip(*flat, strict=True)])
        print(name)
        for title, on in (("under 3 m down", deep < 3), ("3 to 10 m", (deep >= 3) & (deep < 10)), ("deeper", deep >= 10)):
            i = free & on & np.isfinite(up[0]).all(-1) & np.isfinite(up[1]).all(-1)
            show = [" ".join(f"{x:.2f}" for x in np.median(u[i], 0)[8:]) for u in up]
            print(f"   {title:15}{i.sum():4} wells; later by {np.median(later(turn(cycle[1][i]), turn(cycle[0][i]))):5.2f} months; alike {np.nanmedian(like[i]):.3f}; up its range Sep to Dec {show[0]} seen, {show[1]} told")


if __name__ == "__main__":
    {"rivers": rivers, "fields": fields, "wells": tables}[sys.argv[1]](*sys.argv[2:])
