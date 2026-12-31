"""One plain table of 45 days and an honest soil, or the river map's rule? British build gauges, two soils by two rules (experiments/one_table.yaml).

uv run python experiments/one_table.py soil     # what leaves each soil and table, by basin and month. No flow. WOLD_RAW_PATH and WOLD_GB_STORE set
uv run python experiments/one_table.py score    # THE GAUGES
uv run python experiments/one_table.py after | land    # looked at after the score
uv run --with pandas python experiments/one_table.py abroad SPLIT.csv    # told: the 401 rivers of rivers_abroad.py through the same rules
"""

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "checks"), str(Path(__file__).parent)]
import engine_rivers as er  # noqa: E402
from rain_passes import CROP, TOWN  # noqa: E402

from wold import rivers  # noqa: E402

OUT = ROOT / "out/dutch/one_table"
NOTES = er.FLOWS / "notes_build.json"
SOILS = ("grass", "honest")
RULES = ("45 days", "map's rule", "45 days on the map's soil")
JUDGED, RIVAL = ("honest", "45 days"), ("honest", "map's rule")


def ground():
    """Basins, their squares, weather and the store's places, as check 3.16 has them."""
    from wold import habitat
    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.sources.climate import sunny
    from wold.sources.records import haduk_years
    from wold.store import fetch, load_manifest

    ids, _ = er.rivers_of("build")
    d, f, raw = np.load(er.BASINS), fetch(BRITAIN, "open", er.STORE).fields, Raw.default(download=False)
    mine = {str(int(v)): k for k, v in enumerate(d["id"])}
    share, at = d["km2"][[mine[i] for i in ids]].astype(float), er.squares(d, f)
    pet = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float))).reshape(-1, 12)
    dry = [not c["treeless"] for c in load_manifest(er.STORE, "open")["classes"]]
    land = np.nan_to_num(f["site_fraction[class]"][..., dry]).sum(-1).ravel() > 0
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1) & land[at[use]]]
    row, col = np.divmod(at[use], f["elevation"].shape[1])
    air = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    rock = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])[use]
    return ids, w, row, col, air, years, habitat.runoff(*air[1:]), rock


def land_of(ids) -> np.ndarray:
    """Crops and towns by basin, shares: Land Cover Map 2015 as the river archive gives them. A basin with none given is taken as grass."""
    note = json.loads(NOTES.read_text())
    return np.array([[float(note.get(i, {}).get(f"lcm2015-{k}") or 0) for k in ("cropland", "built-up-areas")] for i in ids])


def thirst(ids, w) -> np.ndarray:
    """Demand over grass's, (squares, 12), as rain_passes.fields: a square in two basins has the land of the smaller."""
    land, mine = land_of(ids), np.zeros((w.shape[1], 2))
    for k in np.argsort(-(w > 0).sum(1)):
        mine[w[k] > 0] = land[k]
    return 1 + mine[:, :1] * (CROP - 1) + mine[:, 1:] * (TOWN - 1)


def run(what) -> str:
    """One soil through one way out: months by basin, once scaled to the river map's year and once as they come."""
    import numba as nb

    from wold.engine import Engine
    from wold.engine.site import read_cells
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel

    nb.set_num_threads(2)
    soil, engine = what
    ids, w, row, col, (tas, pr, pet), years, whole, rock = ground()
    how = {"passes": 2.0} if soil == "honest" else {}
    if soil == "honest":
        pet = pet * thirst(ids, w)
    if engine:
        from dataclasses import replace

        p, _ = read_cells(er.STORE, BRITAIN, row, col)
        got = {"45 days": er.sent(Engine(replace(p, to_channel=to_channel(er.NETWORK, np.c_[row, col])), ["detailed"], ["simple"], ["off"], cover="grass", **how), (tas, pr, pet), years)}
    else:
        off = rivers.soil_runoff(tas, pr, pet, years=years, **how)
        held = np.array(list(rivers.RECORDED.values()))[rock][:, None]
        got = {"map's rule": (1 - held) * off + held * rivers.wait(off, rivers.RECORDED_DAYS), "45 days on the map's soil": rivers.wait(off, 45.0), "leaves the map's soil": off}
    for k, v in got.items():
        np.savez(OUT / f"{soil}_{k.replace(' ', '-')}.npz", scaled=w @ rivers.to_year(v, whole), bare=w @ v)
    return "\n".join(f"{soil}, {k}: {np.median(w @ v.sum(1)):.0f} mm a year in the middle basin" for k, v in got.items())


def soil() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ids, w, *_, (_, pr, _), _, _, rock = ground()
    np.savez(OUT / "basins.npz", id=ids, rain=w @ pr.sum(1), rock=np.stack([w[:, rock == j].sum(1) for j in range(len(rivers.RECORDED))], 1).argmax(1))
    with ProcessPoolExecutor(2) as ex:
        print(*ex.map(run, [(s, e) for e in (True, False) for s in SOILS]), sep="\n")


def far(made, real) -> tuple[np.ndarray, np.ndarray]:
    """By river: each month's miss, and winter over summer, times out. Nothing in summer is out without limit."""
    with np.errstate(divide="ignore"):
        return np.abs(made - real).mean(1), er.factor(np.maximum(er.swing(np.maximum(made, 1e-12)), 0), er.swing(real))


def drawn(v, area, seed=1, draws=4000) -> tuple[float, float, float]:
    """The mean, and 5 and 95 % over whole river areas."""
    names, at = np.unique(area, return_inverse=True)
    total, n = np.bincount(at, v), np.bincount(at)
    k = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    return float(v.mean()), *np.percentile(total[k].sum(1) / n[k].sum(1), [5, 95])


def story(month, area, tell=print) -> dict[str, bool]:
    """The two by two: does the map's rule help on grass, and stop helping on the honest soil?"""
    out = {}
    for name, plain in (("wold's table", "45 days"), ("45 days on the map's soil", "45 days on the map's soil")):
        gain = {s: month[s, "map's rule"] - month[s, plain] for s in SOILS}
        g, h, x = (drawn(v, area) for v in (gain["grass"], gain["honest"], gain["honest"] - gain["grass"]))
        tell(f"  map's rule less {name}: " + "; ".join(f"{t} {a:+.3f} ({b:+.3f} to {c:+.3f})" for t, (a, b, c) in (("on grass", g), ("on the honest soil", h), ("the second less the first", x))))
        out[name] = bool(g[2] < 0 and h[2] >= 0 and x[1] > 0)
    return out


def judge(made: dict, real, area, known: np.ndarray, sets: dict, tell=print) -> dict[str, bool]:
    """Every arm on every set of rivers, and the marks. `known`: rivers read before with fields and passing rain."""
    seen = np.median(real, 0)
    arms = made | {("", "same year"): np.broadcast_to(seen / seen.mean(), real.shape)}
    got = {k: far(v / v.mean(1, keepdims=True), real) for k, v in arms.items()}
    for title, on in sets.items():
        tell(f"{title}, {on.sum()} rivers: each month's miss, middle (mean); winter over summer, times out; within 1.5")
        for k, (m, s) in got.items():
            tell(f"  {', '.join(filter(None, k)):36s}{np.median(m[on]):.3f} ({m[on].mean():.3f})  {np.median(s[on]):.2f}  {np.mean(s[on] <= 1.5):.0%}")
    new = ~known
    m, s = (v[new] for v in got[JUDGED])
    same = np.median(got["", "same year"][0][new])
    tell("THE TWO BY TWO, each month's miss, mean over rivers never so read:")
    told = story({k: v[0][new] for k, v in got.items() if k[0]}, area[new], tell)
    met = {"months": bool(np.median(m) <= 0.13), "winter over summer": bool(np.median(s) <= 1.25 and np.mean(s <= 1.5) >= 0.75), "better than the same year": bool(np.median(m) < same), "the story": told["wold's table"]}
    tell(f"MARKS, on the {new.sum()} rivers never so read: {met}. The story by the map's own soil: {told['45 days on the map' + chr(39) + 's soil']}")
    return met


def score() -> None:
    z = np.load(OUT / "basins.npz")
    ids, real = er.rivers_of("build")
    if list(z["id"]) != ids:
        raise ValueError("other basins")
    made = {(s, r): np.load(OUT / f"{s}_{r.replace(' ', '-')}.npz") for s in SOILS for r in RULES}
    before = {r["id"] for r in csv.DictReader((ROOT / "checks/data/leak_basins.csv").open()) if r["part"] == "build"}
    land, rain, known = land_of(ids), z["rain"], np.array([i in before for i in ids])
    sets = {"ALL": rain > 0, "never read with fields": ~known, "read before": known} | {n: z["rock"] == j for j, n in enumerate(rivers.RECORDED)}
    sets |= {"under 800 mm": rain < 800, "800 to 1500 mm": (rain >= 800) & (rain < 1500), "over 1500 mm": rain >= 1500, "crops over a fifth": land[:, 0] > 0.2, "crops under a twentieth, towns under a tenth": (land[:, 0] < 0.05) & (land[:, 1] < 0.1)}
    judge({k: v["scaled"] for k, v in made.items()}, real, np.array([int(i) // 1000 for i in ids]), known, sets)
    print("middle river's months over its mean, January to December")
    print(f"  {'measured':36s}", np.median(real, 0).round(2).tolist())
    for k, v in made.items():
        print(f"  {', '.join(k):36s}", np.median(v["scaled"] / v["scaled"].mean(1, keepdims=True), 0).round(2).tolist())
    km2 = {r["id"]: float(r["area_km2"]) for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open())}
    year = er.months("build", ids).mean(1) * 86400 * 365.25 / np.array([km2[i] for i in ids]) / 1000
    print("measured year over wold's, unscaled, at 10, 50, 90 % of rivers:", {", ".join(k): np.percentile(year / v["bare"].sum(1), [10, 50, 90]).round(2).tolist() for k, v in made.items()})


def land() -> None:
    """After the score: where does the honest soil help the map's rule, by rain and by land? Told by group, never by gauge."""
    ids, real = er.rivers_of("build")
    rain, (crop, town) = np.load(OUT / "basins.npz")["rain"], land_of(ids).T
    area = np.array([int(i) // 1000 for i in ids])
    km2 = {r["id"]: float(r["area_km2"]) for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open())}
    year = er.months("build", ids).mean(1) * 86400 * 365.25 / np.array([km2[i] for i in ids]) / 1000
    v, seen = {s: np.load(OUT / f"{s}_map's-rule.npz") for s in SOILS}, np.median(real, 0)
    m = {s: far(v[s]["scaled"] / v[s]["scaled"].mean(1, keepdims=True), real) for s in SOILS} | {"same year": far(np.broadcast_to(seen / seen.mean(), real.shape), real)}
    farm, built, dry = (crop > 0.2) & (town < 0.1), town >= 0.1, rain < 800
    sets = {"under 800 mm": dry, "800 to 1000 mm": (rain >= 800) & (rain < 1000), "1000 to 1500 mm": (rain >= 1000) & (rain < 1500), "over 1500 mm": rain >= 1500, "all": rain > 0}
    sets |= {"under 800 mm, towns": dry & built, "under 800 mm, farmed": dry & farm, "towns": built, "farmed": farm, "neither": ~farm & ~built}
    for name, on in sets.items():
        gain, beside = ((m["honest"][0] - m[k][0])[on] for k in ("grass", "same year"))
        print(f"{name}, {on.sum()} rivers in {len(set(area[on]))} areas: month", {k: round(float(np.median(x[0][on])), 3) for k, x in m.items()}, "winter over summer", {k: round(float(np.median(x[1][on])), 2) for k, x in m.items()})
        print("  honest less grass {:+.3f} ({:+.3f} to {:+.3f});".format(*drawn(gain, area[on])), "less same year {:+.3f} ({:+.3f} to {:+.3f});".format(*drawn(beside, area[on])), f"better by over 0.02 {(gain < -0.02).sum()}, worse by it {(gain > 0.02).sum()};",
              "measured year over made, at 10, 50, 90 %", {s: np.percentile(year[on] / v[s]["bare"].sum(1)[on], [10, 50, 90]).round(2).tolist() for s in SOILS})


def even_wait(v, days) -> np.ndarray:
    """`rivers.wait` for water that comes evenly through each month, not all at its start: an average year repeated for ever."""
    dt = rivers.YEAR_DAYS / 12
    r = np.exp(-dt / days)
    first = days / dt * (1 - r) ** 2  # leaves in the next month
    return (1 - days / dt * (1 - r)) * v + sum(first * r**k * np.roll(v, k + 1, -1) for k in range(12)) / (1 - r**12)


def after() -> None:
    """After the score: does `rivers.wait` wait as long as it says?"""
    ids, real = er.rivers_of("build")
    before = {r["id"] for r in csv.DictReader((ROOT / "checks/data/leak_basins.csv").open()) if r["part"] == "build"}
    new, area = np.array([i not in before for i in ids]), np.array([int(i) // 1000 for i in ids])
    month = np.eye(12)[:1]
    print("leaves in its own month:", {d: (round(float(rivers.wait(month, d)[0, 0]), 2), round(float(even_wait(month, d)[0, 0]), 2)) for d in (45.0, 122.0)}, "(rivers.wait, water coming evenly)")
    for s in SOILS:
        v = {k: np.load(OUT / f"{s}_{k.replace(' ', '-')}.npz")["scaled"] for k in ("leaves the map's soil", *RULES)}
        v["45 days, water coming evenly"] = even_wait(v["leaves the map's soil"], 45.0)
        m = {k: far(x / x.mean(1, keepdims=True), real)[0][new] for k, x in v.items()}
        print(s, {k: (round(float(np.median(x)), 3), round(float(x.mean()), 3)) for k, x in m.items()})
        print("  map's rule less 45 days, evenly", np.round(drawn(m["map's rule"] - m["45 days, water coming evenly"], area[new]), 3))


def abroad(split: str) -> None:
    import fields_abroad as fa
    import square_table as st

    b, on, _, real, soils = fa.scored(split)
    block, danish, wait = b.block.to_numpy(), (b.set == "CAMELS-DK").to_numpy(), b.wait.to_numpy()[:, None, None]
    month, made = {}, {}
    for s, name in (("grass", "grass"), ("honest", fa.JUDGED)):
        v = soils[name]
        made[s, "45 days"], made[s, "map's rule"] = st.even_pace(v, 45.0)[0], (1 - wait) * v + wait * fa.sc.waited(v, fa.sc.SLOW)
        made[s, "45 days on the map's soil"] = made[s, "45 days"]
    made = {k: fa.sc.shape(v, on) for k, v in made.items()}
    same = fa.sc.same_year(real, block)
    for title, at in {"ALL": danish | True, "Germany": ~danish, "Denmark": danish}.items():
        print(f"{title}, {at.sum()} rivers")
        for k, v in (made | {("", "same year"): same}).items():
            m, s = far(v, real)
            month[k] = m
            if k[1] != RULES[2]:
                print(f"  {', '.join(filter(None, k)):36s}{np.median(m[at]):.3f} ({m[at].mean():.3f})  {np.median(s[at]):.2f}  {np.mean(s[at] <= 1.5):.0%}  July and August {np.median(v[at][:, 6:8].mean(1)):.2f} for {np.median(real[at][:, 6:8].mean(1)):.2f}")
    print("told: honest soil through 45 days less same year, mean (90 %):", "{:+.3f} ({:+.3f} to {:+.3f})".format(*drawn(month[JUDGED] - month["", "same year"], block)))
    story({k: v for k, v in month.items() if k[0]}, block)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"soil": soil, "score": score, "after": after, "land": land, "abroad": abroad}[sys.argv[1]](*sys.argv[2:])
