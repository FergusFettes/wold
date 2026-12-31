"""The British build rivers told twice: all of them, and without those below towns or changed by works (experiments/without_towns.yaml).

uv run python experiments/without_towns.py count     # what the rule keeps. No flow
uv run python experiments/without_towns.py test_gauges     # how many test gauges it would keep. No flow
uv run python experiments/without_towns.py soil      # what leaves the soil by rock, with none and some rain passing. No flow. WOLD_RAW_PATH and WOLD_GB_STORE set
uv run python experiments/without_towns.py score     # checks 3.1, 3.2 and 3.16 on both. Wants the kept arm of one_table.py
uv run python experiments/without_towns.py refit | passing     # shares and days of the river map; the power of passing rain; on both"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "checks"), str(Path(__file__).parent)]
import engine_rivers as er  # noqa: E402
import one_table as ot  # noqa: E402

from wold import rivers  # noqa: E402

OUT = ROOT / "out/dutch/without_towns"
CUT, CUTS = 0.10, (0.05, 0.10, 0.20)  # built-up share of the basin, Land Cover Map 2015
POWERS = (0.0, 1.0, 2.0, 4.0)
LANDS = ("grass", "fields")
LIME = np.array([n in ("chalk", "limestone") for n in rivers.RECORDED])


def cleared(note: dict) -> bool:
    """Marked by the archive as natural, or of the UK Benchmark Network."""
    return note.get("factors-affecting-runoff") == "N" or bool(note.get("benchmark"))


def fit_to_test(note: dict, cut: float = CUT) -> bool:
    """Is a gauge fit to test ground without people? By facts of its basin alone. A code other than N is a change by people; no code says nothing.
    Where no built-up share is given, only a gauge marked natural is kept."""
    built, code = note.get("lcm2015-built-up-areas"), note.get("factors-affecting-runoff") or ""
    return code in ("", "N") and (cleared(note) if built is None else float(built) < cut)


def sets_of(notes: list[dict]) -> dict[str, np.ndarray]:
    out = {"all": np.ones(len(notes), bool)} | {f"built under {c:.0%}": np.array([fit_to_test(n, c) for n in notes]) for c in CUTS}
    clear = np.array([cleared(n) for n in notes])
    return out | {f"built under {c:.0%}, marked natural": out[f"built under {c:.0%}"] & clear for c in CUTS} | {"left out": ~out[f"built under {CUT:.0%}"]}


def basins():
    """Gauges, months over their mean, notes, rain and main rock."""
    z, (ids, real) = np.load(ot.OUT / "basins.npz"), er.rivers_of("build")
    if list(z["id"]) != ids:
        raise ValueError("other basins")
    notes = json.loads(ot.NOTES.read_text())
    return ids, real, [notes[i] for i in ids], z["rain"], z["rock"]


def count() -> None:
    *_, notes, rain, rock = basins()
    crop = np.array([float(n.get("lcm2015-cropland") or 0) for n in notes])
    print("codes", {c or "none": sum((n["factors-affecting-runoff"] or "") == c for n in notes) for c in {n["factors-affecting-runoff"] or "" for n in notes}}, "benchmark", sum(bool(n["benchmark"]) for n in notes), "no share given", sum(n["lcm2015-built-up-areas"] is None for n in notes))
    for name, on in sets_of(notes).items():
        print(f"{name:36s}{on.sum():4d}: under 800 mm {(on & (rain < 800)).sum()}, to 1500 {(on & (rain >= 800) & (rain < 1500)).sum()}, over {(on & (rain >= 1500)).sum()}; by rock {[int((on & (rock == j)).sum()) for j in range(4)]}; "
              f"over a fifth crops, off chalk and lime, so perhaps drained {(on & (crop > 0.2) & (rock > 1)).sum()}")


def test_gauges() -> None:
    """How many test gauges the built-up share would keep, by rain. The share alone is fetched, no note and no flow. Git ignores the copy; it goes with the others by 22 January 2027."""
    import csv
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    kept = er.FLOWS / "built_test.json"
    ids = [r["id"] for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open()) if r["part"] == "test"]

    def share(i):
        url = f"https://nrfaapps.ceh.ac.uk/nrfa/ws/station-info?format=json-object&fields=lcm2015-built-up-areas&station={i}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client"}), timeout=60) as r:
            return json.load(r)["data"][0]

    if not kept.exists():
        with ThreadPoolExecutor(3) as ex:
            kept.write_text(json.dumps(dict(zip(ids, ex.map(share, ids), strict=True))))
    built, d = json.loads(kept.read_text()), np.load(er.BASINS)
    km2, pr = d["km2"].astype(float), np.nan_to_num(d["pr"].astype(float)).sum(1)
    rain = {str(int(i)): v for i, v in zip(d["id"], km2 @ pr / (km2 @ (pr > 0)), strict=True)}
    b, wet = np.array([np.nan if (v := built[i].get("lcm2015-built-up-areas")) is None else float(v) for i in ids]), np.array([rain.get(i, np.nan) for i in ids])
    print(f"{len(ids)} test gauges, {np.isnan(b).sum()} with no share given, {np.isnan(wet).sum()} with no basin")
    for c in CUTS:
        on = b < c
        print(f"  built under {c:.0%}: {on.sum()}; under 800 mm {(on & (wet < 800)).sum()} of {(wet < 800).sum()}, to 1500 {(on & (wet >= 800) & (wet < 1500)).sum()}, over {(on & (wet >= 1500)).sum()}")


def leaves(what) -> None:
    """The months that leave the soil under one land with rain passing to one power, each square scaled to the map's year; by basin and rock."""
    import numba as nb

    nb.set_num_threads(1)
    land, power = what
    ids, w, _, _, (tas, pr, pet), years, whole, rock = ot.ground()
    v = rivers.soil_runoff(tas, pr, pet * (ot.thirst(ids, w) if land == "fields" else 1), years=years, passes=power)
    s = rivers.to_year(v, whole)
    np.savez(OUT / f"{land}_{power:.0f}.npz", scaled=np.stack([w[:, rock == j] @ s[rock == j] for j in range(4)], 1), bare=np.stack([w[:, rock == j] @ v[rock == j] for j in range(4)], 1))


def soil() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(leaves, [(s, p) for s in LANDS for p in POWERS]))


def line(made, real, on) -> str:
    m, s = ot.far(made[on] / made[on].mean(1, keepdims=True), real[on])
    return f"months {np.median(m):.3f}, winter over summer {np.median(s):.2f}, within 1.5 {np.mean(s <= 1.5):.0%}"


def score() -> None:
    import rivers_data as rd

    ids, real, notes, rain, _ = basins()
    n, sets, area = rd.network(), sets_of(notes), np.array([int(i) // 1000 for i in ids])

    class Data:
        part, file = "build", staticmethod(lambda name: ROOT / "checks/data" / name)

    g, at, given = rd.gauges(Data, n, "build")
    on_map = {str(int(i)): k for k, i in enumerate(g["id"])}
    k = np.array([on_map.get(i, -1) for i in ids])
    print(f"{given} gauges, {len(at)} on the map, {(k >= 0).sum()} of the {len(ids)} with a basin")
    flow, engine = np.where((k >= 0)[:, None], n.flow[at[k]], np.nan), np.load(ot.OUT / "grass_45-days.npz")
    ratio, swing = n.mean[at[k]] / g["mean_q"][k], g["djf_q"][k] / g["jja_q"][k]
    sums = engine["bare"].sum(1) / (rd.months("build", ids).mean(1) * 86400 * 365.25 / g["area_km2"][k] / 1000)
    miss = {"the map": ot.far(flow / flow.mean(1, keepdims=True), real)[0], "the engine": ot.far(engine["scaled"] / engine["scaled"].mean(1, keepdims=True), real)[0]}
    rains = {"all rain": rain > 0, "under 800 mm": rain < 800, "800 to 1500": (rain >= 800) & (rain < 1500), "over 1500": rain >= 1500}
    for name, on in sets.items():
        for wet, r in rains.items():
            s = on & r & (k >= 0)
            if s.sum() < 5:
                print(f"{name}, {wet}: {s.sum()} rivers, too few")
                continue
            same = np.broadcast_to(np.median(real[s], 0), real.shape)
            f = er.factor(er.swing(flow[s]), swing[s])
            print(f"{name}, {wet}: {s.sum()} rivers in {len(set(area[s]))} areas")
            print(f"  3.2, the map      months {np.median(miss['the map'][s]):.3f}, winter over summer {np.median(f):.2f}, within 1.5 {np.mean(f <= 1.5):.0%}\n  3.16, the engine  {line(engine['scaled'], real, s)}\n  same year for all {line(same, real, s)}")
            print("  year over measured, middle, within a tenth, within 2: " + "; ".join(f"{t} {np.median(v[s]):.2f}, {np.mean(er.factor(v[s], 1) <= 1.1):.0%}, {np.mean(er.factor(v[s], 1) <= 2):.0%}" for t, v in (("the map", ratio), ("the engine", sums))))
    kept = sets[f"built under {CUT:.0%}"]
    rng = np.random.default_rng(1)
    for t, m in miss.items():
        chance = [np.median(m[rng.permutation(len(m))[: kept.sum()]]) for _ in range(4000)]
        print(f"{t}: months {np.median(m):.3f} on all, {np.median(m[kept]):.3f} kept; as many left out by chance, 90 %: {np.percentile(chance, [5, 95]).round(3).tolist()}")


def fitted(v, real, on) -> np.ndarray:
    """Shares and log days, by river_refit.fit, to months and seasons."""
    from river_refit import fit

    whole = v.sum(1)[on]
    return fit(whole, v[on].sum(2) / whole.sum(1, keepdims=True), real[on], LIME, ("months", "seasons"))


def made_by(p, v) -> np.ndarray:
    from river_months import flow

    whole = v.sum(1)
    return flow(p, whole, v.sum(2) / whole.sum(1, keepdims=True), LIME)


def redrawn(job) -> tuple[float, float]:
    v, real, at = job
    p = fitted(v, real, at)
    return float(np.exp(p[-1])), waiting(p, v)


def waiting(p, v) -> float:
    """The share of the water that waits, mean over all the rivers given."""
    by = v.sum(2)
    return float((by / by.sum(1, keepdims=True) @ p[:4]).mean())


def refit() -> None:
    ids, real, notes, *_ = basins()
    sets, area = sets_of(notes), np.array([int(i) // 1000 for i in ids])
    v = np.load(OUT / "grass_0.npz")["scaled"]
    print("RIVER MAP'S RULE. In use:", rivers.RECORDED, rivers.RECORDED_DAYS, f"days; {waiting(np.array(list(rivers.RECORDED.values())), v):.2f} of the water waits, mean of the 195")
    rng, names = np.random.default_rng(1), np.unique(area)
    with ProcessPoolExecutor(3) as ex:
        for name, on in sets.items():
            if name == "left out":
                continue
            p = fitted(v, real, on)
            jobs = [(v, real, np.concatenate([np.flatnonzero(on & (area == a)) for a in rng.choice(names, len(names))])) for _ in range(200)]
            days, held = np.array(list(ex.map(redrawn, jobs, chunksize=10))).T
            print(f"  {name:36s}{on.sum():4d}: shares {p[:4].round(2).tolist()}, {np.exp(p[4]):.0f} days ({np.percentile(days, 5):.0f} to {np.percentile(days, 95):.0f}); {waiting(p, v):.2f} waits ({np.percentile(held, 5):.2f} to {np.percentile(held, 95):.2f}); on the kept: {line(made_by(p, v), real, sets[f'built under {CUT:.0%}'])}")


def passing() -> None:
    ids, real, notes, *_ = basins()
    sets, area = sets_of(notes), np.array([int(i) // 1000 for i in ids])
    print("PASSING RAIN, by the power of the soil's fullness; 0 is none. Months, middle river")
    kept, basin = f"built under {CUT:.0%}", np.unique(area)
    for land in LANDS:
        for power in POWERS:
            z = np.load(OUT / f"{land}_{power:.0f}.npz")
            v, told = z["scaled"], []
            for name in ("all", kept):
                on, out = sets[name], np.zeros_like(real)
                for i in range(6):
                    left = np.isin(area, basin[i::6])
                    out[left] = made_by(fitted(v, real, on & ~left), v[left])
                told.append(f"{name}: 45 days {line(ot.even_wait(v.sum(1), 45.0), real, on)}; map's rule fitted anew, areas left out {line(out, real, on)}")
            print(f"  {land}, power {power:.0f}\n    " + "\n    ".join(told))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"count": count, "test_gauges": test_gauges, "soil": soil, "score": score, "refit": refit, "passing": passing}[sys.argv[1]]()
