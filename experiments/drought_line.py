"""Growth falling in a straight line with the shortage of water: its slopes from half the ring places, judged on the rest (drought_line.yaml).

uv run --with-editable WEALD python experiments/drought_line.py fit RINGS.csv [EVAPORATION]                 writes the two ends beside this file; opens the fitting half alone
uv run --with-editable WEALD python experiments/drought_line.py judge RINGS.csv [EVAPORATION]
uv run --with-editable WEALD python experiments/drought_line.py ranges AIR.npz STANDS.csv [EVAPORATION]
EVAPORATION is warmth, Thornthwaite's of each year; runs, as a warmth run of wold hands the trees: Thornthwaite's average month swung by Penman-Monteith's years; or sun,
Penman-Monteith's own evaporation of each year, as a run on FAO-56 evaporation hands the trees (drought_line_sun.yaml)."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from drought_judges import BEFORE, DRIEST, LEAST_LOSS, LEAST_SHORT, LEAST_TREES, grows, index, limits, ours_to_read, stands_at

from wold.sources import Raw, records
from wold.sources.climate import thornthwaite

HERE = Path(__file__)
ENDS = {"warmth": HERE.with_name("drought_line_ends.yaml"), "runs": HERE.with_name("drought_line_ends_runs.yaml"), "sun": HERE.with_name("drought_line_ends_sun.yaml")}
COUNTED, LENT = ("oak", "beech", "pine"), ("elm", "lime", "hazel", "birch")
STORE, BASE = 170.0, (1971, 2010)  # mm; the years whose average the swings are of


def line(b, short):
    return np.maximum(1 - b * short, 0)


def evaporation(form, warmth, penman, base):
    """Of (..., years, 12): `warmth` itself; `penman` itself, for sun, which is its own average over `base` (years, yes or no) swung as its years swing; or, for runs, the average of `warmth` swung as `penman` swings about its own."""
    if form == "warmth":
        return warmth
    if form == "sun":
        return penman
    if form != "runs":
        raise ValueError(f"evaporation is warmth, runs or sun, not {form!r}")
    mean = lambda a: a[..., base, :].mean(-2, keepdims=True)  # noqa: E731
    return mean(warmth) * penman / np.maximum(mean(penman), 1e-9)


def places(path, halves, form="warmth"):
    """Each place and kind of these halves: growth in each year over the five before, the shortage in that year and in those, the graded curve's loss, and which years are the driest tenth and the worst."""
    half = {r["place"]: r["half"] for r in csv.DictReader(open(HERE.with_name("drought_line_deal.csv")))}
    rows, where = defaultdict(dict), {}
    for r in ours_to_read(path):
        if half[r["place"]] in halves and int(r["trees"]) >= LEAST_TREES and r["kind"] in COUNTED + LENT:
            rows[r["kind"], r["place"]][int(r["year"])] = float(r["grew"])
            where[r["place"]] = float(r["lat"]), float(r["lon"])
    raw, now = Raw.default(), limits()["as now"]
    for (kind, place), count in rows.items():
        if half[place] == "fresh":
            del count[max(count)]
        lat, lon = where[place]
        c = records.terraclimate(raw, lon, lat)
        at = {int(y): n for n, y in enumerate(c["years"]) if n}
        pet = evaporation(form, thornthwaite(c["tas"], np.full(len(c["tas"]), lat)), c["pet"], (c["years"] >= BASE[0]) & (c["years"] <= BASE[1]))
        i = index(c["pr"][None], pet[None], c["tas"][None], STORE, kind != "pine")[0]
        ys = [y for y in count if y in at and all(b in count and b in at for b in range(y - BEFORE, y))]
        if not ys:
            continue
        k = np.array([at[y] for y in ys])
        before = k[:, None] - np.arange(1, BEFORE + 1)
        g = grows(i, now[kind], "graded")
        out = {"kind": kind, "place": place, "half": half[place], "lat": lat, "lon": lon, "years": np.array(ys), "lost": 1 - np.array([count[y] / np.mean([count[b] for b in range(y - BEFORE, y)]) for y in ys]),
               "short": 1 - i[k], "shorts": 1 - i[before], "graded": 1 - g[k] / np.maximum(g[before].mean(1), 1e-9)}
        n = max(1, round(DRIEST * len(ys)))
        out["dry"], out["worst"] = np.argsort(-out["short"], kind="stable")[:n], np.argsort(-out["lost"], kind="stable")[:n]
        out["is_dry"] = out["short"][out["dry"]].mean() >= LEAST_SHORT
        yield out


def ours(p, b, on):
    return 1 - line(b, p["short"][on]) / np.maximum(line(b, p["shorts"][on]).mean(1), 1e-9)


def fit(path, form="warmth"):
    got = [p for p in places(path, ("fit",), form) if p["is_dry"]]
    ends = {}
    for kind in COUNTED:
        own = [p for p in got if p["kind"] == kind]
        slopes = {}
        for end, which in (("kind", "dry"), ("hard", "worst")):
            each = []
            for p in own:
                lost, s, s0 = p["lost"][p[which]].mean(), p["short"][p["dry"]].mean(), p["shorts"][p["dry"]].mean()
                each.append(lost / (s - s0 + lost * s0))
            slopes[end] = float(np.round(np.median(each), 2))
            print(f"{kind} {end} end: b {slopes[end]:.2f}, the middle half of {len(own)} places {np.quantile(each, 0.25):.2f} to {np.quantile(each, 0.75):.2f}; growth nil at a shortage of {1 / slopes[end]:.2f}")
        ends[kind] = slopes
    flat = {k: float(np.round(np.median([p["lost"][p["dry"]].mean() for p in got if p["kind"] == k]), 3)) for k in COUNTED}
    lent = {"kind": min(v["kind"] for v in ends.values()), "hard": max(v["hard"] for v in ends.values())}
    ENDS[form].write_text(f"# Written by drought_line.py fit, from the fitting half; evaporation by {form}\n" + yaml.safe_dump({"slopes": ends, "lent": lent, "flat loss": flat}, sort_keys=False))
    print("lent to", ", ".join(LENT), lent, "; flat loss", flat)


def near(a, b):
    a, b = max(a, LEAST_LOSS), max(b, LEAST_LOSS)
    return b / 2 <= a <= 2 * b


def judge(path, form="warmth"):
    e = yaml.safe_load(ENDS[form].read_text())
    got = list(places(path, ("judge", "fresh"), form))
    fails, worse, mid = defaultdict(set), set(), lambda v: float(np.median(v))
    for kind in COUNTED:
        b = e["slopes"][kind]
        own = [p for p in got if p["kind"] == kind and p["half"] == "judge" and p["is_dry"]]
        for end, which in (("kind", "dry"), ("hard", "worst")):
            counted, model = [p["lost"][p[which]].mean() for p in own], [ours(p, b[end], p["dry"]).mean() for p in own]
            ok = near(mid(model), mid(counted))
            if not ok:
                fails[kind].add(1)
            apart = np.mean([not near(m, c) for m, c in zip(model, counted, strict=True)])
            print(f"1 {kind} {end} end, {len(own)} places: counted {mid(counted):.2f}, ours {mid(model):.2f}{'' if ok else '; FAILS'}; by place {apart:.0%} outside half to twice")
        old = [(p, np.nonzero(p["years"] == 1976)[0]) for p in got if p["kind"] == kind and p["half"] == "judge" and p["lat"] > 48 and p["lon"] < 16]
        old = [(p, on) for p, on in old if len(on)]
        if len(old) >= 3:
            counted, kind_end, hard, graded = (mid([f(p, on) for p, on in old]) for f in (lambda p, on: p["lost"][on][0], lambda p, on: ours(p, b["kind"], on)[0], lambda p, on: ours(p, b["hard"], on)[0], lambda p, on: p["graded"][on][0]))  # noqa: B023
            ok = near(hard, counted)
            if not ok:
                fails[kind].add(2)
            print(f"2 {kind} 1976, {len(old)} places: counted {counted:.2f}, hard end {hard:.2f}{'' if ok else '; FAILS'}, kind end {kind_end:.2f}, graded {graded:.2f}")
        else:
            print(f"2 {kind} 1976: {len(old)} places, told only")
        lost = np.concatenate([p["lost"][p["dry"]] for p in own])
        miss = {n: np.abs(np.concatenate([f(p) for p in own]) - lost).mean() for n, f in {"kind end": lambda p: ours(p, b["kind"], p["dry"]), "hard end": lambda p: ours(p, b["hard"], p["dry"]), "one flat loss": lambda p: np.full(len(p["dry"]), e["flat loss"][kind]), "graded": lambda p: p["graded"][p["dry"]]}.items()}  # noqa: B023
        if miss["kind end"] >= miss["graded"]:
            worse.add(kind)
        print(f"3, 4 {kind}, {len(lost)} dry years, mean miss: " + ", ".join(f"{n} {v:.3f}" for n, v in miss.items()) + f"; {'earns its shortage' if miss['kind end'] < miss['one flat loss'] else 'that a worse shortage takes more is NOT shown'}{'; NO BETTER THAN GRADED' if kind in worse else ''}")
    for kind in (*COUNTED, "birch"):
        own = [p for p in got if p["kind"] == kind and p["half"] == "fresh"]
        dry = [p for p in own if p["is_dry"]]
        if not dry:
            print(f"6 {kind}, fresh: {len(own)} places, none dry by our index")
            continue
        b = e["slopes"].get(kind, e["lent"])
        counted, low, high = mid([p["lost"][p["dry"]].mean() for p in dry]), mid([ours(p, b["kind"], p["dry"]).mean() for p in dry]), mid([ours(p, b["hard"], p["dry"]).mean() for p in dry])
        ok = low / 2 <= counted <= 2 * high if kind == "birch" else near(low, counted) or near(high, counted)
        if not ok and kind in ("oak", "beech"):
            fails[kind].add(6)
        print(f"6 {kind}, fresh: {len(dry)} dry places of {len(own)}; counted {counted:.2f} ({', '.join(f'{p['lost'][p['dry']].mean():.2f}' for p in dry)}), ours {low:.2f} to {high:.2f}{'' if ok else '; FAILS'}; worst tenth {mid([p['lost'][p['worst']].mean() for p in dry]):.2f}")
    print("kinds without a slope of their own:", {k: sorted(v) for k, v in fails.items()} or "none", f"; no better than graded: {sorted(worse) or 'none'}; THE LINE {'IS OUT' if len(fails) >= 2 or len(worse) >= 2 else 'STANDS so far, but for the ranges'}")


def ranges(path, stands, form="warmth"):
    e = yaml.safe_load(ENDS[form].read_text())
    for kind, pr, tas, lat, _, penman in stands_at(path, stands):
        b = e["slopes"].get(kind) or (e["lent"] if kind in LENT else None)
        if b is None:
            continue
        thorn = np.stack([thornthwaite(tas[:, y], lat) for y in range(tas.shape[1])], 1)
        thorn = evaporation(form, thorn, penman, np.full(tas.shape[1], True))
        s = {q: 1 - index(pr, thorn, tas, q, kind != "pine")[:, 1:] for q in (STORE, 240.0)}
        for end, v in b.items():
            over = [((line(v, s[q]) < 0.25).mean(1) > 1 / 3).mean() for q in s]
            print(f"5 {kind} {end} end, {len(pr)} nodes: growth under a quarter in over a third of years at {over[0]:.0%} on 170 mm, {over[1]:.0%} on 240{'; REFUSED' if min(over) > 0.25 and end == 'hard' else ''}")


if __name__ == "__main__":
    {"fit": fit, "judge": judge, "ranges": ranges}[sys.argv[1]](*sys.argv[2:])
