"""Ash's own drought slope on evaporation by the sun, from the two ring places of the fitting half (drought_ash.yaml).

uv run --with-editable WEALD python experiments/drought_ash.py get CACHE               the fitting half's open ring files, rebuilt as drought_line_sun.yaml has them; no ash is read
uv run --with-editable WEALD python experiments/drought_ash.py check CACHE             oak's and beech's hard ends, which must come back; and what two places can tell
uv run --with-editable WEALD python experiments/drought_ash.py ash CACHE RINGS.csv     ash's slope, its range, and ash beside oak and beech in Berlin"""

import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import drought_line
import numpy as np
import yaml
from drought_birch import slopes
from drought_judges import BEFORE, DRIEST, LEAST_TREES, ours_to_read
from drought_line import ENDS, HERE, places

from wold.sources import Raw, records

BANK = "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/europe/{}-rwl-noaa.txt"
KINDS = {"QURO": "oak", "QUPE": "oak", "QUSP": "oak", "FASY": "beech", "PISY": "pine", "FREX": "ash"}
ASH = {"DEU305": ("DEU305", "DEU313"), "CHE601": ("CHE601",)}  # place: its files, as the librarian pooled them
COLUMNS = ("country", "place", "kind", "trees", "lat", "lon", "year", "grew")
DRAWS = 2000


def fitting():
    return sorted(r["place"] for r in csv.DictReader(open(HERE.with_name("drought_line_deal.csv"))) if r["half"] == "fit")


def fetch(code, cache):
    import requests

    out = cache / f"{code}.txt"
    if not out.exists():
        r = requests.get(BANK.format(code.lower()), headers=records.AGENT, timeout=60)
        r.raise_for_status()
        out.write_bytes(r.content)
    return out


def head(path):
    text = path.read_text(encoding="latin1")
    at = lambda what: re.search(rf"{what}:\s*(\S+)", text).group(1)  # noqa: E731
    return KINDS.get(at("Tree_Species_Code")), float(at("Northernmost_Latitude")), float(at("Easternmost_Longitude")), text


def rings(text):
    """{year: widths, a core each} from 1956, nan where there is none."""
    lines = [ln.split("\t") for ln in text.splitlines() if ln.strip() and not ln.startswith("#")][1:]
    bad = ("", "NA", "nan", "-999", "-9999")
    return {int(float(p[0])): [np.nan if x.strip() in bad else float(x) for x in p[1:]] for p in lines if int(float(p[0])) >= 1956}


def longest(by_year):
    """(years, widths of (years, cores)) over the longest span with the same LEAST_TREES cores or more all through."""
    years = np.array(sorted(by_year))
    w = np.array([by_year[y] for y in years], float)
    there, best = np.isfinite(w), None
    for a in range(len(years)):
        for b in range(len(years) - 1, a + 9, -1):
            both = there[a : b + 1].all(0)
            if both.sum() >= LEAST_TREES:
                if best is None or b - a > best[1] - best[0]:
                    best = a, b, both
                break
    if best is None:
        return None
    a, b, both = best
    return years[a : b + 1], w[a : b + 1][:, both]


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


def lines(place, kind, lat, lon, years, w):
    return [(place[:3], place, kind, w.shape[1], lat, lon, int(y), float(g)) for y, g in zip(years, w.mean(1), strict=True)]


def get(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        files = dict(zip(fitting(), ex.map(lambda c: fetch(c, cache), fitting()), strict=True))
    fetch("DEU313", cache)
    rows, where, none = [], set(), []
    for place, f in files.items():
        kind, lat, lon, text = head(f)
        where.add((lat, lon))
        if kind in (None, "ash"):
            none.append(f"{place} {kind}")
            continue
        got = longest(rings(text))
        if got is None:
            none.append(f"{place} no span")
            continue
        rows += lines(place, kind, lat, lon, *got)
    write(cache / "rebuilt.csv", rows)
    where |= {middle(cache, p)[:2] for p in ASH} | {(52.4629, 13.444), (47.1659, 8.4163)}
    raw = Raw.default()
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda p: air(raw, *p), {f"{a:.3f}_{b:.3f}": (a, b) for a, b in sorted(where)}.values()))  # one fetch a file name
    print(len(files), "fitting files; left out:", none, "; air at", len(where), "places")


def air(raw, lat, lon, tries=4):
    import requests

    for left in range(tries, 0, -1):
        try:
            return records.terraclimate(raw, lon, lat)
        except requests.exceptions.RequestException:
            if left == 1:
                raise
            time.sleep(5)


def middle(cache, place):
    """(lat, lon) of a place: the middle of its files'."""
    at = [head(Path(cache) / f"{c}.txt")[1:3] for c in ASH[place]]
    return tuple(round(float(v), 4) for v in np.mean(at, 0))


def check(cache):
    want = yaml.safe_load(ENDS["sun"].read_text())["slopes"]
    dry = [p for p in places(Path(cache) / "rebuilt.csv", ("fit",), "sun") if p["is_dry"]]
    each = {k: np.array([slopes(p) for p in dry if p["kind"] == k]) for k in want}
    off = []
    for k, v in each.items():
        got = [float(x) for x in np.round(np.median(v, 0), 2)]
        print(f"{k}: {len(v)} dry places, kind and hard end {got}, recorded {list(want[k].values())}", "as recorded" if got == list(want[k].values()) else "NOT AS RECORDED")
        if got[1] != want[k]["hard"]:
            off.append(k)
    if off:
        raise SystemExit(f"hard ends not as recorded: {off}; no ash is to be read on this rebuild")
    rng = np.random.default_rng(0)
    for k, v in each.items():
        two = v[:, 1][np.array([rng.choice(len(v), 2, replace=False) for _ in range(DRAWS)])]
        mid = two.mean(1)
        print(f"two {k} places: hard end {np.quantile(mid, 0.05):.2f} to {np.quantile(mid, 0.95):.2f} nine in ten; the gap between them {np.median(np.abs(two[:, 0] - two[:, 1])):.2f} at the middle; "
              f"both under beech's {want['beech']['hard']} {np.mean(two.max(1) < want['beech']['hard']):.0%}")


def regrown(p, years, w):
    """The place with its loss worked again from these trees' widths."""
    grew = dict(zip(years.tolist(), w.mean(1).tolist(), strict=True))
    lost = 1 - np.array([grew[y] / np.mean([grew[b] for b in range(y - BEFORE, y)]) for y in p["years"].tolist()])
    n = max(1, round(DRIEST * len(lost)))
    return p | {"lost": lost, "worst": np.argsort(-lost, kind="stable")[:n]}


def ash(cache, path):
    cache = Path(cache)
    half = {r["place"]: r["half"] for r in csv.DictReader(open(HERE.with_name("drought_line_deal.csv")))}
    if {half[p] for p in ASH} != {"fit"}:
        raise ValueError("an ash place is not of the fitting half")
    drought_line.LENT = (*drought_line.LENT, "ash")
    trees, rows = {}, []
    for place, codes in ASH.items():
        whole = [rings(head(cache / f"{c}.txt")[3]) for c in codes]
        if {head(cache / f"{c}.txt")[0] for c in codes} != {"ash"}:
            raise ValueError(f"{place}: not all its files are ash")
        wide = [len(next(iter(w.values()))) for w in whole]
        pooled = {y: sum((w.get(y, [np.nan] * n) for w, n in zip(whole, wide, strict=True)), []) for y in sorted(set().union(*whole))}
        trees[place] = longest(pooled)
        rows += lines(place, "ash", *middle(cache, place), *trees[place])
    write(cache / "ash.csv", rows)
    rng, hard = np.random.default_rng(0), {}
    for p in places(cache / "ash.csv", ("fit",), "sun"):
        years, w = trees[p["place"]]
        print(f"ash at {p['place']}: {w.shape[1]} trees, {years[0]} to {years[-1]}, {len(p['years'])} counted years; dry years {p['years'][p['dry']].tolist()}, short by {p['short'][p['dry']].mean():.2f}"
              f" for {p['shorts'][p['dry']].mean():.2f} before; lost {p['lost'][p['dry']].mean():.2f} in them, {p['lost'][p['worst']].mean():.2f} in its worst {p['years'][p['worst']].tolist()}{'' if p['is_dry'] else '; NOT DRY by our index, out of the fit'}")
        draw = np.array([slopes(regrown(p, years, w[:, rng.integers(0, w.shape[1], w.shape[1])])) for _ in range(DRAWS)])
        b = slopes(p)
        for i, end in enumerate(("kind", "hard")):
            print(f"  {end} end {b[i]:.2f}, trees drawn again {np.quantile(draw[:, i], 0.025):.2f} to {np.quantile(draw[:, i], 0.975):.2f}")
        if p["is_dry"]:
            hard[p["place"]] = b, draw
    if hard:
        b = np.median([v[0] for v in hard.values()], 0)
        lo, hi = (pick([np.quantile(v[1], q, 0) for v in hard.values()], 0) for pick, q in ((np.min, 0.025), (np.max, 0.975)))
        beech = yaml.safe_load(ENDS["sun"].read_text())["slopes"]["beech"]["hard"]
        print(f"ash, {len(hard)} dry places: kind end {b[0]:.2f} ({lo[0]:.2f} to {hi[0]:.2f}), hard end {b[1]:.2f} ({lo[1]:.2f} to {hi[1]:.2f}); each place left out in turn is the other alone; "
              f"beech's {beech} is {'INSIDE: the loan stands' if lo[1] <= beech <= hi[1] else 'outside'}")
    near = [r for r in ours_to_read(path) if r["place"] in ASH and half[r["place"]] == "fit" and r["kind"] in ("ash", "oak", "beech")]
    write(cache / "beside.csv", [[r[c] for c in COLUMNS] for r in near])
    print("\nthe librarian's file, at the same places:")
    for p in places(cache / "beside.csv", ("fit",), "sun"):
        b = slopes(p)
        on = dict(zip(p["years"].tolist(), p["lost"].tolist(), strict=True))
        print(f"  {p['kind']} at {p['place']}: {len(p['years'])} counted years; kind end {b[0]:.2f}, hard end {b[1]:.2f}; lost in its own dry years " + ", ".join(f"{y} {on[y]:.2f}" for y in sorted(p["years"][p["dry"]].tolist())))


if __name__ == "__main__":
    {"get": get, "check": check, "ash": ash}[sys.argv[1]](*sys.argv[2:])
