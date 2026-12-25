"""The drought rule's two shapes and five sets of limits against tree rings in dry years and against where kinds stand in Europe (drought_judges.yaml).

uv run --with-editable WEALD python experiments/drought_judges.py check                      seconds; no data
uv run --with-editable WEALD python experiments/drought_judges.py rings RINGS.csv            place, kind, trees, lat, lon, year, grew; or with dry and usual in place of year
uv run --with-editable WEALD python experiments/drought_judges.py air OUT.npz                TerraClimate over Europe, one node in six each way, 1990 to 2020; some 140 MB read
uv run --with-editable WEALD python experiments/drought_judges.py ranges AIR.npz STANDS.csv  kind, lat, lon"""

import csv
import sys
from collections import defaultdict

import numpy as np
from weald.processes import rates, water
from weald.taxa.library import load

from wold.sources import Raw, records

STORES, JUDGE = (90.0, 170.0, 240.0), 170.0
CLASSES = (0.08, 0.16, 0.25, 0.33, 0.37)
KINDS = ("beech", "oak", "lime", "pine", "elm", "birch", "ash", "hazel")
RULE = ("beech", "oak", "lime", "pine")  # the kinds that can put an arm out
LEAST_TREES, BEFORE, DRIEST, LEAST_LOSS = 10, 5, 0.1, 0.05
LEAF = np.isin(np.arange(12), range(3, 10))  # April to October
SHAPES = {"gate": lambda s: np.sqrt(np.clip(1 - s, 0, 1)), "graded": lambda s: 1 / (1 + (s / rates.DROUGHT_HALF) ** rates.DROUGHT_N)}
EUROPE = (35.0, 71.0, -11.0, 32.0)
FIRST, LAST, SKIP = 1990, 2020, 6


def limits():
    lib = load()
    now = {k: float(np.asarray(lib.value("kdrtol"))[list(lib.names).index(k)]) for k in KINDS}
    move = lambda k, by: CLASSES[min(max(int(np.argmin(np.abs(np.array(CLASSES) - now[k]))) + by, 0), 4)]  # noqa: E731
    return {"as now": now, "all one down": {k: move(k, -1) for k in now}, "all one up": {k: move(k, 1) for k in now}, "elm up": now | {"elm": move("elm", 1)}, "lime down": now | {"lime": move("lime", -1)}}


def index(pr, pet, tas, store, leaf):
    """weald's water.forclim_bucket by year, (places, years) from (places, years, 12); with `leaf` only April to October count. The first year is nan: each is run after the one before."""
    out = np.full(pr.shape[:2], np.nan)
    for y in range(1, pr.shape[1]):
        w, snow = np.full(len(pr), float(store)), 0.0
        for k in (y - 1, y):
            e_sum = d_sum = 0.0
            for m in range(12):
                p, t = pr[:, k, m], tas[:, k, m]
                caught = water.TM_ICPT * p
                white = (p - caught) * np.clip((water.T_RAIN - t) / (water.T_RAIN - water.T_SNOW), 0, 1)
                melt = np.minimum(water.thaw(t, 0.0, "forclim", np), snow)
                snow = snow + white - melt
                d = np.maximum(pet[:, k, m] - caught, 0)
                e = np.minimum(water.TM_CW * w / store, d)
                w = np.clip(w + p - caught - white + melt - e, 0, store)
                on = (t >= water.TM_DTT) & (LEAF[m] or not leaf)
                e_sum, d_sum = e_sum + e * on, d_sum + d * on
        out[:, y] = np.where(d_sum > 0, e_sum / np.maximum(d_sum, 1e-9), 1.0)
    return out


def grows(i, limit, shape):
    """Growth beside the best, by weald's square root of the product of its factors, warmth and light held."""
    return np.sqrt(SHAPES[shape]((1 - i) / limit))


def span(text):
    return [y for part in str(text).split(";") for a, _, b in [part.strip().partition("-")] for y in range(int(a), int(b or a) + 1)]


def tell(kept, sets, stopped):
    """R1 and R2. `kept`: (kind, place) to the counted loss and, by arm and store, the modelled one; `stopped`: by set, the places the gate calls nil and those of them where trees grew over half."""
    out = set()
    for s in sets:
        for shape in SHAPES:
            for kind in KINDS:
                own = [v for (k, _), v in kept.items() if k == kind]
                if not own:
                    continue
                count = np.maximum([v["counted"] for v in own], LEAST_LOSS)
                ours = {store: np.array([v[s, shape, store] for v in own]) for store in STORES}
                far = (ours[JUDGE] > 2 * count) | (ours[JUDGE] < count / 2)
                bad = len(own) >= 3 and far.mean() > 0.5
                if bad and kind in RULE:
                    out.add((s, shape))
                print(f"{s:13s} {shape:6s} {kind:6s} {len(own)} places; counted {np.median(count):.2f}, ours {', '.join(f'{np.median(ours[q]):.2f}' for q in STORES)} at 90, 170, 240 mm; {far.sum()} outside half to twice{'; REFUSED' if bad else '' if len(own) >= 3 else '; told only'}")
        nil, grew = stopped[s]
        print(f"{s:13s} gate   calls some counted year nil at {nil} places, and there trees grew over half their usual at {grew}{'; THE FULL STOP IS REFUSED' if nil and grew > nil / 2 else ''}")
    print("out by R1:", sorted(out) or "none")


def rings(path):
    rows = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if int(r["trees"]) >= LEAST_TREES and r["kind"] in KINDS:
            rows[r["kind"], r["place"]].append(r)
    raw, sets = Raw.default(), limits()
    kept, nil, grew = {}, defaultdict(set), defaultdict(set)
    for (kind, place), own in rows.items():
        c = records.terraclimate(raw, float(own[0]["lon"]), float(own[0]["lat"]))
        years = list(c["years"])
        thorn = np.stack([water.thornthwaite(t[None], np.array([float(own[0]["lat"])]))[0] for t in c["tas"]])
        i = {q: index(c["pr"][None], thorn[None], c["tas"][None], q, kind != "pine")[0] for q in STORES}
        if "year" in own[0]:
            count = {int(r["year"]): float(r["grew"]) for r in own}
            can = [y for y in count if y in years and all(b in count and b in years[1:] for b in range(y - BEFORE, y))]
            dry = sorted(can, key=lambda y: i[JUDGE][years.index(y)])[: max(1, round(DRIEST * len(can)))] if can else []
            pairs = [([y], list(range(y - BEFORE, y)), count[y] / np.mean([count[b] for b in range(y - BEFORE, y)])) for y in dry]
        else:
            pairs = [(span(r["dry"]), span(r["usual"]), float(r["grew"])) for r in own]
            few = np.nanquantile(i[JUDGE], 2 * DRIEST)
            pairs = [p for p in pairs if min(p[0] + p[1]) in years[1:] and i[JUDGE][[years.index(y) for y in p[0]]].min() <= few]
        if not pairs:
            print(f"{kind} at {place}: no dry year by the index among those counted; left out")
            continue
        mean = lambda q, limit, shape, ys: grows(i[q][[years.index(y) for y in ys]], limit, shape).mean()  # noqa: B023, E731
        kept[kind, place] = {"counted": np.mean([1 - g for *_, g in pairs])} | {(s, shape, q): np.mean([1 - mean(q, v[kind], shape, d) / max(mean(q, v[kind], shape, u), 1e-9) for d, u, _ in pairs]) for s, v in sets.items() for shape in SHAPES for q in STORES}
        for s, v in sets.items():
            stop = [g for d, _, g in pairs if mean(JUDGE, v[kind], "gate", d) == 0]
            if stop:
                nil[s].add((kind, place))
                if np.mean(stop) > 0.5:
                    grew[s].add((kind, place))
    tell(kept, sets, {s: (len(nil[s]), len(grew[s])) for s in sets})


def air(path):
    import requests

    lats, lons, _ = records._axes()
    i, j = (np.nonzero((a >= lo) & (a <= hi))[0] for a, lo, hi in ((lats, *EUROPE[:2]), (lons, *EUROPE[2:])))
    out = {"lat": lats[i[0] : i[-1] + 1 : SKIP], "lon": lons[j[0] : j[-1] + 1 : SKIP]}
    shape = (12, len(out["lat"]), len(out["lon"]))
    for v in ("ppt", "tmax", "tmin", "pet"):
        scale, offset, fill = records._packing(v)
        got = []
        for y in range(FIRST, LAST + 1):
            t = (y - records.FIRST_YEAR) * 12
            r = requests.get(f"{records.TERRACLIMATE.format(v)}.dods?{v}.{v}[{t}:1:{t + 11}][{i[0]}:{SKIP}:{i[-1]}][{j[0]}:{SKIP}:{j[-1]}]", headers=records.AGENT, timeout=120)
            r.raise_for_status()
            body = r.content.split(b"\nData:\n", 1)[1]
            n = int.from_bytes(body[:4], "big")
            assert n == np.prod(shape), (v, y, n)
            a = np.frombuffer(body, ">i4", n, 8).reshape(shape)
            got.append(np.where(a == fill, np.nan, a * scale + offset).astype("f4"))
        out[v] = np.stack(got)
        print(v, out[v].shape, f"{np.isfinite(out[v][0, 0]).mean():.0%} land", flush=True)
    np.savez_compressed(path, **out)


def ranges(path, stands):
    d, sets = np.load(path), limits()
    by = {k: np.moveaxis(d[k], (0, 1), (-2, -1)) for k in ("ppt", "tmax", "tmin")}  # (rows, columns, years, 12)
    near = defaultdict(set)
    for r in csv.DictReader(open(stands)):
        y, x = float(r["lat"]), float(r["lon"])
        a, b = int(np.abs(d["lat"] - y).argmin()), int(np.abs(d["lon"] - x).argmin())
        if r["kind"] in KINDS and abs(d["lat"][a] - y) < 1 / 48 and abs(d["lon"][b] - x) < 1 / 48:
            near[r["kind"]].add((a, b))
    for kind, at in near.items():
        a, b = np.array(sorted(at)).T
        pr, tas = by["ppt"][a, b], (by["tmax"][a, b] + by["tmin"][a, b]) / 2
        ok = np.isfinite(pr).all((1, 2)) & np.isfinite(tas).all((1, 2))
        pr, tas = pr[ok].astype(float), tas[ok].astype(float)
        thorn = np.stack([water.thornthwaite(tas[:, y], d["lat"][a][ok]) for y in range(tas.shape[1])], 1)
        i = {q: index(pr, thorn, tas, q, kind != "pine")[:, 1:] for q in STORES}
        for s, v in sets.items():
            over = {q: ((1 - i[q] >= v[kind]).mean(1) > 1 / 3).mean() for q in STORES}
            bad = over[170.0] > 0.25 and over[240.0] > 0.25
            print(f"{kind:6s} {s:13s} {ok.sum()} nodes where it stands; stopped in over a third of years at {', '.join(f'{over[q]:.0%}' for q in STORES)} of them on 90, 170, 240 mm{('; REFUSED' if kind in RULE else '; told only') if bad else ''}")


def check():
    r = np.random.default_rng(0)
    pr, tas = r.gamma(2, 30, (40, 6, 12)), 9 - 8 * np.cos(np.arange(12) / 12 * 2 * np.pi) + r.normal(0, 1, (40, 6, 12))
    pet = np.maximum(8 * tas, 0)
    i = index(pr, pet, tas, 170, False)
    assert np.allclose(i[:, 3], water.forclim_bucket(pr[:, 2:4], pet[:, 2:4], tas[:, 2:4], np.full(40, 170.0)))
    assert (index(pr, pet, tas, 170, True)[:, 1:] <= 1).all() and span("1976; 2003-2005") == [1976, 2003, 2004, 2005]
    assert grows(np.array([0.7]), 0.25, "gate") == 0 < grows(np.array([0.7]), 0.25, "graded")
    for s, v in limits().items():
        print(f"{s:13s}", v)


if __name__ == "__main__":
    {"check": check, "rings": rings, "air": air, "ranges": ranges}[sys.argv[1]](*sys.argv[2:])
