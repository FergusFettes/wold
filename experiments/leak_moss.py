"""Could a survey of bog mosses tell why deep peat thins with July, and do dry years stand in for July (leak_outsider.yaml, fifth round). No plant value is read.

uv run --with scikit-learn python experiments/leak_moss.py blur OUT KEPT COUNTRIES NAMES.zip SQUARES.csv    July as a mean of class within county, and the count of squares a verdict needs
uv run --with scikit-learn python experiments/leak_moss.py dry OUT KEPT RAW12                               the driest summers of thirty beside July"""

import csv
import io
import sys
import zipfile
from pathlib import Path

import leak_july as lj
import leak_outsider as lo
import numpy as np
import pan_nation
import peat_deep

CLASSES, FALL, FROM = (21, 8, 17), 18.0, 13.0  # by nation; points of cover a degree; July, degC
APART, WITHIN, PLOTS = (15.0, 20.0, 30.0), 25.0, 3  # points between squares, between plots of one; bog plots a square
MARGIN = 1.645 + 1.282  # a one-sided 5 % verdict that comes nine times in ten
JOIN = {
    "Cumbria": ("Cumberland", "Westmorland and Furness"), "Clwyd": ("Conwy", "Denbighshire", "Flintshire", "Wrexham"), "Gwynedd": ("Gwynedd", "Isle of Anglesey"), "Dyfed": ("Carmarthenshire", "Ceredigion", "Pembrokeshire"),
    "Mid Glamorgan": ("Bridgend", "Rhondda Cynon Taf", "Merthyr Tydfil"), "West Glamorgan": ("Swansea", "Neath Port Talbot"), "South Glamorgan": ("Cardiff", "the Vale of Glamorgan"), "Gwent": ("Monmouthshire", "Torfaen", "Newport", "Caerphilly", "Blaenau Gwent"),
    "West Yorkshire": ("Bradford", "Leeds", "Calderdale", "Kirklees", "Wakefield"), "South Yorkshire": ("Sheffield", "Barnsley", "Rotherham", "Doncaster"), "Greater Manchester": ("Bolton", "Bury", "Manchester", "Oldham", "Rochdale", "Salford", "Stockport", "Tameside", "Trafford", "Wigan"),
    "North Yorkshire": ("North Yorkshire", "York"), "Durham": ("County Durham", "Darlington"), "Cheshire": ("Cheshire East", "Cheshire West and Chester"), "Eilean Siar": ("Na h-Eileanan an Iar",), "Edinburgh, City of": ("City of Edinburgh",),
}  # fmt: skip
INTO = {v: k for k, w in JOIN.items() for v in w}


def plain(name):
    name = name.split(" - ")[-1].replace(" & ", " and ").replace(" Unitary Authority", "").replace("County of ", "").replace(" and Isles of Scilly", "")
    return INTO.get(name, name)


def counties(names, at):
    from scipy.spatial import cKDTree

    xy, who = [], []
    with zipfile.ZipFile(names) as z:
        for n in z.namelist():
            if n.startswith("Data/") and n.endswith(".csv"):
                for r in csv.reader(io.TextIOWrapper(z.open(n), "utf-8-sig")):
                    if r[24] or r[21]:
                        xy.append((float(r[8]), float(r[9])))
                        who.append(plain(r[24] or r[21]))
    near = cKDTree(xy).query(np.column_stack([at[:, 1] * 1000 + 500, (1230 - at[:, 0]) * 1000 - 500]))[1]
    return np.array(who)[near]


def blur(out, kept, countries, names, squares):
    from sklearn.cluster import KMeans

    path, store = str(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz"), str(Path(out) / "gb-a1ade48-coast/natural")
    with np.load(path) as z:
        at, tan, pr, tas = z["at"], z["p_slope"][:, 0].astype(float), z["k_pr"].astype(float).sum(1), z["k_tas"].astype(float)
    high = pan_nation.fetch(pan_nation.BRITAIN, "open", store).fields["elevation"][at[:, 0], at[:, 1]].astype(float)
    eng, wales = peat_deep.england(at, countries)
    nation, county, july = np.select([eng, wales], [0, 1], 2), counties(names, at), tas.max(1)
    with np.load(Path(kept) / "july.npz") as z:
        bog, deep = z["square"], z["deep"]
    bog = bog[deep >= 0.2]
    with open(squares) as f:
        build = [r for r in csv.DictReader(f)]
    known = set(county)
    asked = [plain(r["county"]) for r in build]
    print("counties of the survey not found:", sorted({c for c in asked if c not in known}))
    share = {c: np.isin(np.flatnonzero(county == c), bog).sum() / max((np.isin(np.flatnonzero(county == c), building(at))).sum(), 1) for c in set(asked)}
    likely = {n: sum(share[c] for c, r in zip(asked, build, strict=True) if r["country"] == n) for n in ("ENG", "WAL", "SCO")}
    rough = {n: sum(r["country"] == n and "plands" in r["zone"] for r in build) for n in likely}
    print("bog-like squares to be looked for among the 310, by each county's own share:", {k: round(v, 1) for k, v in likely.items()}, "; squares in upland zones, the most there can be:", rough)
    hill = (np.degrees(np.arctan(tan)) > lo.STEEP) | (high > lo.HIGH)
    for title, layers in (("class with warmth", (high, np.sqrt(tan), pr, july, tas.min(1), at[:, 0], at[:, 1])), ("class without warmth", (high, np.sqrt(tan), pr, at[:, 0], at[:, 1])), ("county alone", None)):
        kind = np.zeros(len(at), int)
        if layers is not None:
            x = np.column_stack(layers)
            for n, k in enumerate(CLASSES):
                on = nation == n
                kind[on] = 100 * n + KMeans(k, n_init=4, random_state=0).fit_predict((x[on] - x[on].mean(0)) / x[on].std(0))
        _, cell = np.unique(np.char.add(np.char.add(county.astype("U40"), "|"), kind.astype(str)), return_inverse=True)
        for of, use in (("all land", np.ones(len(at), bool)), ("its hills", hill)):
            mean = np.bincount(cell[use], july[use], cell.max() + 1) / np.maximum(np.bincount(cell[use], minlength=cell.max() + 1), 1)
            told = mean[cell]
            for where, i in {"Britain": bog, "England and Wales": bog[nation[bog] < 2], "England": bog[nation[bog] == 0]}.items():
                i = weighted(i, county, asked)
                own, seen = np.maximum(july[i] - FROM, 0), np.maximum(told[i] - FROM, 0)
                side = np.column_stack([np.ones(len(i)), pr[i], nation[i] == 0, nation[i] == 1]).astype(float)
                a, b = (v - side @ np.linalg.lstsq(side, v, rcond=None)[0] for v in (own, seen))
                flat, off = (a @ b) / (b @ b), july[i] - told[i]
                need = {s: count(s, FALL * flat, b.std(), a, b, flat) for s in APART}
                best = {s: count(s, FALL, a.std(), a, a, 1.0) for s in APART}
                print(f"{title}, mean over {of}; {where}: own July less the mean, middle {np.median(off):+.2f}, spread {off.std():.2f}; own {july[i].mean():.1f}, over 13 on {100 * (july[i] > FROM).mean():.0f} %; a fall of 18 is seen as {FALL * flat:.1f}; spread left over 13 {b.std():.2f}, own {a.std():.2f}; squares needed, for 15, 20, 30 points between them {[round(v) for v in need.values()]}; were each square's July known {[round(v) for v in best.values()]}")


def building(at):
    return np.flatnonzero(np.load(pan_nation.PEAT)["part"][at[:, 0], at[:, 1]] == 1)


def weighted(i, county, asked):
    """Bog-like squares drawn as the survey's counties are: each county's by how many of the survey's squares fall in it."""
    of = {c: asked.count(c) for c in set(asked)}
    size = {c: max((county == c).sum(), 1) for c in of}
    p = np.array([of.get(c, 0) / size.get(c, 1) for c in county[i]])
    return np.random.default_rng(0).choice(i, 20000, p=p / p.sum())


def count(apart, seen, spread, own, told, flat):
    """Squares at which half of the fall seen is MARGIN errors wide. The July the mean hides is added to the scatter."""
    scatter = np.sqrt(apart**2 + WITHIN**2 / PLOTS + FALL**2 * np.var(own - flat * told))
    return (MARGIN * scatter / (abs(seen) / 2 * spread)) ** 2


def yearly(folder, name, at):
    from wold.sources.climate import _uk

    got = []
    for f in sorted(Path(folder).glob(f"{name}_hadukgrid_uk_12km_mon_*.nc")):
        a, t, res = _uk(str(f), name)
        a = np.where(np.abs(a) > 1e6, np.nan, a).astype(float)
        if not got:
            from scipy.spatial import cKDTree

            r, c = np.nonzero(np.isfinite(a).all(0))
            near = cKDTree(np.column_stack([t.c + (c + 0.5) * res, t.f - (r + 0.5) * res])).query(np.column_stack([at[:, 1] * 1000 + 500, (1230 - at[:, 0]) * 1000 - 500]))[1]
        got.append(a[:, r[near], c[near]].T)
    return np.stack(got, 1)  # squares, years, months


def lack(gain):
    """Deepest running lack of water of each year, mm: what falls short, less what later rain pays back."""
    now, worst = np.zeros(gain.shape[:2]), np.zeros(gain.shape[:2])
    for m in range(2, 11):
        now = np.maximum(now - gain[..., m], 0)
        worst = np.maximum(worst, now)
    return worst


def dry(out, kept, folder):
    t = lj.Told(kept)
    where = {}
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        i = np.array([where[tuple(v)] for v in t.at])
        pr, sun = z["k_pr"][i].astype(float), z["k_sun"][i].astype(float)
    rain, warm = yearly(folder, "rainfall", t.at), yearly(folder, "tas", t.at)
    print("years", rain.shape[1])
    rain = pr[:, None] * rain / np.maximum(rain.mean(1, keepdims=True), 1)
    ask = sun[:, None] * np.exp(0.09 * (warm - warm.mean(1, keepdims=True)))
    summer, worst = rain[..., 4:9].sum(-1), lambda v: np.sort(v, 1)[:, :3].mean(1)
    two = np.minimum.reduce([rain[..., m] + rain[..., m + 1] for m in range(4, 8)])
    gain = rain - ask
    t.v |= {
        "rain alone: driest three summers": worst(summer), "rain alone: driest two months, three worst years": worst(two), "rain alone: spread of summers, share of their mean": -summer.std(1) / summer.mean(1),
        "with evaporation: driest three summers": worst(gain[..., 4:9].sum(-1)), "with evaporation: deepest lack, three worst years": -np.sort(lack(gain), 1)[:, -3:].mean(1), "with evaporation: summer months with a lack": -(gain[..., 4:9] < 0).mean((1, 2)),
        "mean summer rain": summer.mean(1),
        # added after the others were read: is it the worst years, and is it July inside evaporation
        "with evaporation: deepest lack, the mean year": -lack((pr - sun)[:, None])[:, 0], "with evaporation: deepest lack, worst years, a degree worth 4.2 %": -np.sort(lack(rain - sun[:, None] * np.exp(0.042 * (warm - warm.mean(1, keepdims=True)))), 1)[:, -3:].mean(1),
        "rain alone: deepest lack, worst years, one evaporation for all squares": -np.sort(lack(rain - sun.mean(0)), 1)[:, -3:].mean(1),
    }  # fmt: skip
    names = [k for k in t.v if k.startswith(("rain alone", "with evap", "mean summer"))]
    for k in names:
        t.v[f"log {k}"] = np.log(np.maximum(t.v[k], 5)) if k.startswith(("rain alone: driest", "mean")) else t.v[k]
    t.v["over 13"] = np.maximum(t.v["July"] - 13, 0)
    for name in ("England", "Wales", "Scotland", "Britain, nations apart"):
        i = np.flatnonzero(t.sets[name])
        for warmth in ("July", "over 13"):
            alone = lj.fit(t.x(name, warmth)[i], t.deep[i])[0][0]
            print(f"\n{name}: {warmth} alone {alone:+.2f}, cuts {lj.ahead(t, name, t.deep, i, warmth):+.1f} %")
            for k in names:
                k = f"log {k}"
                a, (p, q) = lj.ranged(t, name, t.deep, i, (warmth, k), 2)
                sd = t.v[k][i].std()
                print(f"  {k}: alone cuts {lj.ahead(t, name, t.deep, i, k):+.1f} %, with it {lj.ahead(t, name, t.deep, i, warmth, k):+.1f}; {warmth} beside it {a[0]:+.2f} ({p[0]:+.2f} to {q[0]:+.2f}); itself, for its spread, {a[1] * sd:+.2f} ({p[1] * sd:+.2f} to {q[1] * sd:+.2f}); with {warmth} {np.corrcoef(t.v[warmth][i], t.v[k][i])[0, 1]:+.2f}", flush=True)


if __name__ == "__main__":
    {"blur": blur, "dry": dry}[sys.argv[1]](*sys.argv[2:])
