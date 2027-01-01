"""Mean peat depth, cut off at 1 m, on wet ground in Scotland: wold's Britains beside the survey's blind pits (pits_scots.yaml). `read` is run once, on a commit that has been read by another.

PYTHONPATH: src and experiments of exp/leak-range, then experiments of exp/leak-rivals. RANGE is the first one's folder, OWN a folder for what is made here. One process.
uv run --with scikit-learn python experiments/pits_scots.py try                                      made-up pits, and the fetch on pits in Kenya
uv run --with scikit-learn python experiments/pits_scots.py ground RANGE OWN DEAL INPUTS STORE       the ground of the wet pits' squares; no pit is read
uv run --with scikit-learn python experiments/pits_scots.py wold RANGE OWN NAME...                   grows Britains by name on those squares, seeds 0 to 2, and tells each one's figure; no pit is read
uv run --with scikit-learn python experiments/pits_scots.py plan RANGE OWN NAME...                   the error to expect, and what the map would say; no pit is read
uv run --with scikit-learn python experiments/pits_scots.py read RANGE OWN DEAL FROZEN NAME...       fetches the pits once and tells all. FROZEN is the commit that was read"""

import csv
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import norm

WET, THIN, CUT, BLOCK, SEEDS, AGAIN = (
    700,
    10,
    100,
    50,
    (0, 1, 2),
    4000,
)  # mm; cm; cm; km
FLOOR = 70  # cm; the survey dug to 75 where it could, and to 1 m in peat
RULES = {  # g/kg of organic matter; what a pit that ends in peat counts
    "main": (600, "by the floor"),
    "a metre whatever the foot": (600, "a metre"),
    "as dug whatever the foot": (600, "as dug"),
    "peat from 35 % organic": (350, "by the floor"),
}
CARBON = 1.724  # organic matter for carbon, the survey's own (protocols 1978-1988)
SCATTER = 0.62  # of the log of depth within a square, Dartmoor (leak_readings.yaml)
LOST = (
    (0.025, 9.0),
    (0.41, 0.3),
)  # share of Scotland's peat, m gone: cut for fuel or gardens; under forest, drained or eroded
DEAL = "f08fd3b6496b6eb8"  # start of the sum of the librarian's file
SERVICE = "https://graphql.isric.org/wosis/graphql"


# ---- a pit's peat


def letter(name):
    """The survey's master letter of a layer: O peaty, L F H litter and humus, A B C E G mineral, R rock."""
    return (name or "").strip().lstrip("0123456789([ ").upper()[:1]


def kinds(layers, least):
    """Layers in order, each [top, foot, kind]: peat, mineral, rock, or unknown. A layer with no value goes by its letter, else by both its neighbours; the lowest has no neighbour under it and stays unknown below peat."""
    flagged, rest = ([v for v in layers if v["surface"] is on] for on in (True, False))
    span = lambda v: sorted((v["top"], v["foot"]))  # noqa: E731
    lift = max(
        (span(v)[1] for v in flagged), default=0
    )  # a flagged top may be measured apart from the soil under it, which then starts again from nought
    if not rest or min(span(v)[0] for v in rest) >= lift:
        lift = 0
    out = []
    for v in layers:
        (a, b), by, at = span(v), 0 if v["surface"] else lift, letter(v["name"])
        if at == "R":
            kind, b = "rock", max(b, a + 1)  # often written with no thickness
        elif v["organic"] is not None:
            kind = "peat" if v["organic"] >= least else "mineral"
        else:
            kind = (
                "peat"
                if at == "O"
                else "mineral"
                if at and at in "ABCEG"
                else "unknown"
            )
        if b > a:
            out.append([a + by, b + by, kind])
    out.sort(key=lambda v: (v[0], v[1]))
    told = [v for v in out if v[2] != "unknown"]
    out = [
        v
        for v in out
        if v[2] != "unknown" or not any(w[0] <= v[0] and v[1] <= w[1] for w in told)
    ]  # a sample inside a layer that is known
    for j, v in enumerate(out):
        if v[2] == "unknown":
            over, under = (
                next((w[2] for w in side if w[2] != "unknown"), None)
                for side in (out[:j][::-1], out[j + 1 :])
            )
            if over in (None, under) and under in ("peat", "mineral"):
                v[2] = under
            elif over == "mineral" and under in (None, "rock"):
                v[2] = over
    return out


def peat(layers, rule):
    """Cm of peat from the top down to the first layer that is not, 0 if under THIN, no more than CUT, None when the pit cannot say; and how it ends: on mineral, on rock, or in peat with its foot over or under FLOOR."""
    least, end = RULES[rule]
    v = kinds(layers, least)
    start = next((j for j, w in enumerate(v) if w[2] != "mineral"), None)
    if not v:
        return None, "no layers"
    if start is None or v[start][2] == "rock" or v[start][0] > THIN:
        return 0.0, "bare"
    if v[start][2] == "unknown":
        return None, "no value"
    top, foot, ends = 0.0 if start == 0 else v[start][0], v[start][1], "in peat"
    for w in v[start + 1 :]:
        if w[2] == "peat":
            foot = max(foot, w[1])
            continue
        if w[2] == "unknown":
            if foot < FLOOR:
                return None, "no value"
            break
        ends = f"on {w[2]}"
        foot = (
            max(w[0], foot) if w[2] == "rock" else (foot + max(w[0], foot)) / 2
        )  # unsampled ground over mineral is halved, over rock it is peat
        break
    if ends == "in peat":
        ends += " at the floor" if foot >= FLOOR else " above the floor"
        if end == "a metre" or end == "by the floor" and foot >= FLOOR:
            return float(CUT), ends
    thick = foot - top
    return (0.0 if thick < THIN else min(thick, float(CUT))), ends


def depth(layers, rule):
    return peat(layers, rule)[0]


# ---- the fetch


def send(query):
    body = json.dumps({"query": query}).encode()
    for wait in (2, 10, 30, None):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(
                    SERVICE,
                    body,
                    {"Content-Type": "application/json", "User-Agent": "soil-model"},
                ),
                timeout=60,
            ) as r:
                back = json.load(r)
            break
        except OSError as e:
            if wait is None or 400 <= getattr(e, "code", 500) < 500 and e.code != 429:
                raise ValueError(e.read()[:300] if hasattr(e, "read") else e) from e
            time.sleep(wait)
    if back.get("errors"):
        raise ValueError(back["errors"][0]["message"])
    return back["data"]


def numbers(dataset):
    """Today's number of each pit of a set by its crossing: places alone. The service numbers pits anew with each issue."""
    from pyproj import Transformer

    got = []
    while len(got) % 100 == 0:
        part = send(
            f'{{ wosisLatestProfiles(first:100, offset:{len(got)}, filter:{{datasetCode:{{equalTo:"{dataset}"}}}}, orderBy:PROFILE_ID_ASC){{ profileId longitude latitude }} }}'
        )["wosisLatestProfiles"]
        if not part:
            break
        got += part
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(
        [q["longitude"] for q in got], [q["latitude"] for q in got]
    )
    cross = np.round(np.column_stack([x, y]) / 1e4).astype(int) * 10_000
    off = np.hypot(*(np.column_stack([x, y]) - cross).T)
    out = {
        tuple(c.tolist()): q["profileId"]
        for c, q, o in zip(cross, got, off, strict=True)
        if o < 300
    }
    print(
        f"  the service holds {len(got)} pits of the set, {len(out)} on a crossing to within 300 m"
    )
    return out


def ask(ids, dataset):
    """Layers of the profiles named and of no others, as the service gives them."""
    got = []
    for j in range(0, len(ids), 4):
        part = ids[j : j + 4]
        want = "profileId layerId layerName upperDepth lowerDepth organicSurface datasetId licence orgmValues(first:2){valueAvg} orgcValues(first:2){valueAvg}"
        rows = send(
            f"{{ wosisLatestLayers(first:80, filter:{{profileId:{{in:{json.dumps(part)}}}}}){{ {want} }} }}"
        )["wosisLatestLayers"]
        if len(rows) >= 80 or not {q["profileId"] for q in rows} <= set(part):
            raise ValueError(
                "the service gave other pits, or more layers than were asked for"
            )
        got += [q for q in rows if q["datasetId"] == dataset]
    return got


def pits(rows, ids):
    """Each pit's layers with organic matter in g/kg: as given, or carbon times 1.724. If nothing passes 100, the service holds per cent."""
    mean = lambda v: float(np.mean([x["valueAvg"] for x in v])) if v else None  # noqa: E731
    told = [(q, mean(q["orgmValues"]), mean(q["orgcValues"])) for q in rows]
    scale = [
        10 if (v := [t[k] for t in told if t[k] is not None]) and max(v) <= 100 else 1
        for k in (1, 2)
    ]
    out = {j: [] for j in ids if j >= 0}
    for q, matter, carbon in told:
        top, foot = q["upperDepth"], q["lowerDepth"]
        if top is None and letter(q["layerName"]) == "R":
            top = foot
        if top is None:
            continue
        foot = top + 1 if foot is None else foot  # a floor never written down
        organic = (
            matter * scale[0]
            if matter is not None
            else carbon * scale[1] * CARBON
            if carbon is not None
            else None
        )
        out[q["profileId"]].append(
            {
                "top": top,
                "foot": foot,
                "name": q["layerName"],
                "surface": bool(q["organicSurface"]),
                "organic": organic,
            }
        )
    return out


# ---- wold's side


def dealt(path):
    """The half set aside for mean depth, and the kilometre to the north-east of each crossing."""
    r = [q for q in csv.DictReader(open(path)) if q["use"] == "a_depth"]
    if len(r) != 142 or any(q["part"] != "build" for q in r):
        raise ValueError("not the deal of 142 building pits")
    return [int(q["profile_id"]) for q in r], np.array(
        [(1229 - int(q["y"]) // 1000, int(q["x"]) // 1000) for q in r]
    )


def ground(folder, own, deal, inputs, store):
    import error_bars as eb
    import peat_sample

    ids, at = dealt(deal)
    Path(own).mkdir(parents=True, exist_ok=True)
    with np.load(inputs) as z:
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        n = np.array([where.get(tuple(v), -1) for v in at])
        spare = np.where(n >= 0, (z["k_pr"][n] - z["k_sun"][n]).sum(1), np.nan)
    wet = spare >= WET
    picked = Path(own) / "picked.npz"
    np.savez(picked, square=np.unique(n[wet]))
    peat_sample.PICKED = picked
    eb.prepare(inputs, store, str(Path(own) / "prepared.npz"))
    g = np.load(Path(own) / "prepared.npz")
    row = {tuple(v): j for j, v in enumerate(g["at"])}
    keep = np.flatnonzero(wet)
    row = np.array([row[tuple(at[j])] for j in keep])
    today = numbers("GB-SCT-NSIS1")
    now = np.array(
        [today.get((int(c) * 1000, int(1229 - r) * 1000), -1) for r, c in at[keep]]
    )
    print(f"  {(now >= 0).sum()} of the wet pits found there by place")
    np.savez(
        Path(own) / "pits.npz",
        id=np.array(ids)[keep],
        now=now,
        at=at[keep],
        row=row,
        free=g["free"][row],
        spare=spare[keep],
    )
    print(
        f"  {len(ids)} pits, {np.isnan(spare).sum()} off wold's land; {wet.sum()} wet, {(g['free'][row] >= 0.5).sum()} of them on squares mostly never ploughed; weights worth {g['free'][row].sum() ** 2 / (g['free'][row] ** 2).sum():.0f} pits"
    )
    print(
        f"  the deal's sum: {hashlib.sha256(Path(deal).read_bytes()).hexdigest()[:16]}"
    )


def grown(folder, own, names):
    """Peat depth, m, by pit and fifth, for each Britain and seed; those not there yet are grown, one process."""
    import error_bars as eb
    import whole_range as wr

    p = np.load(Path(own) / "pits.npz")
    g = eb.load(str(Path(own) / "prepared.npz"))
    i, k = np.nonzero(g["there"][p["row"]])
    at, out = (p["row"][i], k), {}
    for name in names:
        drawn = Path(folder) / f"out/whole/{name}.npz"
        u = (
            np.load(drawn)["u"] if drawn.exists() else None
        )  # a Britain of another make is grown by its own script on prepared.npz at pits.npz's rows, and laid here as NAME-SEED.npz: `deep`, m, by pit and fifth
        for seed in SEEDS:
            path = Path(own) / f"{name}-{seed}.npz"
            if u is not None and (
                not path.exists() or not np.array_equal(np.load(path)["u"], u)
            ):
                z = wr.one((name, u, "", at, seed))
                deep = np.full(g["there"][p["row"]].shape, np.nan)
                deep[i, k] = z["deep"]
                np.savez_compressed(path, deep=deep, u=u)
            out[name, seed] = np.load(path)["deep"]
    return p, out


def cut(deep):
    """A depth in m as the pits would count it, in cm."""
    d = 100 * np.asarray(deep)
    return np.where(d < THIN, 0, np.minimum(d, CUT))


def figure(deep, free):
    """Mean over fifths of a square, which are alike in area; then over squares by the share never ploughed."""
    return np.average(np.nanmean(cut(deep), 1), weights=free)


def spotted(deep, free, gone=0.0):
    """The same as single holes would read it: a fifth's depth is a mean, and holes scatter round it. `gone`, m, is taken off each."""
    return np.mean(
        [
            figure(
                np.maximum(deep * np.exp(SCATTER * x - SCATTER**2 / 2) - gone, 0), free
            )
            for x in norm.ppf((np.arange(41) + 0.5) / 41)
        ]
    )


def lessened(deep, free):
    """As holes would read it, had drains, forest, gullies and spades taken LOST, by lot over the ground."""
    whole = spotted(deep, free)
    return whole + sum(
        share * (spotted(deep, free, gone) - whole) for share, gone in LOST
    )


def wold(folder, own, *names):
    """Each Britain's figure: by area, as holes would read it, and that less the greatest loss."""
    p, z = grown(folder, own, names)
    out = {}
    for name in names:
        v = np.array(
            [
                [f(z[name, s], p["free"]) for f in (figure, spotted, lessened)]
                for s in SEEDS
            ]
        )
        bog = np.mean(
            [
                np.average(np.nanmean(z[name, s] * 100 >= THIN, 1), weights=p["free"])
                for s in SEEDS
            ]
        )
        out[name] = v.mean(0)
        print(
            f"  {name}: {out[name][0]:.1f} cm by area (seeds {v[:, 0].min():.1f} to {v[:, 0].max():.1f}), {out[name][1]:.1f} as holes read it, {out[name][2]:.1f} were it also drained and cut as Scotland's peat is; peat on {100 * bog:.0f} % of the ground"
        )
    return out


# ---- what to expect


def again(v, free, at, rng):
    """Means with whole 50 km blocks drawn again."""
    _, of = np.unique(at[:, 0] // BLOCK * 1000 + at[:, 1] // BLOCK, return_inverse=True)
    a, b = np.bincount(of, v * free), np.bincount(of, free)
    q = rng.integers(len(a), size=(AGAIN, len(a)))
    return a[q].sum(1) / b[q].sum(1)


def plan(folder, own, *names):
    import peat_missed

    from wold.sources import Raw

    p, z = grown(folder, own, names)
    free, rng = p["free"], np.random.default_rng(1)
    for name in names:
        deep = z[name, 0]
        true, off, wide = spotted(deep, free), [], []
        for _ in range(400):
            u = rng.random(deep.shape)
            k = np.where(np.isnan(deep), -1, u).argmax(1)  # one spot, in a fifth by lot
            v = cut(
                deep[np.arange(len(deep)), k]
                * np.exp(rng.normal(-(SCATTER**2) / 2, SCATTER, len(deep)))
            )
            off.append(np.average(v, weights=free))
            lo, hi = np.quantile(again(v, free, p["at"], rng)[:400], (0.05, 0.95))
            wide.append(np.sqrt(hi / max(lo, 0.1)))
        print(
            f"  {name}, were it true: the pits' mean lies {np.exp(np.ptp(np.log(np.quantile(off, (0.05, 0.95)))) / 2):.2f} times either side for where in the square each was dug, lean {np.median(off) / true:.2f}; with the places drawn again {np.median(wide):.2f} times"
        )
    soil = peat_missed.scottish_soils(Raw.default(download=False))
    r, c = p["at"].T
    q = np.load("checks/data/peat_depth.npz")
    probe = q["depth"][q["part"] == 1]
    probe = probe * (1 if np.nanmedian(probe) > 10 else 100)
    full = np.minimum(probe[probe > 50], 100).mean()
    peat, tops = soil["peat"][r, c], soil["peaty top"][r, c]
    for thin in (15, 25, 35):
        v = peat * full + tops * thin
        on = np.isfinite(v)
        print(
            f"  the soil map, peaty tops taken as {thin} cm: {np.average(v[on], weights=free[on]):.1f} cm (peat {100 * np.average(peat[on], weights=free[on]):.0f} %, at {full:.0f} cm; peaty tops {100 * np.average(tops[on], weights=free[on]):.0f} %), {on.sum()} squares"
        )


# ---- the one look


def read(folder, own, deal, frozen, *names):
    mine, raw = (
        ("experiments/pits_scots.py", "experiments/pits_scots.yaml"),
        Path(own) / "pits-raw.json",
    )
    if raw.exists():
        raise SystemExit("the pits have been read: one look was given")
    held = [
        subprocess.run(["git", "show", f"{frozen}:{v}"], capture_output=True)
        for v in mine
    ]
    pushed = subprocess.run(
        ["git", "branch", "-r", "--contains", frozen], capture_output=True, text=True
    ).stdout
    if (
        len(frozen) < 7
        or "origin/" not in pushed
        or any(
            h.returncode or h.stdout != Path(v).read_bytes()
            for h, v in zip(held, mine, strict=True)
        )
    ):
        raise SystemExit(
            "the script or its rule is not as it was at the pushed commit that was read"
        )
    if not hashlib.sha256(Path(deal).read_bytes()).hexdigest().startswith(DEAL):
        raise SystemExit("the deal has changed")
    ids, _ = dealt(deal)
    told = wold(folder, own, *names)  # wold's figures are out before a pit is fetched
    p = np.load(Path(own) / "pits.npz")
    if not set(p["id"].tolist()) <= set(ids):
        raise SystemExit("a pit that was not dealt")
    want = p["now"].tolist()
    rows = ask([v for v in want if v >= 0], "GB-SCT-NSIS1")
    if not rows:
        raise SystemExit("the service gave no layer of this set: nothing was seen")
    raw.write_text(json.dumps(rows))
    judge(pits(rows, want), p, told)


def judge(got, p, told):
    """Britains against the pits. Only sums are printed."""
    ids, free, rng = p["now"].tolist(), p["free"], np.random.default_rng(2)
    said, how = {}, [peat(got.get(j, []), "main")[1] for j in ids]
    layers = [v for w in got.values() for v in w]
    spans = [
        sorted((v["top"], v["foot"]) for v in w if letter(v["name"]) != "R")
        for w in got.values()
        if w
    ]
    apart = sum(
        bool(w)
        and (w[0][0] > 0 or any(b[0] > a[1] for a, b in zip(w, w[1:], strict=False)))
        for w in spans
    )
    print(
        "  how the pits end: "
        + ", ".join(f"{k} {how.count(k)}" for k in sorted(set(how)))
        + f"; {sum(bool(letter(v['name'])) for v in layers)} of {len(layers)} layers carry a letter; {apart} pits have unsampled ground between layers or over the first"
    )
    for rule in RULES:
        v = np.array(
            [np.nan if (d := depth(got.get(j, []), rule)) is None else d for j in ids]
        )
        known = np.isfinite(v)
        if known.sum() < 30:
            raise SystemExit("under 30 pits can be read: no verdict")
        lo, hi = np.quantile(
            again(v[known], free[known], p["at"][known], rng), (0.05, 0.95)
        )
        ends = [np.average(np.where(known, v, x), weights=free) for x in (0, CUT)]
        print(
            f"  {rule}: {np.average(v[known], weights=free[known]):.1f} cm ({lo:.1f} to {hi:.1f}), {known.sum()} pits; {(~known).sum()} not known, {ends[0]:.1f} were they bare and {ends[1]:.1f} were they a metre; peat in {np.average(v[known] > 0, weights=free[known]):.0%}, a metre in {np.average(v[known] >= CUT, weights=free[known]):.0%}"
        )
        for name, (whole, _, less) in told.items():
            said.setdefault(name, []).append(
                [
                    verdict(whole, less, a, b)
                    for a, b in ((lo, hi), (min(lo, ends[0]), max(hi, ends[1])))
                ]
            )
    for name, v in said.items():
        main, every = v[0][0], {x for w in v for x in w}
        print(
            f"  {name}: {main}"
            + (
                ""
                if every == {main}
                else f"; NOT SETTLED, by another rule or the pits not known: {', '.join(sorted(every - {main}))}"
            )
        )


def verdict(whole, less, lo, hi):
    """Too little if its natural peat by area is under the pits' range; too much if what holes would find after the greatest loss is still over it."""
    return "too little" if whole < lo else "too much" if less > hi else "meets the pits"


def attempt():
    def layer(top, foot, organic, name=None, surface=False):
        return {
            "top": top,
            "foot": foot,
            "organic": organic,
            "name": name,
            "surface": surface,
        }

    made = {  # layers; cm by each rule: by the floor, a metre, as dug, from 35 %
        "mineral": ([layer(0, 20, 80), layer(20, 60, 20)], (0, 0, 0, 0)),
        "peat to 90, never bottomed": (
            [layer(0, 30, 950), layer(30, 90, 970)],
            (100, 100, 90, 100),
        ),
        "peat to 75 and nothing below": ([layer(0, 75, 950)], (100, 100, 75, 100)),
        "peat to 25 and nothing below": ([layer(0, 25, 900)], (25, 100, 25, 25)),
        "peat to 25 on rock with no value": (
            [layer(0, 25, 900), layer(25, 30, None, "R")],
            (25, 25, 25, 25),
        ),
        "the same, rock with no thickness": (
            [layer(0, 25, 900), layer(25, 25, None, "2R")],
            (25, 25, 25, 25),
        ),
        "sampled to 20, on rock at 25": (
            [layer(5, 20, 900), layer(25, 25, None, "R")],
            (25, 25, 25, 25),
        ),
        "peat to 80 on rock": (
            [layer(0, 80, 900), layer(80, 81, None, "R")],
            (80, 80, 80, 80),
        ),
        "rock alone": ([layer(0, 5, None, "R")], (0, 0, 0, 0)),
        "peat to 25, then no value nor letter": (
            [layer(0, 25, 900), layer(25, 60, None)],
            (None, None, None, None),
        ),
        "peat to 80, then no value nor letter": (
            [layer(0, 80, 900), layer(80, 95, None)],
            (100, 100, 80, 100),
        ),
        "peat to 25 on an unvalued C": (
            [layer(0, 25, 900), layer(25, 60, None, "Cg")],
            (25, 25, 25, 25),
        ),
        "mineral, no value, rock": (
            [layer(0, 20, 60), layer(20, 40, None), layer(40, 41, None, "R")],
            (0, 0, 0, 0),
        ),
        "peat to 120 on till": (
            [layer(0, 120, 900), layer(120, 140, 30)],
            (100, 100, 100, 100),
        ),
        "peaty top": ([layer(0, 28, 800), layer(28, 50, 40)], (28, 28, 28, 28)),
        "raw humus under 10 cm": ([layer(0, 6, 850), layer(6, 50, 40)], (0, 0, 0, 0)),
        "loamy top of 45 %": ([layer(0, 30, 450), layer(30, 60, 30)], (0, 0, 0, 30)),
        "samples with gaps": (
            [layer(5, 15, 900), layer(25, 35, 900), layer(55, 65, 30)],
            (45, 45, 45, 45),
        ),
        "no value between two peats": (
            [
                layer(0, 20, 900),
                layer(20, 50, None),
                layer(50, 70, 900),
                layer(70, 90, 20),
            ],
            (70, 70, 70, 70),
        ),
        "no value between peat and mineral": (
            [layer(0, 20, 900), layer(20, 50, None), layer(50, 70, 20)],
            (None, None, None, None),
        ),
        "the same, lettered O": (
            [layer(0, 20, 900), layer(20, 50, None, "O2"), layer(50, 70, 20)],
            (50, 50, 50, 50),
        ),
        "no value at all": (
            [layer(0, 20, None), layer(20, 50, None)],
            (None, None, None, None),
        ),
        "no layers": ([], (None, None, None, None)),
        "buried peat": ([layer(0, 30, 50), layer(30, 80, 900)], (0, 0, 0, 0)),
        "peat split by silt": (
            [layer(0, 40, 900), layer(40, 50, 90), layer(50, 90, 900)],
            (40, 40, 40, 40),
        ),
        "a flagged organic top, mineral from nought again": (
            [layer(0, 25, 900, None, True), layer(0, 30, 50)],
            (25, 25, 25, 25),
        ),
        "a flagged top counted up from the mineral": (
            [layer(25, 0, 900, None, True), layer(0, 30, 50)],
            (25, 25, 25, 25),
        ),
        "a flagged top and the rest below it": (
            [layer(0, 25, 900, None, True), layer(25, 60, 50)],
            (25, 25, 25, 25),
        ),
        "a sample with no value inside a layer": (
            [layer(0, 40, 900), layer(10, 20, None), layer(40, 60, 20)],
            (40, 40, 40, 40),
        ),
    }
    for name, (v, want) in made.items():
        got = tuple(depth(v, r) for r in RULES)
        if got != want:
            raise SystemExit(f"{name}: {got}, not {want}")
    print(f"  {len(made)} made-up pits read as they should be")
    ids = list(range(1115190, 1115215))
    rows = ask(ids, "WD-ISIS")
    v = pits(rows, ids)
    print(
        f"  fetch tried on 25 pits of another set: {len(rows)} layers, {sum(bool(x) for x in v.values())} pits; organic matter or carbon on {sum(x['organic'] is not None for w in v.values() for x in w)}; peat in {sum((depth(w, 'main') or 0) > 0 for w in v.values())}"
    )
    half = [
        dict(q, orgmValues=[{"valueAvg": x}], orgcValues=[])
        for q, x in zip(rows[:2], (95.0, 2.0), strict=True)
    ]
    if max(x["organic"] for w in pits(half, ids).values() for x in w) != 950:
        raise SystemExit("per cent not seen as per cent")
    rng = np.random.default_rng(3)
    p = {
        "now": np.r_[np.arange(88), -1, -1],
        "free": np.ones(90),
        "at": np.column_stack([rng.integers(0, 600, 90), rng.integers(0, 300, 90)]),
    }
    judge(
        {
            j: [layer(0, int(d), 900), layer(int(d), 130, 30)]
            if d >= 1
            else [layer(0, 50, 30)]
            for j, d in enumerate(
                np.where(rng.random(90) < 0.5, rng.uniform(10, 120, 90), 0)
            )
        },
        p,
        {
            "made up, much": (70.0, 65.0, 60.0),
            "made up, like": (30.0, 28.0, 27.0),
            "made up, little": (5.0, 4.5, 4.0),
        },
    )


if __name__ == "__main__":
    {"try": attempt, "ground": ground, "wold": wold, "plan": plan, "read": read}[
        sys.argv[1]
    ](*sys.argv[2:])
