"""Where in Britain would water tubes teach wold most? Squares ranked by how far its own arms part (water_tubes_places.yaml). Reads no water level, and no peat map.

uv run python experiments/water_tubes_places.py hills STORE RAW OUT        pairs on hillsides: leak low or high, evaporation by warmth or by the sun
uv run python experiments/water_tubes_places.py plains STORE RAW RIVERS.npz OUT   lines on floodplains: floor shut, gravel at the river's level, gravel with a mound; each evaporation
uv run python experiments/water_tubes_places.py rank STORE OUT TO.csv      the list, and the squares set aside
uv run python experiments/water_tubes_places.py near STORE X0 Y0 X1 Y1     the ground of one box, in km, for planning a campaign there"""

import csv
import hashlib
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import leak_map
import numpy as np
import plain_gate
from plain_river import Arm, Rivers, built, forced, heads, opens

from wold.engine.site import _places
from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS, SUPERFICIAL
from wold.store import fetch, load_manifest

HERE, CORES, MANY = Path(__file__).parent, 4, 2400  # squares drawn of each kind
SPOT = 0.2  # m, how far two spots of one square differ, a guess; what is seen is the arm's level with this on it
POUNDS = {"hill": 60.0, "plain": 150.0}  # one pair; one line of three tubes, a deep one and a mark at the river. docs/water-tubes.md
REACH = {"hard rock": 0.3, "open rock": 0.3, "other till": 0.6, "mudstone and coal rock": 0.6}  # guesses: how often a hand auger gets a tube through the layer; 0.9 elsewhere, and on plains
FLOORS = {"shut": Arm(), "river": Arm(gravel="all", served=True), "mound": Arm(gravel="all", mound=300.0, served=True)}
WINTER, SUMMER = [11, 0, 1, 2], [4, 5, 6, 7, 8]
RAIN = ((0, 700), (700, 900), (900, 1300), (1300, 9000))
# Shut or held ground, km east and north, km about it. Names from the shared ledger and its two older lists; the middles by hand, to the km
SHUT = {
    "Eddleston": (324, 647), "Allt a' Mharcaidh": (288, 804), "Coalburn": (369, 577), "Plynlimon and Hafren": (283, 287), "Yarnton": (447, 211), "Brimstone": (425, 195), "Moor House": (376, 533), "May Moss": (487, 496), "Swindale": (350, 512),
    "Halvergate": (644, 307), "Bure Marshes": (633, 316), "West Sedgemoor and Southlake": (336, 127), "Tadham": (342, 145), "Chippenham Fen": (565, 269), "Wensum": (610, 324), "Eden: Morland and the Leith": (360, 521), "Eden: Dacre": (345, 526), "Eden: Pow Beck": (338, 549),
    "Avon: Sem and Nadder": (391, 127), "Tamar: Caudworthy": (225, 92), "Bruntland Burn": (332, 793), "Rum": (137, 798), "Rothamsted": (512, 213), "Wytham": (446, 208), "Monks Wood": (520, 280), "Lady Park Wood": (354, 214), "Cricklade": (410, 193), "Tattershall": (521, 357),
    "Lower Dunsforth": (444, 464), "Beckermet": (302, 506), "Arran": (195, 637),
}  # fmt: skip
ABOUT_KM, WOODS_KM = 10, 15


def allowed(f):
    """Squares of Britain that tubes may be proposed on: far from shut places, and in no 10 km square whose wells, ground or wet ground are held as test or sealed."""
    import yaml

    row, col = np.indices(f["elevation"].shape)
    x, y = col + 0.5, 1230 - row - 0.5
    ok = np.isfinite(f["pr"]).all(-1) & (np.nan_to_num(f["land_fraction"]) > 0.9)
    for a, b in SHUT.values():
        ok &= np.hypot(x - a, y - b) > ABOUT_KM
    for e, n in yaml.safe_load((HERE / "cover_today.yaml").read_text())["kept_woods"].values():
        ok &= np.hypot(x - e / 1000, y - n / 1000) > WOODS_KM
    data, held = HERE.parent / "checks" / "data", set()
    with open(data / "wells.csv") as h:
        held |= {tuple(map(int, r["square"].split("_"))) for r in csv.DictReader(h) if r["part"] != "build"}
    with open(data / "wet_ground_split.csv") as h:
        held |= {tuple(map(int, r["square"].split("_"))) for r in csv.DictReader(h) if r["part"] != "build"}
    with open(data / "ground_split.csv") as h:
        for r in csv.DictReader(h):
            if r["part"] != "build":
                e, n = corner(r["square"][:2])
                held.add((e * 10 + int(r["square"][2]), n * 10 + int(r["square"][3])))
    for a, b in held:
        ok &= ~((x // 10 == a) & (y // 10 == b))
    return ok


def corner(letters):
    """The hundred kilometres east and north of a pair of National Grid letters."""
    a, b = (ord(c) - 65 - (c > "I") for c in letters)
    return (a - 2) % 5 * 5 + b % 5, 19 - a // 5 * 5 - b // 5


def named(row, col):
    e, n = int(col), int(1229 - row)
    a, b = e // 100, n // 100
    i, j = (19 - b) - (19 - b) % 5 + (a + 10) // 5, (19 - b) * 5 % 25 + a % 5
    return "".join(chr(k + 65 + (k > 7)) for k in (i, j)) + f"{e % 100:02d}{n % 100:02d}"


def bits(levels):
    """What one site's winter and summer levels would tell of which arm is right, bits: (squares, arms, 2 seasons) to (squares,). Every arm as likely as another."""
    r = np.random.default_rng(5)
    noise, arms = r.normal(0, SPOT, (200, 2)), levels.shape[1]
    out = np.zeros(len(levels))
    for k in range(arms):
        seen = levels[:, k][:, None] + noise  # squares, draws, seasons
        fit = np.exp(-0.5 * ((seen[:, :, None] - levels[:, None]) ** 2).sum(-1) / SPOT**2)
        out += np.log2(fit[:, :, k] / fit.mean(-1)).mean(-1) / arms
    return out


def hills(store, raw, out):
    f = fetch(plain_gate.BRITAIN, "open", store).fields
    s, ok = leak_map.country(store, raw), allowed(f)
    on = np.flatnonzero(ok[s["row"], s["col"]] & (s["share"] > 0.4) & (f["superficial_class"][s["row"], s["col"]] != SUPERFICIAL.index("peat")))
    pick = np.sort(np.random.default_rng(11).permutation(on)[:MANY])
    ends = leak_map.ranges(s["kind"], s["fine"], "flows")[pick]
    mid, cuts = np.full(len(pick), 2), np.array_split(np.arange(len(pick)), 12)
    levels = []
    with ProcessPoolExecutor(CORES) as pool:
        for asked in ("warmth", "sun"):
            setting = (leak_map.SIDE, leak_map.SOIL_M, asked, False)
            jobs = [({k: s[k][pick[b]] for k in ("tas", "pr", asked)}, s["tan"][pick[b], mid[b]], s["way"][pick[b], mid[b]], s["texture"][pick[b]], ends[b], setting, 0) for b in cuts]
            got = np.concatenate(list(pool.map(leak_map.one, jobs)))  # squares, seasons, leaks
            levels += [got[..., 0], got[..., 1]]
    np.savez(out / "hill.npz", row=s["row"][pick], col=s["col"][pick], levels=np.stack(levels, 1).astype(float), arms=["tight, warmth", "leaky, warmth", "tight, sun", "leaky, sun"], kind=np.array(list(leak_map.KINDS))[s["kind"][pick]], tan=s["tan"][pick, 2])


def one_floor(job):
    os.nice(10)
    name, store, lines, places, fields, at, asked = job
    net, a, h = Rivers(store, lines), FLOORS[name], places.habitats.index("floodplain")
    year = {k: np.asarray(fields[k], float)[None] for k in ("tas", "pr")} | {"pet": asked[None]}
    g = fields | {"pet": asked}
    d, river = heads(a, net, *at.T, places, g, [year] * plain_gate.YEARS, "simple")
    e, y = built(a, places, opens(g), river, "simple"), forced(a, year, d[-1])
    for _ in range(plain_gate.YEARS):
        got = e.year(y)["water_depth"][0, :, h]
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    return np.stack([got[:, WINTER].mean(1), got[:, SUMMER].mean(1)], 1)


def plains(store, raw, lines, out):
    from evaporation_again import both

    from wold.sources import Raw

    m, f = load_manifest(store, "open"), fetch(plain_gate.BRITAIN, "open", store).fields
    h = [c["name"] for c in m["classes"]].index("floodplain")
    pet = both(store, Raw.default(download=False))
    ok = allowed(f) & (np.nan_to_num(f["site_fraction[class]"][..., h]) > 0.08) & (f["superficial_class"] != SUPERFICIAL.index("peat")) & np.isfinite(f["bedrock_class"]) & np.isfinite(pet["sun"]).all(-1) & (f["elevation"] > 10)
    at = np.argwhere(ok)
    at = at[np.sort(np.random.default_rng(12).permutation(len(at))[:MANY])]
    p, g = _places(((store, str(k), m, {key: v[r, c] for key, v in f.items()}) for k, (r, c) in enumerate(at)), "named", "mapped")
    p = replace(p, to_channel=np.full(len(at), 275.0))
    with ProcessPoolExecutor(CORES) as pool:
        levels = list(pool.map(one_floor, [(k, store, lines, p, g, at, pet[e][at[:, 0], at[:, 1]].astype(float)) for e in ("warmth", "sun") for k in FLOORS]))
    np.savez(out / "plain.npz", row=at[:, 0], col=at[:, 1], levels=np.minimum(np.stack(levels, 1), 3.0), arms=[f"{k}, {e}" for e in ("warmth", "sun") for k in FLOORS])


def rank(store, out, to, take=60):
    f = fetch(plain_gate.BRITAIN, "open", store).fields
    rain, rows = f["pr"].sum(-1), []
    for what in ("hill", "plain"):
        z = np.load(out / f"{what}.npz")
        r, c, b = z["row"], z["col"], bits(z["levels"])
        value = 100 * b / POUNDS[what] * (np.array([REACH.get(k, 0.9) for k in z["kind"]]) if what == "hill" else 0.9)
        ground = np.where(np.nan_to_num(f["drift_unit"][r, c]) > 0, np.array(DRIFT_UNITS)[np.nan_to_num(f["drift_unit"][r, c]).astype(int)], "none_mapped")
        ground = np.where(np.isin(ground, ["none_mapped", "unknown", "alluvium"]), np.array(ROCK_UNITS)[np.nan_to_num(f["rock_unit"][r, c]).astype(int)], ground)
        band = np.digitize(rain[r, c], [x[1] for x in RAIN[:-1]])
        print(f"{what}: {len(r)} squares; bits, tenth, middle, nine tenths {np.quantile(b, [0.1, 0.5, 0.9]).round(2)}; for 100 pounds {np.quantile(value, [0.1, 0.5, 0.9]).round(2)}")
        for k, (lo, hi) in enumerate(RAIN):
            print(f"   rain {lo} to {hi}: {np.sum(band == k)} squares, middle {np.median(b[band == k]):.2f} bits; arms' winter depth, middles", dict(zip(z["arms"].tolist(), np.median(z["levels"][band == k][..., 0], 0).round(2).tolist())), "summer", np.median(z["levels"][band == k][..., 1], 0).round(2).tolist())
        for name in np.unique(ground):
            q = ground == name
            if q.sum() >= 40:
                print(f"   {name:32s} {q.sum():5d} middle {np.median(b[q]):.2f} bits")
        # best first, a quarter from each band of rain, no two within 25 km, and no kind of ground more than a quarter of a band
        kind = z["kind"] if what == "hill" else ground
        for k in range(len(RAIN)):
            got = []
            for i in np.argsort(-value, kind="stable"):
                near = any(np.hypot(r[i] - r[j], c[i] - c[j]) < 25 for j in got)
                if band[i] == k and not near and sum(kind[i] == kind[j] for j in got) < -(-take // 16):
                    got.append(i)
                if len(got) == take // 4:
                    break
            rows += [{"square": named(r[i], c[i]), "campaign": what, "rain_mm": round(float(rain[r[i], c[i]])), "ground": ground[i], "bits": round(float(b[i]), 2), "bits_per_100_pounds": round(float(value[i]), 2), "at": i} for i in got]
    # set aside a fifth or so by the hash of the square's name, before any level. Those get no forecast in the list
    for x in rows:
        x["use"] = "set aside" if int(hashlib.sha256(("water tubes " + x["square"]).encode()).hexdigest(), 16) % 4 == 0 else "open"
        z, i = np.load(out / f"{x['campaign']}.npz"), x.pop("at")
        for j, season in enumerate(("winter", "summer")):
            x[season + "_m"] = "" if x["use"] != "open" else "; ".join(f"{v:.2f}" for v in z["levels"][i, :, j])
    with open(to, "w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: -x["bits_per_100_pounds"]))
    print(len(rows), "squares;", sum(x["use"] == "set aside" for x in rows), "set aside")


def near(store, x0, y0, x1, y1):
    """The ground of a box, km on the National Grid, square by square, and the levels of the same arms on its hillsides. For planning one campaign."""
    b = [float(v) for v in (x0, y0, x1, y1)]
    s = leak_map.country(store, os.environ["WOLD_RAW_PATH"].split(":")[0])
    f = fetch(plain_gate.BRITAIN, "open", store).fields
    x, y = s["col"] + 0.5, 1229.5 - s["row"]
    pick = np.flatnonzero((x > b[0]) & (x < b[2]) & (y > b[1]) & (y < b[3]))
    ends, got = leak_map.ranges(s["kind"], s["fine"], "flows")[pick], []
    for asked in ("warmth", "sun"):
        for part in (0, 2, 4):
            got.append(leak_map.one(({k: s[k][pick] for k in ("tas", "pr", asked)}, s["tan"][pick, part], s["way"][pick, part], s["texture"][pick], ends, (leak_map.SIDE, leak_map.SOIL_M, asked, False), 0)))
    print("square, m over the sea, rain, spare by the sun, mm; rock; drift; wettest fifth, middle, driest: slope | winter depth, tight and leaky, by warmth | by the sun | summer by the sun")
    for k, i in enumerate(pick):
        r, c = s["row"][i], s["col"][i]
        rock, drift = ROCK_UNITS[int(np.nan_to_num(f["rock_unit"][r, c]))], DRIFT_UNITS[int(np.nan_to_num(f["drift_unit"][r, c]))]
        say = "; ".join(f"{s['tan'][i, p]:.2f} | {got[j][k, 0, 0]:.2f} {got[j][k, 0, 1]:.2f} | {got[j + 3][k, 0, 0]:.2f} {got[j + 3][k, 0, 1]:.2f} | {got[j + 3][k, 1, 0]:.2f} {got[j + 3][k, 1, 1]:.2f}" for j, p in enumerate((0, 2, 4)))
        print(named(r, c), f"{f['elevation'][r, c]:.0f} {s['pr'][i].sum():.0f} {(s['pr'][i] - s['sun'][i]).sum():.0f}", rock, drift, say)


if __name__ == "__main__":
    t0, what, args = time.time(), sys.argv[1], sys.argv[2:]
    if what in ("hills", "plains"):
        Path(args[-1]).mkdir(parents=True, exist_ok=True)
        args[-1] = Path(args[-1])
    elif what == "rank":
        args[1] = Path(args[1])
    {"hills": hills, "plains": plains, "rank": rank, "near": near}[what](*args)
    print(f"{time.time() - t0:.0f} s")
