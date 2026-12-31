"""Does rain that passes a soil not yet full (`Engine(passes=2)`) mend the levels that turn before wold's soil lets go? (early_soil.yaml). The measure is deep_late.py's, unchanged.

uv run python experiments/early_soil.py flow      # soil outflow at each well under each rule, kept in out/early-soil. No level
uv run python experiments/early_soil.py made      # can the measure tell the rules apart at these wells? Made-up levels
uv run python experiments/early_soil.py score     # the wells
uv run python experiments/early_soil.py covers    # delay by the cover that really stands at 420 Dutch wells
uv run python experiments/early_soil.py after     # chosen with the score in sight: how much the plants drink, or when"""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import deep_late as D

OUT = D.ROOT / "out" / "early-soil"
GREEN = Path.home() / "wkt/wold-drought-green/out/green/cover.npz"
CROP = np.array([0.6, 0.6, 0.8, 1.0, 1.15, 1.1, 0.7, 0.35, 0.35, 0.35, 0.45, 0.55])  # winter cereal's thirst over grass's, by month, as rain_passes.py has it
ARMS = {"now": (0.0, 1.0), "passes": (2.0, 1.0), "crops": (0.0, CROP), "crops, passes": (2.0, CROP)}
SHARE = 0.71  # of grass's thirst in a year, what the cereal asks at these wells: 0.72 in the Netherlands, 0.70 in England
AFTER = {"less, all year": (0.0, SHARE), "cereal's season": (0.0, CROP / SHARE)}  # chosen with the score in sight: the two halves of `crops`
EARLIER = 15  # days, the rival: the outflow as now, sooner by this at every well
ALL = ("england", *D.LISTS)


def one(name, arm):
    """`name`'s wells with the engine of `arm`; everything else as deep_late.py makes it."""
    import checks.c2_4_water_table as c

    import wold.engine as w

    real, (power, thirst) = w.Engine, (ARMS | AFTER)[arm]

    def engine(*a, **k):
        e = real(*a, passes=power, **k)
        year = e.year
        e.year = lambda climate, keep=False: year(climate | {"pet": np.asarray(climate["pet"]) * thirst}, keep)
        return e

    c.Engine = w.Engine = engine
    lists = D.OUT / D.LISTS[1]
    D.OUT = OUT / arm
    D.OUT.mkdir(parents=True, exist_ok=True)
    (D.OUT / lists.name).write_text(lists.read_text())
    D.one(name)


def side_by_side(jobs, many=4):
    out = []
    for k in range(0, len(jobs), many):
        runs = [subprocess.Popen([sys.executable, "-W", "ignore", __file__, *map(str, j)], stdout=subprocess.PIPE, text=True) for j in jobs[k : k + many]]
        for r in runs:
            out.append(r.communicate()[0])
            print(out[-1], end="", flush=True)
            if r.returncode:
                raise SystemExit("one failed")
    return out


def flow():
    side_by_side([("one", n, a) for a in ARMS for n in ALL])


def rows_of(arm):
    D.OUT = OUT / arm
    return D.load()


def parts(rows, told):
    """The grounds judged, among wells whose level a store tells half of as the engine stands."""
    g, depth = D.groups(rows), np.array([r["depth"] for r in rows])
    keep = told >= D.FIT
    return {"Dutch sand": g["Dutch sand"] & keep, "chalk under 5 m": g["chalk"] & keep & (depth < 5), "chalk deeper": g["chalk"] & keep & (depth >= 5), "sandstone": g["sandstone"] & keep, "Dutch peaty": g["Dutch peaty"] & keep, "Dutch clay": g["Dutch clay"] & keep}


def middle(v, square, many=1000):
    """Middle, and its nine-in-ten range over squares drawn again."""
    names, r = np.unique(square), np.random.default_rng(0)
    at = {s: v[square == s] for s in names}
    m = [np.median(np.concatenate([at[s] for s in r.choice(names, len(names))])) for _ in range(many)]
    return np.median(v), *np.quantile(m, (0.05, 0.95))


def fits(arm):
    rows = rows_of(arm)
    np.save(OUT / f"fit {arm}.npy", [D.fitted(r["q"], r["y"]) for r in rows])


def tell(rows, f, base, arms):
    square = np.array([r["square"] for r in rows])
    for name, q in parts(rows, f[base][:, 2]).items():
        if q.sum() < 5:
            continue
        print(f"\n{name}: {q.sum()} wells, {len(set(square[q]))} squares")
        for a in arms:
            v = f[a][q]
            print(f"   {a:16s} delay {'{:+.0f} ({:+.0f} to {:+.0f})'.format(*middle(v[:, 0], square[q]))} d, half the wells {np.percentile(v[:, 0], [25, 75]).round()}; memory {np.median(v[:, 1]):.0f}; told {np.median(v[:, 2]):.3f}, less {base}'s, well by well {'{:+.3f} ({:+.3f} to {:+.3f})'.format(*middle(v[:, 2] - f[base][q, 2], square[q]))}, better at {np.mean(v[:, 2] > f[base][q, 2]):.2f}")
        early = np.median(f[base][q, 0]) + EARLIER
        print(f"   {'now, earlier':16s} delay {early:+.0f} d; told as {base}")


def score():
    side_by_side([("fits", a) for a in ARMS])
    tell(rows_of("now"), {a: np.load(OUT / f"fit {a}.npy") for a in ARMS}, "now", ARMS)


def made_one(truth, seed):
    """Levels made by one rule, read by both. Each well has the noise its own level shows."""
    base, rows = rows_of("now"), rows_of("passes")
    told = np.load(OUT / "told.npy")
    share = np.clip(1 - told, 0.05, 0.7)
    y = D.world(rows if truth == "passes" else base, "divide", 0.0, int(seed), share)
    if truth == "earlier":
        y = [np.where(np.isfinite(v), D.months_of(np.repeat(np.interp(np.arange(len(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)]), D.PER), -round(EARLIER / D.STEP)), np.nan) for v in y]
    f = {a: np.array([D.fitted(r["q"], v) if ok else (np.nan,) * 4 for r, v, ok in zip(s, y, told >= D.FIT, strict=True)]) for a, s in (("now", base), ("passes", rows))}
    square = np.array([r["square"] for r in rows])
    for name, q in parts(rows, told).items():
        gain = f["passes"][q, 2] - f["now"][q, 2]
        print(f"true {truth:8s} {seed} {name:16s} {q.sum():3d}: delay read as now {np.median(f['now'][q, 0]):+.0f}, by passes {np.median(f['passes'][q, 0]):+.0f}; told by passes less now {'{:+.3f} ({:+.3f} to {:+.3f})'.format(*middle(gain, square[q], 300))}, better at {np.mean(gain > 0):.2f}")


def made():
    np.save(OUT / "told.npy", np.load(D.ROOT / "out" / "deep-late" / "fits.npz")["fit"][:, 2])
    side_by_side([("made_one", t, s) for s in (1, 2) for t in ("now", "passes", "earlier")], 3)


def after():
    """Is it how much the cereal drinks, or when?"""
    side_by_side([("one", n, a) for a in AFTER for n in ALL])
    side_by_side([("fits", a) for a in AFTER])
    names = ("now", "crops", *AFTER)
    tell(rows_of("now"), {a: np.load(OUT / f"fit {a}.npy") for a in names}, "now", names)


def standing():
    """Cover at the first 420 Dutch wells by parcels booked in four years and the land map, where one kind holds more than half of the ground within 40 m."""
    c = np.load(GREEN)
    land, booked = c["land"], c["booked"]
    grass = np.char.startswith(np.char.lower(booked), "grasland")
    wild = np.char.startswith(booked, "Natuur")
    crop = ((booked != "") & (booked != "edge") & ~grass & ~wild).sum(1) >= 2
    kinds = {"crops": crop | ((land == "akkerland") & ~grass.any(1)), "grass": (grass.sum(1) >= 3) | ((land == "grasland") & (booked == "").all(1)), "heath": (land == "heide") | (wild.sum(1) >= 3), "wood": np.char.startswith(land, "bos")}
    many = np.bincount(c["owner"], minlength=len(c["id"]))
    return c["id"], {k: np.bincount(c["owner"][v], minlength=len(many)) > many / 2 for k, v in kinds.items()}


def covers():
    rows = rows_of("now")
    ids, kinds = standing()
    f = {a: np.load(OUT / f"fit {a}.npy") for a in ARMS}
    square, mine, sand = (np.array(v) for v in ([r["square"] for r in rows], [r["id"] for r in rows], [r["rock"] == "Dutch sand" for r in rows]))
    for k, on in kinds.items():
        q = sand & np.isin(mine, ids[on]) & (f["now"][:, 2] >= D.FIT)
        print(f"{k}: {q.sum()} wells on sand, {len(set(square[q]))} squares, depth {np.median([r['depth'] for r, z in zip(rows, q, strict=True) if z]):.1f} m")
        for a in ARMS if q.sum() >= 5 else ():
            print(f"   {a:14s} delay {'{:+.0f} ({:+.0f} to {:+.0f})'.format(*middle(f[a][q, 0], square[q]))} d; told less now's {'{:+.3f} ({:+.3f} to {:+.3f})'.format(*middle(f[a][q, 2] - f['now'][q, 2], square[q]))}, better at {np.mean(f[a][q, 2] > f['now'][q, 2]):.2f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]](*sys.argv[2:])
