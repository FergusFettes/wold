"""Share of Scottish ground under more than 50 cm of peat: the soil map's 23 % beside the survey's blind pits (pits_share.yaml). `read` is run once, on a commit that has been read by another.

Same paths as pits_scots.py, whose fetch and layer rules are used. OWN is a folder for what is made here; WET the other reading's, for its grown Britains. One process.
uv run --with scikit-learn python experiments/pits_share.py try                                made-up pits
uv run --with scikit-learn python experiments/pits_share.py places OWN DEAL STORE              the map at the pits' squares, and today's numbers; no layer is read
uv run --with scikit-learn python experiments/pits_share.py plan RANGE OWN WET NAME...         the error to expect, what each truth would do to the mark, and what drains and spades took
uv run --with scikit-learn python experiments/pits_share.py read OWN DEAL FROZEN               fetches the pits once and tells all. FROZEN is the commit that was read"""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pits_scots as ps

DEEP, PEAT, SHORT = 50, 600, 70  # cm, more than; g/kg of organic matter; cm
MARK = (14.0, 23.0, 28.0)  # % of ground, leak_marks.yaml
KEPT = 0.76  # of natural deep peat still over 50 cm after the worst loss (`plan`)
MINE = tuple(
    f"experiments/{v}" for v in ("pits_share.py", "pits_share.yaml", "pits_scots.py")
)


def walk(v):
    """Cm of peat in layers from `kinds`: as sampled; by the halfway line, None if it cannot say; and were all unsampled ground peat."""
    start = next((j for j, w in enumerate(v) if w[2] != "mineral"), None)
    if not v:
        return 0.0, None, np.inf
    if start is None or v[start][2] == "rock":
        return 0.0, 0.0, float(v[0][0] if start != 0 else 0)
    over = max((w[1] for w in v[:start]), default=0)
    if over > ps.THIN:
        return 0.0, 0.0, 0.0
    if v[start][2] == "unknown":
        return 0.0, None, np.inf
    hidden = (
        start > 0 and v[start][0] > ps.THIN
    )  # under a thin mineral skin and unsampled ground
    top, foot = v[start][:2]
    for w in v[start + 1 :]:
        if w[2] == "peat":
            foot = max(foot, w[1])
            continue
        low = float(foot - top)
        if w[2] == "unknown":
            return low, float(foot - over) if foot - over > DEEP else None, np.inf
        end = max(w[0], foot)
        half = end if w[2] == "rock" else (foot + end) / 2
        return low, 0.0 if hidden else half - over, float(end - over)
    thick = ps.CUT if foot >= SHORT else foot - over
    return float(foot - top), 0.0 if hidden else float(thick), np.inf


def deep(layers, least=PEAT):
    """Over DEEP or not: surely, by the main rule (None if it cannot say), and possibly."""

    def filled(x):
        return [
            {**v, "organic": x}
            if v["organic"] is None and not ps.letter(v["name"])
            else v
            for v in layers
        ]

    low = walk(ps.kinds(filled(0), least))[0] > DEEP
    main = walk(ps.kinds(layers, least))[1]
    high = walk(ps.kinds(filled(1000), least))[2] > DEEP
    main = None if main is None else main > DEEP
    return low and main is not False, main, high or bool(main)


# ---- the map's side


def soil_map(store):
    """By square: share under peat, share with soil on it (neither rock, scree nor left blank), share never ploughed; and the building squares."""
    import geopandas as gpd
    import peat_missed as pm
    from rasterio.features import rasterize

    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.store import fetch

    raw = Raw.default(download=False)
    peat = pm.scottish_soils(raw)["peat"]
    path = raw.find("hutton/soils250k_v1_4.zip").resolve()
    of = pm.Grid("EPSG:27700", 200, *pm.BRITAIN)
    g = gpd.read_file(
        f"/vsizip/{path}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp",
        columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSSG13_")],
    )
    v = (
        sum(
            g[f"PCENT{i}"].astype(float).fillna(0)
            * ~g[f"MSSG13_{i}"].fillna("").isin(["Rock", "Scree"])
            for i in range(1, 9)
        )
        / 100
    )
    fine = rasterize(
        zip(g.geometry, v, strict=True),
        of.shape,
        fill=np.nan,
        transform=of.transform,
        dtype="float32",
    )
    soil = np.nanmean(
        fine.reshape(1230, 5, 660, 5).swapaxes(1, 2).reshape(1230, 660, 25), -1
    )
    f = fetch(BRITAIN, "open", store).fields
    free = np.nan_to_num(f["site_fraction[class]"])[:, :, 3:].sum(-1)
    with np.load("checks/data/peat_map.npz") as z:
        build = z["part"] == 1
    return peat, np.where(np.isfinite(peat), soil, np.nan), free, build


def dealt(path):
    r = [q for q in csv.DictReader(open(path)) if q["use"] == "b_share"]
    if len(r) != 144 or any(q["part"] != "build" for q in r):
        raise ValueError("not the deal of 144 building pits")
    return np.array([int(q["profile_id"]) for q in r]), np.array(
        [(1229 - int(q["y"]) // 1000, int(q["x"]) // 1000) for q in r]
    )


def places(own, deal, store):
    ids, at = dealt(deal)
    peat, soil, free, build = soil_map(store)
    on = build & np.isfinite(peat)
    hidden = np.maximum(peat - free, 0)
    print(
        f"  the map on {on.sum()} building squares: {100 * peat[on].mean():.1f} % of the ground is peat, {100 * soil[on].mean():.1f} % has soil; at least {100 * hidden[on].mean():.1f} points of the peat lie where wold has farmland, {100 * (peat * (1 - free))[on].mean():.1f} if it were spread alike"
    )
    r, c = at.T
    known = np.isfinite(peat[r, c])
    print(
        f"  at the {len(at)} pits' squares: {100 * peat[r, c][known].mean():.1f} % peat, {100 * soil[r, c][known].mean():.1f} % soil; {(~known).sum()} off the soil map"
    )
    today = ps.numbers("GB-SCT-NSIS1")
    now = np.array(
        [today.get((int(x) * 1000, int(1229 - y) * 1000), -1) for y, x in at]
    )
    print(f"  {(now >= 0).sum()} of the pits found in the service by place")
    Path(own).mkdir(parents=True, exist_ok=True)
    np.savez(
        Path(own) / "places.npz",
        id=ids,
        now=now,
        at=at,
        peat=peat[r, c],
        soil=soil[r, c],
    )


# ---- the judgement


def ends(x, p, rng):
    """Scotland's share, %, were the map mended by the pits: its 23 plus what they hold over it at the same squares; with 5 to 95 % and then 1 to 99 % by 50 km blocks drawn again. A pit stands for soil alone, so it is brought down to the whole ground."""
    on = np.isfinite(p["peat"]) & np.isfinite(x)
    gap = 100 * (x[on] * p["soil"][on] - p["peat"][on])
    wide = np.quantile(
        ps.again(gap, np.ones(on.sum()), p["at"][on], rng),
        (0.05, 0.95, 0.01, 0.99),
    )
    return [max(MARK[1] + v, 0.0) for v in (gap.mean(), *wide)]


def rule(main, least, most):
    """What becomes of the mark. Each is as `ends` gives it: by the main rule, with no doubtful pit deep, and with all."""
    low, high = min(main[1], least[1]), max(main[2], most[2])
    at = MARK[1]
    if at < min(main[3], least[3]) or at > max(main[4], most[4]):
        return "moved", (low, main[0], high)
    if at < main[1] or at > main[2]:
        return "not settled, widened", (min(MARK[0], low), at, max(MARK[2], high))
    new = max(MARK[0], low), at, min(MARK[2], high)
    return ("left" if new == MARK else "narrowed"), new


def plan(folder, own, wet, *names):
    from scipy.stats import norm

    p = {k: v for k, v in np.load(Path(own) / "places.npz").items()}
    on, rng = np.isfinite(p["peat"]), np.random.default_rng(4)
    chance = np.where(on, p["peat"] / np.maximum(p["soil"], 0.01), np.nan)
    for text, way in {
        "the map right about places": chance,
        "the map no guide to places": np.where(on, np.nanmean(chance), np.nan),
    }.items():
        for times in (0.5, 0.65, 0.8, 1.0, 1.25):
            said, got = [], []
            for _ in range(400):
                x = (rng.random(len(way)) < np.minimum(way * times, 1)).astype(float)
                e = ends(x, p, rng)
                got.append(e)
                said.append(rule(e, e, e)[0])
            g = np.array(got)
            print(
                f"  {text}, truth {times} times it: {np.median(g[:, 0]):.0f} % ({np.median(g[:, 1]):.0f} to {np.median(g[:, 2]):.0f}); "
                + ", ".join(f"{k} {said.count(k) / 4:.0f} %" for k in sorted(set(said)))
            )
    q, z = ps.grown(folder, wet, names)
    x = ps.SCATTER * norm.ppf((np.arange(41) + 0.5) / 41) - ps.SCATTER**2 / 2
    for name in names:
        hole = 100 * z[name, 0][..., None] * np.exp(x)
        over = lambda cm: np.average(  # noqa: E731
            np.nanmean(np.where(np.isnan(hole), np.nan, hole > cm), (1, 2)),  # noqa: B023
            weights=q["free"],
        )
        (cut, _), (worn, gone) = ps.LOST
        print(
            f"  {name}: {100 * over(DEEP):.0f} % of wet unploughed ground over 50 cm; after the worst loss {1 - cut - worn * (1 - over(DEEP + 100 * gone) / over(DEEP)):.2f} of it still is"
        )


# ---- the one look


def read(own, deal, frozen):
    raw = Path(own) / "share-raw.json"
    if raw.exists():
        raise SystemExit("the pits have been read: one look was given")
    held = [
        subprocess.run(["git", "show", f"{frozen}:{v}"], capture_output=True)
        for v in MINE
    ]
    pushed = subprocess.run(
        ["git", "branch", "-r", "--contains", frozen], capture_output=True, text=True
    ).stdout
    if (
        len(frozen) < 7
        or "origin/" not in pushed
        or any(
            h.returncode or h.stdout != Path(v).read_bytes()
            for h, v in zip(held, MINE, strict=True)
        )
    ):
        raise SystemExit(
            "the scripts or the rule are not as they were at the pushed commit that was read"
        )
    if not hashlib.sha256(Path(deal).read_bytes()).hexdigest().startswith(ps.DEAL):
        raise SystemExit("the deal has changed")
    p = {k: v for k, v in np.load(Path(own) / "places.npz").items()}
    ids, at = dealt(deal)
    if not (np.array_equal(ids, p["id"]) and np.array_equal(at, p["at"])):
        raise SystemExit("not the pits that were dealt")
    want = p["now"].tolist()
    rows = ps.ask([v for v in want if v >= 0], "GB-SCT-NSIS1")
    if not rows:
        raise SystemExit("the service gave no layer of this set: nothing was seen")
    raw.write_text(json.dumps(rows))
    judge(ps.pits(rows, want), p)


def judge(got, p):
    """Only sums are printed."""
    ids, rng = p["now"].tolist(), np.random.default_rng(5)
    for text, least in (("peat", PEAT), ("from 35 % organic, told only", 350)):
        d = [deep(got.get(j, []), least) for j in ids]
        sure = np.array([float(v[0]) for v in d])
        main = np.array([np.nan if v[1] is None else float(v[1]) for v in d])
        may = np.array([float(v[2]) for v in d])
        told = [ends(x, p, rng) for x in (main, sure, may)]
        print(
            f"  {text}: of {len(ids)} pits {np.nansum(main):.0f} are deep, {sure.sum():.0f} surely and {may.sum():.0f} at most; {np.isnan(main).sum()} not known. Plain share {100 * np.nanmean(main):.1f} %"
        )
        for k, e in zip(
            ("main", "no doubtful pit deep", "every doubtful pit deep"),
            told,
            strict=True,
        ):
            print(
                f"    Scotland by the map mended, {k}: {e[0]:.1f} % ({e[1]:.1f} to {e[2]:.1f})"
            )
        if least == PEAT:
            what, (low, at, high) = rule(*told)
            print(
                f"    THE MARK IS {what.upper()}: {at:.0f} % ({low:.0f} to {high:.0f}) as the ground was surveyed; for a natural Britain the top is {high / KEPT:.0f}"
            )


def attempt():
    def layer(top, foot, organic, name=None):
        return {
            "top": top,
            "foot": foot,
            "organic": organic,
            "name": name,
            "surface": False,
        }

    y, n, q = True, False, None
    made = {  # layers; deep surely, by the main rule, possibly
        "mineral": ([layer(0, 20, 80), layer(20, 60, 20)], (n, n, n)),
        "peat to 90 and nothing below": ([layer(0, 90, 950)], (y, y, y)),
        "peat to 51 on mineral": ([layer(0, 51, 950), layer(51, 70, 30)], (y, y, y)),
        "peat to 50 on mineral": ([layer(0, 50, 950), layer(50, 70, 30)], (n, n, n)),
        "peat to 60 and nothing below": ([layer(0, 60, 950)], (y, y, y)),
        "peat to 40 and nothing below": ([layer(0, 40, 950)], (n, n, y)),
        "peat to 40 on rock": (
            [layer(0, 40, 950), layer(40, 41, None, "R")],
            (n, n, n),
        ),
        "samples, mineral at 75": (
            [layer(5, 15, 900), layer(35, 45, 900), layer(75, 85, 30)],
            (n, y, y),
        ),
        "samples, mineral at 55": (
            [layer(5, 15, 900), layer(35, 45, 900), layer(55, 65, 30)],
            (n, n, y),
        ),
        "samples, mineral at 50": (
            [layer(5, 15, 900), layer(25, 35, 900), layer(50, 65, 30)],
            (n, n, n),
        ),
        "first sample at 20, peat to 65": (
            [layer(20, 30, 900), layer(55, 65, 900), layer(65, 75, 30)],
            (n, y, y),
        ),
        "first sample at 60, mineral": ([layer(60, 70, 30)], (n, n, y)),
        "peat to 30, no value, mineral at 80": (
            [layer(0, 30, 900), layer(30, 80, None), layer(80, 90, 20)],
            (n, q, y),
        ),
        "peat to 30, no value, mineral at 45": (
            [layer(0, 30, 900), layer(30, 45, None), layer(45, 90, 20)],
            (n, q, n),
        ),
        "peat to 60, then no value": (
            [layer(0, 60, 900), layer(60, 80, None)],
            (y, y, y),
        ),
        "no value to 60 on mineral": (
            [layer(0, 60, None), layer(60, 80, 20)],
            (n, n, y),
        ),
        "no value at all": ([layer(0, 60, None)], (n, q, y)),
        "no layers": ([], (n, q, y)),
        "peat under 30 cm of silt": ([layer(0, 30, 50), layer(30, 99, 900)], (n, n, n)),
        "peat under 8 cm of silt": ([layer(0, 8, 50), layer(8, 80, 900)], (y, y, y)),
        "loamy top of 45 % to 60": ([layer(0, 60, 450), layer(60, 80, 30)], (n, n, n)),
    }
    for name, (layers, want) in made.items():
        got = deep(layers)
        assert got == want, (name, got, want)
    rng = np.random.default_rng(6)
    # 142 squares of a map that is right, half right and wrong about amount
    at = np.column_stack([rng.integers(0, 600, 300), rng.integers(0, 400, 300)])
    p = {"at": at, "peat": np.repeat([0.0, 0.46], 150), "soil": np.ones(300)}
    true = (rng.random(300) < p["peat"]).astype(float)
    none = np.zeros(300)
    assert rule(*[ends(none, p, rng)] * 3)[0] == "moved"
    assert rule(*[ends(true, p, rng)] * 3)[0] in ("narrowed", "left")
    assert rule((10, 6, 14, 5, 15), (10, 6, 14, 5, 15), (20, 16, 24, 15, 25)) == (
        "not settled, widened",
        (6, 23.0, 28.0),
    )
    assert rule(*[(23, 10, 35, 8, 37)] * 3) == ("left", MARK)
    assert rule((21, 17, 25, 15, 27), (20, 16, 24, 14, 26), (22, 18, 26, 16, 28)) == (
        "narrowed",
        (16, 23.0, 26),
    )
    assert rule(*[(18, 14, 22, 12, 24)] * 3) == (
        "not settled, widened",
        (14, 23.0, 28.0),
    )
    print(f"  {len(made)} made-up pits and the rule for the mark as they should be")


if __name__ == "__main__":
    {"try": attempt, "places": places, "plan": plan, "read": read}[sys.argv[1]](
        *sys.argv[2:]
    )
