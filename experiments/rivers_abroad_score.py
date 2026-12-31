"""The arms, the drop rule and the marks of experiments/rivers_abroad.yaml, for the build basins.

uv run --with pandas python experiments/rivers_abroad_score.py soil SPLIT.csv       # what leaves wold's soil, month by month, from the basins' own weather. No flow
uv run --with pandas python experiments/rivers_abroad_score.py rehearse SPLIT.csv   # the whole of `balance` and `score` on made-up flows of known kinds
uv run --with pandas python experiments/rivers_abroad_score.py balance SPLIT.csv    # THE FLOW, first look: the year alone, and who is dropped
uv run --with pandas python experiments/rivers_abroad_score.py score SPLIT.csv      # THE FLOW: the marks
uv run --with pandas python experiments/rivers_abroad_score.py after SPLIT.csv      # is the miss a slip? Looks taken after the marks
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rivers_abroad as ra

from wold import rivers

RAW = Path(__file__).parents[1] / "data/raw/rivers-abroad"
OUT = Path(__file__).parents[1] / "out/dutch/abroad"
SETS = {"CAMELS-DE": (1951, 2020), "CAMELS-DK": (1989, 2019)}
FULL, YEARS = 27, 10  # days that make a month whole; whole years a river must have
SHARE, SLOW, FAST = 0.42, rivers.RECORDED_DAYS, 45.0
SNOW, SHUFFLES, DRAWS = 0.15, 300, 4000
MARK = dict(month=0.13, swing=1.25, within=0.75)


def cube(path: Path, ids: list[str], first: int, last: int) -> dict[str, np.ndarray]:
    """A file of months as (basins, years, 12) by column, nan where a month is missing."""
    t = pd.read_csv(path, dtype={"gauge_id": str})
    t = t[t.gauge_id.isin(ids)]
    y, m = t.month.str[:4].astype(int).to_numpy(), t.month.str[5:7].astype(int).to_numpy() - 1
    on, at = (y >= first) & (y <= last), t.gauge_id.map({i: k for k, i in enumerate(ids)}).to_numpy()
    out = {}
    for c in t.columns[2:]:
        out[c] = np.full((len(ids), last - first + 1, 12), np.nan)
        out[c][at[on], y[on] - first, m[on]] = t[c].to_numpy(float)[on]
    return out


def evaporation(v, lat, high) -> np.ndarray:
    """wold's evaporation by the month from Germany's warmth, damp and light, with wind of 2 m/s at 2 m."""
    from wold.sources.climate import day_length, extraterrestrial, penman_monteith, steam

    shape = v["temperature_mean"].shape
    flat = lambda k: v[k].reshape(-1, 12)  # noqa: E731
    lat, high = np.repeat(lat, shape[1]), np.repeat(high, shape[1])
    sun = day_length(lat) * np.clip((flat("radiation_global_mean") * 0.0864 / extraterrestrial(lat) - 0.25) / 0.5, 0, 1)
    damp = flat("humidity_mean") / 100 * (steam(flat("temperature_max")) + steam(flat("temperature_min"))) / 2
    return penman_monteith(flat("temperature_mean"), flat("temperature_max") - flat("temperature_min"), sun, damp, 2.0 / (4.87 / np.log(67.8 * 10 - 5.42)), lat, high).reshape(shape)


def leaves(tas, pr, pet, settle: int = 3) -> np.ndarray:
    """What leaves the river checks' soil under grass, mm by month, (basins, years, 12), each basin on its own weather. `settle` years run first on the first year's."""
    from wold.engine import Engine, Places

    n = len(tas)
    one = np.ones((n, 1))
    e = Engine(Places(["cell"] * n, ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam")), ["fine"], ["off"], ["off"], cover="grass")
    out = np.empty(tas.shape)
    for y in range(-settle, tas.shape[1]):
        for m in range(12):
            before = e.books[0, :, 3].copy()
            e.month(*(v[:, max(y, 0), m][None] for v in (tas, pr, pet)))
            if y >= 0:
                out[:, y, m] = e.books[0, :, 3] - before
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    return out


def one_set(name: str, split: str) -> str:
    from wold.sources.climate import DAYS

    first, last = SETS[name]
    b = basins(split)
    b = b[b.set == name]
    v = cube(RAW / f"{name.lower()}_weather_build.csv", list(b.index), first, last)
    if name == "CAMELS-DE":
        tas, rain, pet = v["temperature_mean"], v["precipitation_mean"], evaporation(v, b.lat.to_numpy(), b.high.to_numpy())
    else:
        tas, rain, pet = v["temperature"], v["precipitation"], v["pet"] * DAYS
    if lost := int(np.isnan(tas + rain + pet).any((1, 2)).sum()):
        raise ValueError(f"{name}: {lost} basins lack weather in some month")
    pr = rain * DAYS
    off = leaves(tas, pr, pet)
    np.savez_compressed(OUT / f"{name}.npz", id=np.array(b.index, dtype=str), off=off, rain=pr.sum(2), pet=pet.sum(2))
    say = lambda a: " ".join(f"{x:.0f}" for x in np.percentile(a.sum(2).mean(1), [10, 50, 90]))  # noqa: E731
    return f"{name}, {len(b)} basins, {first} to {last}. Yearly, mm, at 10, 50, 90 % of basins: rain {say(pr)}, evaporation asked {say(pet)}, leaves the soil {say(off)}"


def basins(split: str) -> pd.DataFrame:
    """The build basins in use: rock shares, snow, height and block of 50 km."""
    s = pd.read_csv(split, dtype={"gauge_id": str}).query("use == 'yes' and part == 'build'").set_index("gauge_id")
    d, k = ra.germany(RAW), ra.denmark(RAW)
    k.index = k.index.astype(str)
    k = k.assign(chalk=0.0, limestone=0.0, loose=1.0)
    v = pd.concat([d, k]).drop(columns=["east", "north", "state"]).join(s[["set", "km2", "lon", "lat"]], how="inner")
    if len(v) != len(s):
        raise ValueError(f"{len(s) - len(v)} basins lack a description")
    v["block"] = (v.lon * 111 * 0.64 // 50).astype(int).astype(str) + "_" + (v.lat * 111 // 50).astype(int).astype(str)
    v["wait"] = v[list(rivers.RECORDED)].to_numpy() @ ra.SHARE
    v["known"] = (v.set == "CAMELS-DK") | (v.loose < 1 / 3)
    return v


def soil():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        print(*ex.map(one_set, SETS, [sys.argv[2]] * 2), sep="\n")


def waited(off, days) -> np.ndarray:
    """`off`, (basins, years, 12), after a store that empties by 1 - exp(-t / days) a month, as `rivers.wait` but through the years as they came. The first year is run ten times before."""
    r, s = np.exp(-rivers.YEAR_DAYS / 12 / days), np.zeros(len(off))
    run, out = np.concatenate([np.repeat(off[:, :1], 10, 1), off], 1).reshape(len(off), -1), []
    for m in run.T:
        s = s + m
        out.append((1 - r) * s)
        s = r * s
    return np.array(out).T.reshape(len(off), -1, 12)[:, 10:]


def whole_years(flow) -> np.ndarray:
    """Which years have all twelve months, for rivers with YEARS or more of them; none for the others."""
    on = np.isfinite(flow).all(2)
    return on & (on.sum(1) >= YEARS)[:, None]


def shape(v, on) -> np.ndarray:
    """The mean year of the years scored, over its own mean."""
    mean = np.where(on[..., None], v, 0).sum(1) / np.maximum(on.sum(1), 1)[:, None]
    return mean / np.maximum(mean.mean(1, keepdims=True), 1e-12)


def drop(rain, off, flow, on) -> dict[str, np.ndarray]:
    """Rivers left out, by the year alone. `rain` (basins, years), the others (basins, years, 12), mm."""
    year = lambda v: np.where(on, v, 0).sum(1) / np.maximum(on.sum(1), 1)  # noqa: E731
    q, p, left = year(np.nan_to_num(flow).sum(2)), year(rain), year(off.sum(2))
    enough = on.any(1)
    return {"too few whole years": ~enough, "more flow than rain": enough & (q > p), "under a fifth of what wold leaves": enough & (q < left / 5), "over five times it": enough & (q > 5 * left)}


def miss(made, real) -> tuple[np.ndarray, np.ndarray]:
    """Of each river: the mean miss of its months, and winter over summer, times out as a log. Nothing in summer is out without limit."""
    swing = lambda v: np.log(np.maximum(v[:, [11, 0, 1]].mean(1), 1e-9) / np.maximum(v[:, 5:8].mean(1), 1e-9))  # noqa: E731
    return np.abs(made - real).mean(1), np.abs(swing(made) - swing(real))


def store_swing(out, days, on) -> np.ndarray:
    """How far the store behind `waited`'s outflow moves between its highest and lowest month of the mean year, mm: it holds `days` of what it lets go. A water table moves by this over the yield."""
    s = np.where(on[..., None], out * days / (rivers.YEAR_DAYS / 12), 0).sum(1) / np.maximum(on.sum(1), 1)[:, None]
    return np.ptp(s, axis=1)


def drawn(less, block, seed: int = 1) -> tuple[float, float, float]:
    """The mean over rivers and its 5 and 95 % over whole blocks."""
    _, at = np.unique(block, return_inverse=True)
    total, count = np.bincount(at, less), np.bincount(at)
    pick = np.random.default_rng(seed).integers(0, len(count), (DRAWS, len(count)))
    return float(less.mean()), *np.percentile(total[pick].sum(1) / count[pick].sum(1), [5, 95])


def same_year(real, block) -> np.ndarray:
    """For each river the middle months of the rivers of the other blocks."""
    out = np.empty_like(real)
    for b in np.unique(block):
        out[block == b] = np.median(real[block != b], 0)
    return out / out.mean(1, keepdims=True)


def marks(b: pd.DataFrame, off, on, real, tell=print) -> dict[str, bool]:
    """Every arm and mark. `b` the basins, `off` what leaves the soil, `on` the years scored, `real` the measured mean year over its mean; dropped rivers already out."""
    slow, fast = waited(off, SLOW), waited(off, FAST)
    now, late = (np.where(on[..., None], v, 0).sum(1) for v in (off, slow))

    def part(wait):
        v = (1 - np.asarray(wait)[:, None]) * now + np.asarray(wait)[:, None] * late
        return v / np.maximum(v.mean(1, keepdims=True), 1e-12)

    block, wait = b.block.to_numpy(), b.wait.to_numpy()
    arms = {"same year": same_year(real, block), "one outlet": shape(fast, on), "one share for all": part(np.full(len(b), SHARE)), "rule by rock": part(wait)}
    got = {k: miss(v, real) for k, v in arms.items()}
    known, cold = b.known.to_numpy(), b.snow.to_numpy() >= SNOW
    rng, mixed = np.random.default_rng(2), np.zeros(len(b))
    groups = [np.flatnonzero(known & ~cold & (b.set == s).to_numpy()) for s in SETS]
    for _ in range(SHUFFLES):
        w = wait.copy()
        for g in groups:
            w[g] = wait[rng.permutation(g)]
        mixed += miss(part(w), real)[0] / SHUFFLES
    danish = (b.set == "CAMELS-DK").to_numpy()
    for name, k in {"SCORED": ~cold, "Germany": ~cold & ~danish, "Denmark": ~cold & danish, "rock known": ~cold & known, "snow 15 % and more, not scored": cold, "Danish, chalk under 20 m": danish & (b.chalk_d.to_numpy() < 20)}.items():
        if k.sum() < 5:
            tell(f"  {name}: {k.sum()} rivers, too few")
            continue
        tell(f"  {name}, {k.sum()} rivers in {len(set(block[k]))} blocks: each month's miss, middle (mean); winter over summer, times out; within 1.5")
        for a, (m, s) in got.items():
            tell(f"    {a:18s}{np.median(m[k]):.3f} ({m[k].mean():.3f})  {np.exp(np.median(s[k])):.2f}  {np.mean(s[k] <= np.log(1.5)):.0%}")
    ok, sure = ~cold, ~cold & known
    today = store_swing(fast, FAST, on)[ok]
    tell("  told, not judged: yearly swing of the water table over that of one outlet, middle river:", {k: round(float(np.median(v[ok] * store_swing(slow, SLOW, on)[ok] / today)), 2) for k, v in (("one share for all", np.full(len(b), SHARE)), ("rule by rock", wait))})
    month = {k: v[0] for k, v in got.items()}
    less = {"a, one share less one outlet": (month["one share for all"] - month["one outlet"], ok), "c, rock less rock shuffled": (month["rule by rock"] - mixed, sure), "c, rock less one share": (month["rule by rock"] - month["one share for all"], sure),
            "told: one share less same year": (month["one share for all"] - month["same year"], ok)}
    clear = {}
    for k, (v, at) in less.items():
        mean, low, high = drawn(v[at], block[at])
        clear[k] = bool(high < 0)
        tell(f"  {k}: {mean:+.4f} ({low:+.4f} to {high:+.4f})")
    m, s = (v[ok] for v in got["one share for all"])
    b_met = np.median(m) < np.median(month["same year"][ok]) and np.median(m) <= MARK["month"] and np.exp(np.median(s)) <= MARK["swing"] and np.mean(s <= np.log(1.5)) >= MARK["within"]
    out = {"a": clear["a, one share less one outlet"], "b": bool(b_met), "c": clear["c, rock less rock shuffled"] and clear["c, rock less one share"]}
    tell(f"  MARKS MET: {out}")
    return out


def read(split: str, flow_from: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Basins, their rain by year, what leaves the soil and the flow, mm, all on the years 1951 to 2020."""
    from wold.sources.climate import DAYS

    b, first, n = basins(split), 1951, 70
    rain, off, flow = np.zeros((len(b), n)), np.zeros((len(b), n, 12)), np.full((len(b), n, 12), np.nan)
    row = {i: k for k, i in enumerate(b.index)}
    for name, (a, z) in SETS.items():
        s = np.load(OUT / f"{name}.npz")
        at, ys = [row[i] for i in s["id"]], slice(a - first, z - first + 1)
        rain[at, ys], off[at, ys] = s["rain"], s["off"]
        q = cube(flow_from / f"{name.lower()}_flow_build.csv", list(s["id"]), a, z)
        value = next(v for k, v in q.items() if k != "days")
        mm = value * DAYS if name == "CAMELS-DE" else value * 86.4 / b.km2.to_numpy()[at][:, None, None] * DAYS
        flow[at, ys] = np.where(q["days"] >= FULL, mm, np.nan)
    return b, rain, off, flow


def balance(split: str, flow_from: Path = RAW, tell=print) -> np.ndarray:
    b, rain, off, flow = read(split, flow_from)
    on = whole_years(flow)
    out = drop(rain, off, flow, on)
    gone = np.any(list(out.values()), 0)
    year = lambda v: np.where(on, v, 0).sum(1) / np.maximum(on.sum(1), 1)  # noqa: E731
    ratio = year(np.nan_to_num(flow).sum(2)) / np.maximum(year(off.sum(2)), 1e-9)
    tell(f"dropped {gone.sum()} of {len(b)}:", {k: int(v.sum()) for k, v in out.items()})
    lead = np.where(b.known, b[["limestone", "sand and sandstone", "other"]].idxmax(axis=1), "not known")
    for name, k in ({s: (b.set == s).to_numpy() for s in SETS} | {r: lead == r for r in sorted(set(lead))}).items():
        v = ratio[k & on.any(1)]
        tell(f"  {name}: {k.sum()} rivers, {(gone & k).sum()} dropped; flow over what wold leaves, 10, 50, 90 %: {np.percentile(v, [10, 50, 90]).round(2)}")
    return ~gone


def score(split: str, flow_from: Path = RAW, tell=print) -> dict[str, bool]:
    b, _, off, flow = read(split, flow_from)
    k, on = balance(split, flow_from, lambda *a: None), whole_years(flow)
    return marks(b[k], off[k], on[k], shape(np.nan_to_num(flow), on)[k], tell)


def after(split: str) -> None:
    """Looks taken after the marks were read, to see whether the miss is a slip or real. No mark rests on them."""
    b, rain, off, flow = read(split, RAW)
    k = balance(split, tell=lambda *a: None)
    b, rain, off, flow, on = b[k], rain[k], off[k], np.nan_to_num(flow[k]), whole_years(flow)[k]
    real, year = shape(flow, on), [np.corrcoef(o[y].sum(1), q[y].sum(1))[0, 1] for o, q, y in zip(off, flow, on, strict=True)]
    arms = {"measured": real, "leaves the soil": shape(off, on), "one share": shape((1 - SHARE) * off + SHARE * waited(off, SLOW), on), "one outlet": shape(waited(off, FAST), on)}
    far = {n: np.abs(v - real).mean(1) for n, v in arms.items()}
    print("year by year, what leaves the soil against flow, r at 10, 50, 90 % of rivers:", np.percentile(year, [10, 50, 90]).round(2))
    print("each month's miss with the made year moved by -1, 0, 1 months:", {n: [round(float(np.median(np.abs(np.roll(arms[n], m, 1) - real).mean(1))), 3) for m in (-1, 0, 1)] for n in ("one share", "one outlet")})
    wet, danish = np.array([r[y].mean() for r, y in zip(rain, on, strict=True)]), (b.set == "CAMELS-DK").to_numpy()
    for name, at in {"Germany": ~danish, "Denmark": danish}.items():
        print(name, {n: np.median(v[at], 0).round(2).tolist() for n, v in arms.items()})
    for low, high in ((0, 700), (700, 800), (800, 1000), (1000, 9999)):
        at = (wet >= low) & (wet < high)
        swing = {n: round(float(np.median(v[at][:, [11, 0, 1]].mean(1) / np.maximum(v[at][:, 5:8].mean(1), 1e-9))), 1) for n, v in arms.items()}
        print(f"rain {low} to {high} mm, {at.sum()} rivers: miss", {n: round(float(np.median(far[n][at])), 3) for n in ("one share", "one outlet")}, "winter over summer", swing)


KINDS = {"one outlet of 45 days": dict(a=False, b=False, c=False), "one share for all": dict(a=True, b=True, c=False), "rock, five times as strong": dict(a=True, c=True)}


def rehearse():
    """Made-up flows go through files of the same form as the real ones. Each is a rule wold knows, with noise, gaps, and ten rivers that the drop rule must catch."""
    from wold.sources.climate import DAYS

    split, rng = sys.argv[2], np.random.default_rng(3)
    b, wrong = basins(split), []
    for kind, want in KINDS.items():
        to = OUT / "made-up"
        to.mkdir(exist_ok=True)
        for name, (a, _) in SETS.items():
            s = np.load(OUT / f"{name}.npz")
            c, off = b.loc[s["id"]], s["off"]
            wait = np.clip(SHARE + 5 * (c.wait.to_numpy() - c.wait.mean()), 0, 1) if "rock" in kind else np.clip(rng.normal(SHARE, 0.1, len(c)), 0, 1)
            v = waited(off, FAST) if "outlet" in kind else (1 - wait)[:, None, None] * off + wait[:, None, None] * waited(off, SLOW)
            v = v * np.exp(rng.normal(0, 0.15, v.shape) + rng.normal(0, 0.08, (len(v), 1, 12))) / DAYS
            v[:5] *= 20
            v[5:10] /= 20
            if name == "CAMELS-DK":
                v = v * c.km2.to_numpy()[:, None, None] / 86.4
            v[rng.random(v.shape) < 0.01] = np.nan
            i, y, m = np.nonzero(np.isfinite(v))
            pd.DataFrame({"gauge_id": s["id"][i], "month": [f"{a + p}-{q + 1:02d}" for p, q in zip(y, m, strict=True)], "days": 30, "flow": v[i, y, m]}).to_csv(to / f"{name.lower()}_flow_build.csv", index=False)
        print(f"MADE UP: {kind}")
        kept = balance(split, to, lambda *x: print("  ", *x))
        got = score(split, to)
        if (~kept).sum() < 20 or any(got[k] != v for k, v in want.items()):
            wrong.append(kind)
    print("the code finds what was put in:", not wrong, wrong)


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("soil", "rehearse"):
        globals()[what]()
    else:
        {"balance": balance, "score": score, "after": after}[what](sys.argv[2])
