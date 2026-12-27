"""How much rain the ground under hill soil lets down, told by where Scotland's soils are held wet (hill_ground.yaml).

uv run python experiments/hill_ground.py STORE SOILS build     building squares; STORE a folder with open/manifest.json, SOILS the Hutton Institute's zip
uv run python experiments/hill_ground.py STORE SOILS test      the frozen rule on squares held back
uv run python experiments/hill_ground.py STORE SOILS south     beside borings of England and Wales, by numbers already printed
A fourth word, gleys, scores the same squares with pans counted free (the \"gleys alone\" lines of the yaml)."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

from wold.grid import Grid
from wold.store import fetch, load_manifest

DATA = Path(__file__).parents[1] / "checks/data"
BRITAIN = (0, 0, 660_000, 1_230_000)
SHAPES = "Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp"
PARTS = {"build": 1, "test": 2}
HILL_M, ENOUGH, FEW = 200, 0.5, 100  # metres; the least share of a square that is soil of the three kinds; squares for a kind of ground to have a number of its own
WINTER = [11, 0, 1, 2]
# Left out whole, km east and north of the middle and half the width: Arran and nine pinewoods, whose peat maps are kept shut, and Carrifran
SHUT = ((197, 636, 17), (300, 816, 8), (297, 809, 8), (222, 801, 8), (187, 804, 8), (207, 789, 10), (220, 823, 10), (200, 855, 8), (182, 852, 8), (198, 866, 10), (315, 611, 5))


def soils(path: str, on: np.ndarray) -> dict[str, np.ndarray]:
    """Shares of each square's ground that are held wet, free and peat; nan where `on` is false, so nothing else is read out."""
    of = Grid("EPSG:27700", 200, *BRITAIN)
    g = gpd.read_file(f"/vsizip/{Path(path).resolve()}/{SHAPES}", columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_")])
    group, sub = ([g[f"{k}{i}"].fillna("") for i in range(1, 9)] for k in ("MSG13_", "MSSG13_"))
    pan = [s == "Peaty gleyed podzols" for s in sub]
    kinds = {"gley": [(q == "Gleys") & (s != "Saline gleys") for q, s in zip(group, sub, strict=True)], "pan": pan,
             "free": [q.isin(("Brown Soils", "Brown soils", "Podzols")) & ~w for q, w in zip(group, pan, strict=True)], "peat": [q.str.endswith("peats") for q in group]}
    fine_on, out = np.repeat(np.repeat(on, 5, 0), 5, 1), {}
    for name, yes in kinds.items():
        v = sum(g[f"PCENT{i + 1}"].astype(float).fillna(0) * yes[i] for i in range(8)) / 100
        fine = rasterize(zip(g.geometry, v, strict=True), of.shape, fill=np.nan, transform=of.transform, dtype="float32")
        blocks = np.where(fine_on, fine, np.nan).reshape(1230, 5, 660, 5).swapaxes(1, 2).reshape(1230, 660, 25)
        n = np.isfinite(blocks).sum(-1)
        out[name] = np.where(n > 12, np.nansum(blocks, -1) / np.maximum(n, 1), np.nan)
    return out


def read(store: str, path: str, part: str, where: bool = False) -> dict:
    f, m = fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    on = (np.load(DATA / "peat_map.npz")["part"] == PARTS[part]) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1) & np.isfinite(f["slope"]) & (np.nan_to_num(f["land_fraction"]) > 0.9)
    row, col = np.indices(on.shape)
    north, east = 1229.5 - row, col + 0.5
    for x, y, half in SHUT:
        on &= (abs(east - x) > half) | (abs(north - y) > half)
    s = soils(path, on)
    soil = s["gley"] + s["pan"] + s["free"]
    on &= np.nan_to_num(soil) >= ENOUGH
    rock, drift = (np.array(m["fields"][k]["enum"])[np.nan_to_num(f[k][on]).astype(int)] for k in ("rock_unit", "drift_unit"))
    spare = f["pr"][on].astype(float) - f["pet"][on]
    r, c = np.nonzero(on)
    at = {"row": r, "col": c} if where else {}
    return at | {"held": ((s["gley"] + s["pan"]) / np.maximum(soil, 1e-9))[on], "gley": (s["gley"] / np.maximum(soil, 1e-9))[on], "peat": s["peat"][on], "rock": rock, "drift": drift,
            "year": np.maximum(spare, 0).sum(-1) / 365.25, "winter": spare[:, WINTER].sum(-1) / 121.25, "slope": f["slope"][on].astype(float), "high": f["elevation"][on], "tas": f["tas"][on].mean(-1),
            "block": r // 100 * 100 + c // 100, "small": r // 20 * 1000 + c // 20}


ROCKS = {"dalradian": "Dalradian", "moine": "Moine", "torridonian": "Torridonian", "gneiss_migmatite": "gneiss", "felsic_igneous": "granite", "mafic_igneous": "basalt", "volcaniclastic": "basalt",
         "old_red_scotland": "Old Red", "conglomerate_breccia": "Old Red", "older_hard_rock": "old slate and grit"}  # the rest: softer rock, coal rocks with it
TILL, LOOSE = ("till", "clayey_till", "other_diamicton"), {"glaciofluvial_sand_gravel": "gravel", "river_terrace": "gravel", "alluvium": "river mud", "peat": "peat by the geology"}
WEAK, DRAWS = 1e-3, 200  # how hard a kind's number is drawn to the middle of all; redraws of whole 100 km squares


def kinds(s: dict) -> np.ndarray:
    """Till or bare ground by the rock below; other drift by itself."""
    rock = np.array([ROCKS.get(r, "softer rock") for r in s["rock"]])
    return np.array([f"till on {r}" if d in TILL else f"bare {r}" if d == "none_mapped" else LOOSE.get(d, "other drift") for d, r in zip(s["drift"], rock, strict=True)])


def fit(x: np.ndarray, y: np.ndarray, own: int) -> np.ndarray:
    """A share as the normal curve of a sum, by likelihood; the last `own` columns are kinds."""
    weak = np.r_[np.full(x.shape[1] - own, 1e-6), np.full(own, WEAK)]

    def miss(b):
        z = x @ b
        p = np.clip(norm.cdf(z), 1e-9, 1 - 1e-9)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean() + (weak * b * b).sum(), -(x.T @ ((y - p) / (p * (1 - p)) * norm.pdf(z))) / len(y) + 2 * weak * b

    return minimize(miss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


RULES = {"one share": "", "rain": "w", "slope": "s", "kind of ground": "k", "rain and slope": "ws", "rain, slope, kind": "wsk", "rain, slope, warmth": "wst"}


def table(s: dict, rule: str, names: np.ndarray, water: str = "year") -> np.ndarray:
    has = {"w": np.log(np.maximum(s[water], 0.1)), "s": np.tan(np.radians(s["slope"])), "t": s["tas"]}
    x = np.stack([np.ones(len(s["held"]))] + [v for k, v in has.items() if k in rule], 1)
    return np.hstack([x, (kinds(s)[:, None] == names).astype(float)]) if "k" in rule else x


def leaks(b: np.ndarray, names: np.ndarray) -> dict[str, float]:
    """The spare rain, mm a day, at which half of flat ground of each kind is held."""
    return {n: float(np.exp(-(b[0] + v) / b[1])) for n, v in zip(names, b[3:], strict=True)}


def told(learn: dict, on: dict, names: np.ndarray) -> dict[str, np.ndarray]:
    """Each rule's share for `on`, each 100 km square from the squares of `learn` outside it."""
    out = {}
    for name, rule in RULES.items():
        x, z, p = table(learn, rule, names), table(on, rule, names), np.empty(len(on["held"]))
        for b in np.unique(on["block"]):
            use, own = learn["block"] != b, on["block"] == b
            p[own] = norm.cdf(z[own] @ fit(x[use], learn["held"][use], len(names) if "k" in rule else 0))
        out[name] = p
    return out


def ahead(score: np.ndarray, yes: np.ndarray) -> float:
    n = yes.sum()
    return float((rankdata(score)[yes].sum() - n * (n + 1) / 2) / (n * (~yes).sum()))


def redraws(block: np.ndarray):
    of, rng = [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(0)
    return [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]


def score(p: dict, s: dict) -> None:
    y, most = s["held"], s["held"] >= 0.5
    miss = {k: (v - y) ** 2 for k, v in p.items()}
    for k, v in p.items():
        cut = np.quantile(v, 1 - most.mean())
        print(f"  {k:22s} squared miss {miss[k].mean():.4f}, {miss[k].mean() / miss['one share'].mean():.2f} of one share's; rank {ahead(v, most):.3f}; at an even cut finds {(v > cut)[most].mean():.2f} of wet squares, leaves {(v <= cut)[~most].mean():.2f} of dry")
    for a, b in (("rain and slope", "rain, slope, kind"), ("one share", "rain, slope, kind"), ("rain, slope, kind", "rain, slope, warmth")):
        d = [(miss[a] - miss[b])[q].mean() / miss[a][q].mean() for q in redraws(s["block"])]
        print(f"  {b} under {a}: {(miss[a] - miss[b]).mean() / miss[a].mean():.3f} of its miss, nine in ten {np.percentile(d, 5):.3f} to {np.percentile(d, 95):.3f}")


def numbers(s: dict, names: np.ndarray) -> dict[str, float]:
    """The leak of each kind on flat ground, with its range, by the year's spare rain and by winter's."""
    out = {}
    for water in ("year", "winter"):
        x = table(s, "wsk", names, water)
        b = fit(x, s["held"], len(names))
        draws = np.array([(*leaks(v, names).values(), 1 / v[1], np.exp(-v[0] / v[1]), -v[2] / v[1]) for v in (fit(x[q], s["held"][q], len(names)) for q in redraws(s["block"]))])
        lo, hi = np.percentile(draws, [5, 95], axis=0)
        mid = np.r_[list(leaks(b, names).values()), 1 / b[1], np.exp(-b[0] / b[1]), -b[2] / b[1]]
        print(f"by the {water}'s spare rain, mm a day: middle ground {mid[-2]:.2f} ({lo[-2]:.2f} to {hi[-2]:.2f}); spread, log {mid[-3]:.2f} ({lo[-3]:.2f} to {hi[-3]:.2f}); a slope lets go exp({mid[-1]:.1f} x tangent) as much ({lo[-1]:.1f} to {hi[-1]:.1f})")
        for i, n in enumerate(names):
            on = kinds(s) == n
            print(f"  {n:28s} {mid[i]:.2f} ({lo[i]:.2f} to {hi[i]:.2f}); {on.sum()} squares in {len(set(s['block'][on]))} of 100 km, held {s['held'][on].mean():.2f}")
        out[water] = leaks(b, names)
    return out["year"]


def gleys_alone(s: dict) -> dict:
    """The same squares with pans counted free: held is gleys over gleys and free soil."""
    return s | {"held": s["gley"] / np.maximum(s["gley"] + 1 - s["held"], 1e-9)}


def main(store: str, path: str, part: str, gleys: bool = False) -> None:
    build = read(store, path, "build")
    for zone, on in (("hills over 200 m", lambda s: s["high"] >= HILL_M), ("all ground", lambda s: s["high"] > -99)):
        a = {k: v[on(build)] for k, v in build.items()}
        names = np.array([k for k in np.unique(kinds(a)) if (kinds(a) == k).sum() >= FEW])
        s = a
        if part == "test":
            s = read(store, path, part)
            s = {k: v[on(s)] for k, v in s.items()}
        print(f"\n{zone}, {part}: {len(s['held'])} squares in {len(set(s['block']))} squares of 100 km; held {s['held'].mean():.2f}, gley {s['gley'].mean():.2f} of soil that is no peat, bare rock or river mud")
        score(told(a, s, names), s)
        if gleys:
            print(f"{zone}, gleys alone, pans counted free:")
            score(told(gleys_alone(a), gleys_alone(s), names), gleys_alone(s))
        mine = numbers(s, names)
        if part == "test":
            first = leaks(fit(table(a, "wsk", names), a["held"], len(names)), names)
            enough = [n for n in names if (kinds(s) == n).sum() >= FEW]
            off = np.array([abs(np.log(mine[n] / first[n])) for n in enough])
            print(f"leaks set afresh here lie within 1.5 times the building ones for {np.sum(off < np.log(1.5))} of {len(enough)} kinds; the order agrees at {np.corrcoef(rankdata([mine[n] for n in enough]), rankdata([first[n] for n in enough]))[0, 1]:.2f}")


def south(store: str, path: str) -> None:
    """The rule with no kind, set in Scotland, beside what hill_share.yaml prints for building borings of England and Wales: bare rock over 200 m, peat left out."""
    s = read(store, path, "build")
    s = {k: v[s["high"] >= HILL_M] for k, v in s.items()}
    b, f = fit(table(s, "ws", np.array([])), s["held"], 0), fetch(BRITAIN, "open", store).fields
    on = (np.arange(1230)[:, None] > 1230 - 540) & (f["elevation"] >= HILL_M) & (f["superficial_class"] == 0) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
    water = np.maximum(f["pr"][on].astype(float) - f["pet"][on], 0).sum(-1) / 365.25
    print(f"{on.sum()} squares south of 540 km, {np.median(water):.1f} mm a day to spare in the middle")
    for name, deg, seen in (("3 to 5", 4, 0.55), ("6 to 10", 8, 0.54), ("over 11", 15, 0.32)):
        print(f"  {name} degrees: rule {norm.cdf(b[0] + b[1] * np.log(water) + b[2] * np.tan(np.radians(deg))).mean():.2f}, borings {seen}")


if __name__ == "__main__":
    south(*sys.argv[1:3]) if sys.argv[3] == "south" else main(*sys.argv[1:4], gleys=len(sys.argv) > 4 and sys.argv[4] == "gleys")
