"""One store for the soil and the table under it, at the Dutch wells already opened (experiments/one_store.yaml). Two drains as in standing_table.py.

uv run python experiments/one_store.py apart    # the drains held as slice 2 froze them; each change by itself, and with the measured evaporation
uv run python experiments/one_store.py curves   # what each water-holding curve gives
uv run python experiments/one_store.py build    # the drains set again, each square left out in turn; `build wold` and `build measured` do half each
"""

import itertools
import sys
import warnings
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dutch_table as dt
import dutch_table_get as get
import standing_table as st

from wold.engine import water as eq
from wold.engine.params import DAYS, TEXTURES, VALUE

STEPS = 20
GRID, DEEPEST = 0.01, 20.0  # m
EASY = VALUE["easy_share"]
BUCKET_FIRST, TABLE_FIRST, ALONE = 0, 1, 2
# Effective porosity by texture: Rawls, Brakensiek and Miller 1983, table 2. Clay loam is printed 0.309, outside the middle of its own range; 0.390 is that middle.
HOLDS = {"sand": 0.417, "loamy_sand": 0.401, "sandy_loam": 0.412, "loam": 0.434, "silt_loam": 0.486, "clay_loam": 0.390, "silty_clay": 0.423, "clay": 0.385}
# Clapp and Hornberger's laboratory rows as Brauer et al. 2014 give them, table 2: b, bubbling pressure (m), full
CLAPP = {"sand": (4.05, 0.121, 0.395), "loamy_sand": (4.38, 0.090, 0.410), "sandy_loam": (4.90, 0.218, 0.435), "loam": (5.39, 0.478, 0.451), "silt_loam": (5.30, 0.786, 0.485),
         "clay_loam": (8.52, 0.630, 0.476), "silty_clay": (10.40, 0.490, 0.492), "clay": (11.40, 0.405, 0.482)}
# The Dutch Staring series, 2018 update (Heinen et al. 2020, table 3): dry, full, alpha (1/cm), n of topsoil and subsoil. Which class stands for which texture is a prior; loams take Rawls's curve
STARING = {"sand": ((0.02, 0.427, 0.0217, 1.735), (0.01, 0.366, 0.0160, 2.163)), "loamy_sand": ((0.02, 0.434, 0.0216, 1.349), (0.02, 0.387, 0.0161, 1.524)),
           "sandy_loam": ((0.02, 0.443, 0.0150, 1.505), (0.01, 0.340, 0.0172, 1.703))}
TOP = 0.3  # m of topsoil, as `wold.engine.storage`


def missing(texture: str, whose: str = "Rawls") -> np.ndarray:
    """m of water gone from the column over a table at rest, for each depth on the grid."""
    d = np.arange(0, DEEPEST + GRID / 2, GRID)
    if whose == "Staring" and texture in STARING:
        top, sub = (_dried(d, *v) for v in STARING[texture])
        under = np.maximum(d - TOP, 0.0)  # the topsoil is what stands highest over the table
        return np.interp(under, d, sub) + top - np.interp(under, d, top)
    if whose == "Clapp":
        b, hb, holds = CLAPP[texture]
        lam = 1 / b
    else:
        (hb, lam), holds = TEXTURES[texture][:2], HOLDS[texture]
    over = np.maximum(d, hb)
    return holds * ((over - hb) - hb**lam * (over ** (1 - lam) - hb ** (1 - lam)) / (1 - lam))


def _dried(d, dry, full, alpha, n) -> np.ndarray:
    """Van Genuchten's curve, summed from the table up."""
    gone = (full - dry) * (1 - (1 + (100 * alpha * d) ** n) ** (1 / n - 1))
    return np.concatenate([[0.0], np.cumsum((gone[1:] + gone[:-1]) / 2) * GRID])


@nb.njit(cache=False)
def _settle(gone, curve, d, z, slow, quick, ditch, days):
    """The depth d at which D(d) = gone + days (level / slow + what stands over the ditch / quick): backward in time, exact on a curve of straight pieces. Then what ran to each drain and off the top, m."""
    def owed(x):
        h = z - x
        return gone + days * (h / slow + max(h - ditch, 0.0) / quick)

    if owed(0.0) <= 0:
        main, fast = days * z / slow, days * max(z - ditch, 0.0) / quick
        return 0.0, main, fast, -owed(0.0)
    k = min(int(d / GRID), len(curve) - 2)
    while k > 0 and curve[k] > owed(k * GRID):
        k -= 1
    while k < len(curve) - 2 and curve[k + 1] < owed((k + 1) * GRID):
        k += 1
    lo, hi = k * GRID, (k + 1) * GRID
    a = z - ditch  # depth of the ditch's water: a bend in what is owed
    if lo < a < hi:
        if curve[k] + (curve[k + 1] - curve[k]) * (a - lo) / GRID < owed(a):
            lo = a
        else:
            hi = a
    f = lambda x: curve[k] + (curve[k + 1] - curve[k]) * (x - k * GRID) / GRID - owed(x)  # noqa: E731
    u, v = f(lo), f(hi)
    x = lo if v == u else min(max(lo - u * (hi - lo) / (v - u), lo), hi)
    h = z - x
    return x, days * h / slow, days * max(h - ditch, 0.0) / quick, 0.0


@nb.njit(parallel=True)
def columns(order, pr, pet, white, thaw, cap, cap_top, top_roots, deep, hyd, curve, z, slow, quick, ditch):
    """As `standing_table.columns`, with the water missing over the table read off `curve`. `order`: the soil's own water drawn first and the table meets the rest (0);
    the table first, as fast as water climbs, which also wets the soil again, and rain fills the soil first (1); no soil water but that over the table (2)."""
    n, months = pr.shape
    out, flux, worst = np.empty((n, months)), np.zeros((n, months, 5)), np.zeros(n)
    dtm, days = 1.0 / STEPS, DAYS / STEPS
    for i in nb.prange(n):
        c, d = curve[i], 0.5 * z[i]
        top, sub, snow, dry = cap_top[i], cap[i] - cap_top[i], 0.0, 0.0
        gone = np.interp(d, np.arange(len(c)) * GRID, c)
        start, rain, lost = -1000 * gone + top + sub, 0.0, 0.0
        k, hb, lam = hyd[i]
        for m in range(months):
            total = 0.0
            for _ in range(STEPS):
                p, e0 = pr[i, m] * dtm, pet[i, m] * dtm
                reach = eq.rise_max(d - deep[i], k, hb, lam) * days
                if order == 0:
                    top, sub, snow, held, e, _d, rise, drain, _s, _t = eq.detailed(top, sub, snow, p, e0, white[i, m], thaw[i, m], 0.0, 1.0, cap[i], cap_top[i], top_roots[i], reach, dtm)
                    gain, e = drain - rise, e + held
                else:
                    snow, wet = eq._snow(snow, p, white[i, m], dtm, thaw[i, m])
                    if order == 2:
                        gain, e = wet - e0, e0
                    else:
                        now = min(wet, e0)
                        ask, spare = e0 - now, wet - now
                        up = min(ask, reach)
                        left = eq._layer(cap[i] - dry, (1 - EASY) * cap[i], ask - up)
                        e = now + up + (cap[i] - dry - left)
                        dry = cap[i] - left
                        fill = min(spare, dry)
                        dry -= fill
                        climb = min(dry, reach - up) if reach > up else 0.0
                        dry -= climb
                        gain = spare - fill - up - climb
                d0 = d
                want = gone - gain / 1000
                d, main, fast, off = _settle(want, c, d, z[i], slow[i], quick[i], ditch[i], days)
                gone = want + main + fast + off
                total += (d0 + d) / 2
                rain += p
                lost += e + 1000 * (main + fast + off)
                for q, v in enumerate((gain, 1000 * main, 1000 * fast, 1000 * off, e)):
                    flux[i, m, q] += v
            out[i, m] = total / STEPS
        end = -1000 * np.interp(d, np.arange(len(c)) * GRID, c) + top + sub - dry + snow
        worst[i] = abs(start + rain - lost - end)
    return out, flux, worst


class Wells(st.Wells):
    """As in slice 2, with `curve` "even" (one yield at every depth, wold's) or whose water-holding curve, and `air` "wold" or "measured" (Makkink's, at KNMI stations)."""

    def __init__(self, d, on, curve: str = "Rawls", air: str = "wold", roots: float = 1.45, **how):
        super().__init__(d | {"pet": d["ev"]} if air == "measured" else d, on, **how)
        self.reach_to = np.full(len(self.z), roots)
        texture = d["own_texture"][on]
        grid = np.arange(0, DEEPEST + GRID / 2, GRID)
        self.curve = np.array([grid * TEXTURES[t][3] for t in texture]) if curve == "even" else np.array([missing(t, curve) for t in texture])

    def go(self, order: int, slow: float, cut: float):
        full = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), self.z.shape).copy())  # noqa: E731
        r = st.rule(self, slow, cut)
        out, flux, worst = columns(order, *self.weather, self.cap, self.cap_top, self.top_roots, self.reach_to, self.hyd, self.curve, self.z, full(r["slow"]), full(r["quick"]), full(r["ditch"]))
        if worst.max() > 1e-7:
            raise ValueError(f"books off by {worst.max():.1e} mm")
        s = dt.summary(np.where(np.isnan(self.d["seen"][self.on]), np.nan, out.reshape(len(out), dt.N, 12)[:, dt.SEEN]))
        return s, flux.mean(0).reshape(dt.N, 12, 5)


NEEDS = ("tas", "pr", "pet", "ev", "own_texture", "over_main", "over_any", "over_dry", "main_m", "any_m", "dry_m", "main_km", "any_km", "dry_km", "square", "soil", "seen", "ground_m_nap")


def opened() -> tuple[dict, dict, dict]:
    """Every opened well off clay that the rules keep, both lists together, and what wold itself says of them."""
    kept = get.OUT / "one_store_wold.npz"
    parts, wold = [], []
    for ready in (dt.ready, st.fresh):
        d, _ = ready()
        q = st.off_clay(d)
        parts.append({k: d[k][q] for k in NEEDS})
        if not kept.exists():
            wold.append({k: v[q] for k, v in dt.made_by(d, q).items()})
    if not kept.exists():
        np.savez(kept, **{k: np.concatenate([w[k] for w in wold]) for k in wold[0]})
    d = {k: np.concatenate([p[k] for p in parts]) for k in NEEDS}
    return d, dt.summary(d["seen"]), dict(np.load(kept))


def say(name, m, seen, sq, line, note=""):
    err, lean = np.abs(m["year"] - seen["year"]).mean(1), np.median(m["year"] - seen["year"], 0)
    v = dt.marks(m, seen, np.ones(len(sq), bool))
    out = (err - np.abs(line["year"] - seen["year"]).mean(1))
    print(f"  {name:44s}{err.mean():.3f} ({np.median(err):.2f})  less line " + "{:+.3f} ({:+.2f} to {:+.2f})".format(*dt.drawn(out, sq))
          + f"  lean Mar {lean[2]:+.2f} Jun {lean[5]:+.2f} Sep {lean[8]:+.2f} Dec {lean[11]:+.2f}  peak {v['peak']:.2f}  swing {v['swing']:.2f} ", note)


def curves():
    at = (0.5, 1.0, 1.5, 2.0)
    print("mm gone over a table at rest 0.5, 1, 1.5 and 2 m down; and the yield there. wold's yield is the same at every depth")
    for t in ("sand", "loamy_sand", "sandy_loam", "loam"):
        for whose in ("Rawls", "Clapp", "Staring"):
            c = missing(t, whose)
            k = [round(a / GRID) for a in at]
            print(f"  {t:11s}{whose:8s}", [round(1000 * c[i]) for i in k], [round((c[i + 1] - c[i - 1]) / (2 * GRID), 2) for i in k], "wold", TEXTURES[t][3])


def by_height(name, m, seen, d, line):
    """Mean error, and lean in brackets, by height over the main water, with the line's error after the stroke."""
    e, a = m["year"] - seen["year"], np.abs(line["year"] - seen["year"]).mean(1)
    g = np.digitize(d["over_main"], (1, 2, 3))
    print(f"  {name:44s}", "  ".join(f"{h}: {np.abs(e[g == i]).mean():.2f} ({e[g == i].mean():+.2f}) / {a[g == i].mean():.2f}, {(g == i).sum()}" for i, h in enumerate(("under 1 m", "1 to 2", "2 to 3", "over 3"))))


def simple(d, seen) -> dict:
    """The line in height, and one depth, each square's wells said from the others."""
    x = np.minimum(d["over_main"], dt.HIGH)
    out = {}
    for name, cols in (("line", np.column_stack([np.ones(len(x)), x])), ("one depth", np.ones((len(x), 1)))):
        target, made = np.column_stack([seen["year"], seen["swing"]]), np.empty((len(x), 13))
        for s in set(d["square"]):
            on = d["square"] == s
            made[on] = np.maximum(cols[on] @ np.stack([dt.least(cols[~on], target[~on, k]) for k in range(13)], 1), 0)
        out[name] = {"year": made[:, :12], "swing": made[:, 12]}
    return out


CHANGES = {"slice 2's rule": ("even", BUCKET_FIRST), "yield by the curve": ("Rawls", BUCKET_FIRST), "table first": ("even", TABLE_FIRST),
           "table first, by the curve": ("Rawls", TABLE_FIRST), "one store alone": ("Rawls", ALONE),
           "table first, Staring's curve": ("Staring", TABLE_FIRST), "table first, Clapp's curve": ("Clapp", TABLE_FIRST)}


def apart():
    d, seen, wold = opened()
    sq, on = d["square"], np.ones(len(d["square"]), bool)
    arms = simple(d, seen) | {"wold": wold}
    print(f"{len(on)} wells, {len(set(sq))} squares. Drains as frozen in slice 2: {st.FROZEN}")
    for name, m in arms.items():
        say(name, m, seen, sq, arms["line"])
    for air in ("wold", "measured"):
        for name, (curve, order) in CHANGES.items():
            arms[f"{name}; {air} evaporation"] = Wells(d, on, curve=curve, air=air).go(order, **st.FROZEN)[0]
            say(f"{name}; {air} evaporation", arms[f"{name}; {air} evaporation"], seen, sq, arms["line"])
    print("By height over the main water: error (lean) / the line's error, wells")
    for name, m in arms.items():
        by_height(name, m, seen, d, arms["line"])


SLOW, CUT = (400, 600, 800, 1000, 1300, 1600, 2400), (0.0, 0.1, 0.2, 0.3, 0.45)


def build(airs=("wold", "measured")):
    d, seen, wold = opened()
    sq, on = d["square"], np.ones(len(d["square"]), bool)
    arms = simple(d, seen) | {"wold": wold}
    for name, m in arms.items():
        say(name, m, seen, sq, arms["line"])
    for air in airs:
        for name, (curve, order) in CHANGES.items():
            w, values = Wells(d, on, curve=curve, air=air), list(itertools.product(SLOW, CUT))
            made = [w.go(order, *v)[0] for v in values]
            error = np.array([np.abs(m["year"] - seen["year"]).mean(1) for m in made])
            pick = st.left_square(sq, error)
            arms[f"{name}; {air} evaporation"] = m = {k: np.array([made[p][k][i] for i, p in enumerate(pick)]) for k in ("year", "swing")}
            say(f"{name}; {air} evaporation", m, seen, sq, arms["line"], f"all: {values[int(np.argmin(error.mean(1)))]}; picks {sorted({values[p] for p in pick})}")
            by_height("", m, seen, d, arms["line"])


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(2 if len(sys.argv) > 2 else 4)
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
