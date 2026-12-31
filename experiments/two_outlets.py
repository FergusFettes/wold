"""One store of ground water with a slow outlet and a quick one, judged on rivers and wells together (experiments/two_outlets.yaml). Outside the engine.

uv run python experiments/two_outlets.py paper                                  # can each form hold wells up at all?
uv run python experiments/two_outlets.py split BASINS.npz                       # the river areas dealt in two halves
uv run python experiments/two_outlets.py water STORE BASINS.npz                 # what leaves the soil, month by month, kept for the next two
uv run python experiments/two_outlets.py set BASINS.npz NRFA_FOLDER             # the three numbers, on one half
uv run python experiments/two_outlets.py rivers BASINS.npz NRFA_FOLDER          # the other half
uv run python experiments/two_outlets.py dutch                                  # the 500 opened Dutch wells, and what they alone would ask for
uv run python experiments/two_outlets.py british                                # the build wells of England
"""

import hashlib
import itertools
import json
import sys
import warnings
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
import engine_flow as ef

from wold import rivers
from wold.engine.params import DAYS, TEXTURES, VALUE

OUT = Path("out/dutch")
WATER, SET = OUT / "two_outlets_water.npz", OUT / "two_outlets_set.json"
SLOW, HOLD, QUICK = (60, 90, 120, 160, 210, 280, 400, 600), (20, 40, 60, 80, 110, 150, 200, 300), (3, 10, 20, 30, 45)  # days, mm, days
STEPS = 4
NEVER = 1e9


@nb.njit(parallel=True)
def run(gain, slow, hold, quick, settle=36):
    """The store of each place, dS/dt = gain - S / slow - max(S - hold, 0) / quick, backward in time, over (places, months) of `gain`, mm. The first `settle` months run once before.
    Returns the month's mean store and what ran out, and the books' largest error, mm."""
    n, months = gain.shape
    kept, out, worst = np.empty((n, months), np.float32), np.empty((n, months), np.float32), np.zeros(n)
    dt = DAYS / STEPS
    for i in nb.prange(n):
        s = 0.0
        for m in range(-settle, months):
            j = m if m >= 0 else m + settle
            if m == 0:
                start, came, went = s, 0.0, 0.0
            total = ran = 0.0
            for _ in range(STEPS):
                g = gain[i, j] / STEPS
                new = (s + g) / (1 + dt / slow)
                if new > hold[i]:
                    new = (s + g + dt * hold[i] / quick) / (1 + dt / slow + dt / quick)
                ran += s + g - new
                total += (s + new) / 2
                s = new
            if m >= 0:
                kept[i, m], out[i, m] = total / STEPS, ran
                came += gain[i, j]
                went += ran
        worst[i] = abs(start + came - went - s)
    return kept, out, worst


def paper():
    q = 0.25 / 365  # m a day, 250 mm a year
    print("level over the stream at a steady 250 mm a year, m; and height over flow, days")
    shares = rivers.RECORDED | {"all of it, 45 days": None}
    print(f"  {'':12s}yield  " + "".join(f"{k:>22s}" for k in shares) + f"{'by level, slow 122':>22s}{'by level, slow 260':>22s}")
    for t in ("sand", "loamy_sand", "silt_loam", "clay_loam", "clay"):
        y = TEXTURES[t][3]
        days = [(VALUE["recession_days"] if s is None else s * rivers.RECORDED_DAYS) / y for s in shares.values()] + [122 / y, 260 / y]
        print(f"  {t:12s}{y:5.2f}  " + "".join(f"{q * v:12.2f} ({v:5.0f}) " + " " for v in days))
    print("days the slow part would have to wait for a height over flow of 1,000 on sand, by share:", {k: round(1000 * 0.26 / v) for k, v in rivers.RECORDED.items()})


def halves(ids) -> np.ndarray:
    """True on the half the numbers are set on. River areas in the order of a hash of their number, taken till half the gauges are in."""
    area = np.array([int(i) // 1000 for i in ids])
    order = sorted(set(area.tolist()), key=lambda a: hashlib.sha256(f"two outlets {a}".encode()).hexdigest())
    first, n = set(), 0
    for a in order:
        if n >= len(ids) / 2:
            break
        first.add(a)
        n += (area == a).sum()
    return np.isin(area, list(first))


def split():
    d, ids, share = ef.basins(sys.argv[2])
    on, (rock, _) = halves(ids), ef.lead(d, share)
    area = np.array([int(i) // 1000 for i in ids])
    for name, k in (("set", on), ("judge", ~on)):
        print(f"{name}: {k.sum()} gauges in {len(set(area[k]))} river areas;", {n: int((rock[k] == j).sum()) for j, n in enumerate(ef.NAMES)}, "| areas", sorted(set(area[k].tolist())))


def water():
    from daily_flows import places
    from sun_wind_evaporation import forms
    from wold.history.guard import BRITAIN

    from wold import habitat
    from wold.engine import Engine, Places
    from wold.sources import Raw
    from wold.sources.ground import bare_chalk
    from wold.sources.records import haduk_years
    from wold.store import fetch

    d, _, share = ef.basins(sys.argv[3])
    f, raw = fetch(BRITAIN, "open", sys.argv[2]).fields, Raw.default(download=False)
    at, pet = places(d, f), forms(raw, f)["FAO 56"].reshape(-1, 12)
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1)]
    row, col = np.divmod(at[use], 660)
    tas, pr, pet = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    where, off = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    one, n = np.ones((len(use), 1)), len(off["tas"])
    # the soil of the river checks (wold.rivers.soil_runoff), each month kept
    e = Engine(Places(["cell"] * len(use), ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((len(use), 1), "silt_loam")), ["fine"], ["off"], ["off"], cover="grass")
    out = np.empty((len(use), n, 12), np.float32)
    for y in range(-3, n):
        k = max(y, 0)
        for m in range(12):
            before = e.books[0, :, 3].copy()
            e.month((tas[:, m] + off["tas"][k][where, m])[None], (pr[:, m] * off["pr"][k][where, m])[None], (pet[:, m] * off["pet"][k][where, m])[None])
            if y >= 0:
                out[:, y, m] = e.books[0, :, 3] - before
    year = out.sum((1, 2)) / n
    out *= (habitat.runoff(pr, pet) / np.maximum(year, 1e-9))[:, None, None].astype(np.float32)  # the river map's yearly flow, as the checks have it
    chalk = bare_chalk({k: d[k][use] for k in ("bedrock_class", "superficial_class")})
    np.savez(WATER, use=use, gain=out.reshape(len(use), -1), chalk=chalk, rain=pr.sum(1))
    print(f"{len(use)} squares, {chalk.mean():.1%} bare chalk, {n} years; {np.median(year):.0f} mm a year leaves the middle square's soil")


class Rivers:
    def __init__(self, path, folder):
        import csv

        z = np.load(WATER)
        self.d, self.ids, share = ef.basins(path)
        self.gain, self.chalk = z["gain"], z["chalk"]
        self.w = share[:, z["use"]] / share[:, z["use"]].sum(1, keepdims=True)
        self.rock, group = ef.lead(self.d, share)
        self.group, self.rain, self.on = group[z["use"]], self.w @ z["rain"], halves(self.ids)
        total = {}
        for r in csv.DictReader((Path(folder) / f"monthly_{ef.PART}.csv").open()):
            total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
        v = np.array([[np.mean(total[i, m]) for m in range(12)] for i in self.ids])
        self.real = v / v.mean(1, keepdims=True)

    def year(self, cells):
        v = self.w @ cells.reshape(len(cells), -1, 12).mean(1)
        return v / np.maximum(v.mean(1, keepdims=True), 1e-12)

    def flow(self, slow, hold, quick, closed=True, cells=slice(None)):
        """`closed`: no quick outlet on bare chalk."""
        h = np.where(self.chalk & closed, NEVER, float(hold))
        kept, out, worst = run(self.gain, float(slow), h, float(quick))
        if worst.max() > 1e-7:
            raise ValueError(f"books off by {worst.max():.1e} mm")
        return self.year(out)

    def miss(self, v):
        summer = v[:, 5:8].mean(1)
        swing = lambda x: x[:, [11, 0, 1]].mean(1) / x[:, 5:8].mean(1)  # noqa: E731
        bias = np.where(summer <= 1e-9, np.inf, np.log(swing(np.maximum(v, 1e-12)) / swing(self.real)))
        return bias, np.abs(v - self.real).mean(1)

    def say(self, name, v, on):
        bias, month = self.miss(v)
        print(f"    {name:30s}{np.exp(np.median(np.abs(bias[on]))):6.3f} out, within 1.5 {np.mean(np.abs(bias[on]) <= np.log(1.5)):4.0%}, bias {np.exp(np.median(bias[on])):5.2f}, nothing in summer {int(np.isinf(bias[on]).sum())}; each month {np.median(month[on]):.3f}")


def loss(r, v, on) -> float:
    """What is made least on the setting half: the mean miss of the months over 0.225, and of winter over summer (as a log, no more than fourfold) over ln 1.27."""
    bias, month = r.miss(v)
    return float(month[on].mean() / 0.225 + np.minimum(np.abs(bias[on]), np.log(4)).mean() / np.log(1.27))


def choose():
    r = Rivers(*sys.argv[2:4])
    near = (r.w[r.on] > 0).any(0)  # only the squares of the setting half are worked
    r.w, r.gain, r.chalk = r.w[:, near], np.ascontiguousarray(r.gain[near]), r.chalk[near]
    tried = {}
    for v in itertools.product(SLOW, HOLD, QUICK):
        tried[v] = loss(r, r.flow(*v), r.on)
    best = sorted(tried, key=tried.get)
    print("least on the setting half (slow days, hold mm, quick days):", [(v, round(tried[v], 3)) for v in best[:8]])
    for j, name in enumerate(("slow", "hold", "quick")):
        print(f"  {name}, the best with each held:", {x: round(min(t for v, t in tried.items() if v[j] == x), 2) for x in (SLOW, HOLD, QUICK)[j]})
    SET.write_text(json.dumps(dict(zip(("slow", "hold", "quick"), best[0], strict=True))))
    r.say("on the setting half", r.flow(*best[0]), r.on)


def judge():
    r, n = Rivers(*sys.argv[2:4]), json.loads(SET.read_text())
    held = np.array(list(rivers.RECORDED.values()))[r.group][:, None]
    mean = r.gain.reshape(len(r.gain), -1, 12).mean(1)
    arms = {"two outlets, frozen": r.flow(**n), "the same, chalk as the rest": r.flow(**n, closed=False), "one outlet, 45 days": r.flow(45, NEVER, 1),
            "the checks' rule": r.year((1 - held) * mean + held * rivers.wait(mean, rivers.RECORDED_DAYS))}
    print("numbers:", n)
    sets = {"JUDGE": ~r.on} | {f"judge, {k}": ~r.on & (r.rock == j) for j, k in enumerate(ef.NAMES)} | {"judge, under 800 mm": ~r.on & (r.rain < 800), "judge, over 1500 mm": ~r.on & (r.rain >= 1500), "set": r.on}
    for t, on in sets.items():
        print(f"  {t}, {on.sum()}")
        for name, v in arms.items():
            r.say(name, v, on)


def dutch():
    import dutch_table as dt
    import one_store as one

    n, (d, seen, wold) = json.loads(SET.read_text()), one.opened()
    on, sq = np.ones(len(d["square"]), bool), d["square"]
    arms = one.simple(d, seen) | {"wold": wold}

    def made(w, order, slow, quick, cut=0.0):
        full = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), w.z.shape).copy())  # noqa: E731
        out, _, worst = one.columns(order, *w.weather, w.cap, w.cap_top, w.top_roots, w.reach_to, w.hyd, w.curve, w.z, full(slow / w.sy), full(quick / w.sy), full(w.z - w.under - cut))
        if worst.max() > 1e-7:
            raise ValueError("the books do not balance")
        return dt.summary(np.where(np.isnan(d["seen"]), np.nan, out.reshape(len(out), dt.N, 12)[:, dt.SEEN]))

    w = one.Wells(d, on, curve="Rawls", air="measured")
    arms["TWO OUTLETS, frozen"] = made(w, one.TABLE_FIRST, n["slow"], n["quick"])
    arms["soil first, one yield, wold's air"] = made(one.Wells(d, on, curve="even"), one.BUCKET_FIRST, n["slow"], n["quick"])
    print("numbers:", n, "| mean error (middle), m")
    for name, m in arms.items():
        one.say(name, m, seen, sq, arms["line"])
    err = {k: np.abs(m["year"] - seen["year"]).mean(1) for k, m in arms.items()}
    print("  two outlets less wold, mean and 90 % over squares: {:+.3f} ({:+.3f} to {:+.3f})".format(*dt.drawn(err["TWO OUTLETS, frozen"] - err["wold"], sq)))
    tried = {v: np.abs(made(w, one.TABLE_FIRST, *v)["year"] - seen["year"]).mean() for v in itertools.product(SLOW, QUICK)}
    print("what these wells alone would ask for, slow and quick days, mean error:", [(v, round(float(tried[v]), 3)) for v in sorted(tried, key=tried.get)[:5]])
    for j, name in enumerate(("slow", "quick")):
        print(f"  {name}, the best with each held:", {x: round(float(min(t for v, t in tried.items() if v[j] == x)), 3) for x in (SLOW, QUICK)[j]})


def british():
    import csv
    from types import SimpleNamespace

    import c2_4_water_table as c
    import rock_water as rw

    data = SimpleNamespace(part="build", file=lambda name: Path("checks/data") / name)
    n = json.loads(SET.read_text())
    d, depth, guess, swing, swung = c.compare(data)
    at = {r["id"]: r for r in csv.DictReader(open(data.file("wells.csv")))}
    place = {r["id"]: r for r in csv.DictReader(open(data.file("wells_place.csv")))}
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    over = c.over_stream(d, datum)
    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    ok = ~c.pumped(full) & ~np.isnan(np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]]))
    r = np.ascontiguousarray(rw.recharge(d).astype(float))
    y = np.array([sum(a * TEXTURES[t][3] for a, t in zip(row, tex, strict=True)) / row.sum() for row, tex in zip(d["area"].astype(float), d["texture"].astype(str), strict=True)])
    rock = d["rock"][ok].astype(str)
    print(f"{ok.sum()} build wells. Share in the right class of summer depth; swing over measured by rock; mean size of its log")

    def tell(name, deep, sw):
        right = np.mean(np.digitize(depth[ok, 0], [1, 3]) == np.digitize(deep[ok], [1, 3]))
        by = {k: float(np.median(sw[ok][np.isin(rock, v)]) / np.median(swing[ok][np.isin(rock, v)])) for k, v in c.SWING_ROCKS.items() if np.isin(rock, v).sum() >= 10}
        print(f"  {name:32s}{right:.1%}  ", {k: round(v, 2) for k, v in by.items()}, f"{np.mean(np.abs(np.log(list(by.values())))):.3f}")

    tell("engine now", guess[:, 0], swung)
    for name, slow, hold, quick in (("this script, 45 days", 45, NEVER, 1), ("TWO OUTLETS, frozen", n["slow"], n["hold"], n["quick"])):
        h = np.full(len(r), float(hold))
        if hold != NEVER:
            h[d["rock"].astype(str) == "chalk"] = NEVER
        s = run(r, float(slow), h, float(quick), 24)[0][:, 12:].reshape(d["level"].shape) / 1000 / y[:, None, None]
        got = c.summary(np.where(np.isnan(d["level"]), np.nan, s))
        tell(name, np.maximum(over - got[0], 0), got[2])


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(4)
    {"set": choose, "rivers": judge}.get(sys.argv[1], globals().get(sys.argv[1]))()
