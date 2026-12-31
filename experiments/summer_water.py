"""Is a river's summer flow old water, from the winter before, or new, from the summer's own rain? By how it goes from year to year (experiments/summer_water.yaml).
Build rivers only: 411 of Germany and Denmark, 195 of Britain, all opened before.

uv run python experiments/summer_water.py soil SPLIT.csv STORE BASINS.npz NRFA_FOLDER     # wold's soil under each basin's weather, with none to a third of the rain passing it by
uv run python experiments/summer_water.py made SPLIT.csv NRFA_FOLDER     # rivers made of old, new, steady and mixed water: does the method tell them apart?
uv run python experiments/summer_water.py bound SPLIT.csv NRFA_FOLDER     # how much could towns give?
uv run python experiments/summer_water.py read SPLIT.csv NRFA_FOLDER     # THE RIVERS, once
"""

import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).parent))
import rivers_abroad_score as sc

OUT = sc.OUT.parent / "summer"
PAST = (0.0, 0.05, 0.1, 0.2, 0.35)  # share of the rain that goes by the soil
YEARS = {"CAMELS-DE": (1951, 2020), "CAMELS-DK": (1989, 2019), "Britain": (1981, 2010)}
LEAST = 15  # summers a river must have
OLD_DAYS = (180.0, 365.0)
VALLEY = 0.05  # share of the basin whose plants drink from the river's own water


def weather_of(name, args):
    """Warmth, rain and evaporation asked, (basins, years, 12), mm a month, and the basins' names."""
    from wold.sources.climate import DAYS

    if name != "Britain":
        b = sc.basins(args[0])
        b = b[b.set == name]
        v = sc.cube(sc.RAW / f"{name.lower()}_weather_build.csv", list(b.index), *YEARS[name])
        if name == "CAMELS-DE":
            return list(b.index), v["temperature_mean"], v["precipitation_mean"] * DAYS, sc.evaporation(v, b.lat.to_numpy(), b.high.to_numpy())
        return list(b.index), v["temperature"], v["precipitation"] * DAYS, v["pet"] * DAYS
    import engine_flow as ef
    from daily_flows import places
    from sun_wind_evaporation import forms
    from wold.history.guard import BRITAIN

    from wold.sources import Raw
    from wold.sources.records import haduk_years
    from wold.store import fetch

    d, ids, share = ef.basins(args[2])
    f, raw = fetch(BRITAIN, "open", args[1]).fields, Raw.default(download=False)
    at, pet = places(d, f), forms(raw, f)["FAO 56"].reshape(-1, 12)
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1)]
    row, col = np.divmod(at[use], 660)
    where, off = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    tas, pr, pet = (v.astype(float) for v in (d["tas"][use], d["pr"][use], pet[at[use]]))
    n = len(off["tas"])
    mean = lambda f: np.stack([w @ f(k) for k in range(n)], 1)  # noqa: E731
    return ids, mean(lambda k: tas + off["tas"][k][where]), mean(lambda k: pr * off["pr"][k][where]), mean(lambda k: pet * off["pet"][k][where])


def one_past(job):
    tas, pr, pet, past = job
    return sc.leaves(tas, pr * (1 - past), pet) + past * pr


def soil():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in YEARS:
        ids, tas, pr, pet = weather_of(name, sys.argv[2:])
        with ProcessPoolExecutor(4) as ex:
            *off, soft = ex.map(one_past, [(tas, pr, pet, p) for p in PAST] + [(tas, pr, 0.85 * pet, 0.0)])
        np.savez_compressed(OUT / f"{name}.npz", id=np.array(ids, dtype=str), rain=pr, dry=np.maximum(pet - pr, 0), soft=soft, **{f"off{k}": v for k, v in enumerate(off)})
        print(f"{name}: {len(ids)} basins, rain {np.median(pr.sum(2).mean(1)):.0f} mm a year")


class Rivers:
    """One set of rivers: weather, what leaves the soil, and the measured flow, mm, nan where a month is missing."""

    def __init__(self, name, split, folder):
        z = np.load(OUT / f"{name}.npz")
        self.name, self.first, self.rain, self.dry = name, YEARS[name][0], z["rain"], z["dry"]
        self.off = np.stack([z[f"off{k}"] for k in range(len(PAST))])
        self.soft, ids = z["soft"], list(z["id"])
        if name == "Britain":
            self.flow, at = np.full(self.rain.shape, np.nan), {i: k for k, i in enumerate(ids)}
            for r in csv.DictReader((Path(folder) / "monthly_build.csv").open()):
                y = int(r["month"][:4]) - self.first
                if r["id"] in at and 0 <= y < self.rain.shape[1]:
                    self.flow[at[r["id"]], y, int(r["month"][5:]) - 1] = float(r["m3s"])
            self.block = np.array([f"gb{int(i) // 1000}" for i in ids])
            keep = np.ones(len(ids), bool)
        else:
            b, _, _, flow = sc.read(split, sc.RAW)
            keep = sc.balance(split, tell=lambda *a: None)[b.index.get_indexer(ids)]
            at = b.index.get_indexer(ids)
            self.flow, self.block = flow[at][:, self.first - 1951 : YEARS[name][1] - 1950], b.block.to_numpy()[at]
        self.on = np.isfinite(self.flow[:, 1:, 6:8]).all(2)  # summers with July and August; the first year has no winter before it
        whole = np.isfinite(self.flow).all(2)
        keep &= (self.on.sum(1) >= LEAST) & (whole.sum(1) >= sc.YEARS)
        for k in ("rain", "dry", "soft", "flow", "block", "on"):
            setattr(self, k, getattr(self, k)[keep])
        self.off, self.id = self.off[:, keep], np.array(ids)[keep]
        self.mean = np.where(whole[keep][..., None], self.flow, 0).sum((1, 2)) / whole[keep].sum(1) / 12
        self.level = self.summer(self.flow)  # July and August over the mean month: the one thing of the real flow that the made rivers are given

    def summer(self, v):
        """July and August over the river's mean month, the mean over its summers."""
        s = np.where(self.on, np.nan_to_num(v[:, 1:, 6:8].mean(2)), 0).sum(1) / self.on.sum(1)
        return s / (self.mean if v is self.flow else v[:, 1:].mean((1, 2)))

    def past(self, f):
        """What leaves the soil with the share `f` of the rain, by river, going by it; between the runs by a straight line."""
        k = np.clip(np.searchsorted(PAST, f, "right") - 1, 0, len(PAST) - 2)
        t = ((f - np.array(PAST)[k]) / np.diff(PAST)[k])[:, None, None]
        i = np.arange(len(f))
        return (1 - t) * self.off[k, i] + t * self.off[k + 1, i]

    def base(self, off):
        """The river map's plain rule: 42 % waits 122 days."""
        return (1 - sc.SHARE) * off + sc.SHARE * sc.waited(off, sc.SLOW)

    def made(self, kind):
        """A river of one kind of water, with the one free number set so that its mean July and August are the real river's, as near as it can."""
        soil = self.soft if "soft" in kind else self.off[0]
        if kind.startswith("old"):
            late, dry = sc.waited(soil, OLD_DAYS["365" in kind]), 0
            if "drunk" in kind:
                dry = VALLEY * self.dry * (np.arange(12) >= 4) * (np.arange(12) <= 8)
            make = lambda h: np.maximum((1 - h)[:, None, None] * soil + h[:, None, None] * late - dry, 0)  # noqa: E731
            top = 1.0
        elif kind.startswith("new"):
            make, top = (lambda f: self.base(self.past(f) + soil - self.off[0])), PAST[-1]
        elif kind.startswith("steady"):
            make, top = (lambda c: self.base(soil) + (c * soil.mean((1, 2)))[:, None, None]), 3.0
        low, high = np.zeros(len(soil)), np.full(len(soil), top)
        for _ in range(12):
            half = (low + high) / 2
            under = self.summer(make(half)) < self.level
            low, high = np.where(under, half, low), np.where(under, high, half)
        return make((low + high) / 2)

    def fit(self, v, mean=None):
        """By river: how far July and August, each over the mean month, go from year to year with SIGNS. Each month has its own level, and a line through the years for slow change."""
        y = v[:, 2:, 6:8] / (v[:, 1:].mean((1, 2)) if mean is None else mean)[:, None, None]
        winter = self.off[0][:, :-1, 9:].sum(2) + self.off[0][:, 1:, :5].sum(2)
        rain, out = self.rain[:, 2:], np.empty((len(v), len(SIGNS)))
        for i, on in enumerate(self.on[:, 1:]):
            t, rows = np.flatnonzero(on), []
            for m in (6, 7):
                x = [winter[i, 1:][t] / winter[i].mean(), winter[i, :-1][t] / winter[i].mean(), *(rain[i, t, m - k] / rain[i, :, 5:8].mean() for k in (0, 1))]
                rows.append(np.column_stack([*x, (t - t.mean()) / 10, np.full(len(t), m == 6), np.full(len(t), m == 7)]))
            out[i] = np.linalg.lstsq(np.concatenate(rows), y[i, t].T.ravel(), rcond=None)[0][: len(SIGNS)]
        return out


SIGNS = ("winter before", "winter before that", "the month's rain", "the month before's rain")
KINDS = ("old", "old, 365 days", "new", "steady")


def shares(got, refs, block, draws=400):
    """What mixture of KINDS goes from year to year as the rivers do. Flows add, and so do these signs, so the shares are the never-negative ones, adding to one, that come nearest; each sign weighed by its own spread over whole blocks.
    Middle rivers; 5 and 95 % over whole blocks."""
    names, at = np.unique(block, return_inverse=True)
    rows, rng = [np.flatnonzero(at == k) for k in range(len(names))], np.random.default_rng(4)
    drawn = [np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))]) for _ in range(draws)]
    spread = np.std([np.median(got[i], 0) for i in drawn], 0)

    def of(i):
        a = np.stack([np.median(refs[k][i], 0) for k in KINDS], 1) / spread[:, None]
        y = np.median(got[i], 0) / spread
        one = 1e4 * max(np.abs(a).max(), np.abs(y).max())  # heavy enough that the shares add to one
        x, off = nnls(np.vstack([a, np.full(len(KINDS), one)]), np.append(y, one))
        return np.array([x[0] + x[1], x[2], x[3], off])

    all_ = np.array([of(i) for i in drawn])
    return of(np.arange(len(block))), np.percentile(all_, [5, 95], axis=0).T


def german(ids):
    """Share of the basin that is built over, %, and how many dams stand in it."""
    import pandas as pd

    t, d = (pd.read_csv(sc.RAW / "de" / f"CAMELS_DE_{k}_attributes.csv", index_col="gauge_id").loc[ids] for k in ("landcover", "humaninfluence"))
    return t.artificial_surfaces_perc.to_numpy(), d.dams_num.fillna(0).to_numpy()


def bound(split, folder):
    """How much of July and August's flow towns' waste water could be at most: 2,600 people to a km2 built over (Germany: 83 million on 32,000 km2), 0.12 m3 a head a day, all of it from outside the basin."""
    r = Rivers("CAMELS-DE", split, folder)
    towns, dams = german(r.id)
    waste = towns / 100 * 2600 * 0.12 * 30.4 / 1000  # mm a month
    print(f"Germany: built over, 10, 50, 90 % of basins {np.percentile(towns, [10, 50, 90]).round(1)} %; {np.mean(dams > 0):.0%} have a dam")
    print("  waste water over July and August's flow, 10, 50, 90 %:", np.percentile(waste / (r.level * r.mean), [10, 50, 90]).round(2))


def sets(split, folder):
    abroad = [Rivers(k, split, folder) for k in YEARS]
    out = {r.name: (r, np.ones(len(r.block), bool)) for r in abroad}
    g, b = abroad[0], abroad[-1]
    towns = german(g.id)[0]
    out["Germany, few towns"] = g, towns < 5
    wet = b.rain.sum(2).mean(1) >= 1000
    return out | {"Britain, under 1000 mm": (b, ~wet), "Britain, over 1000 mm": (b, wet)}


def noisy(v, rng):
    """Errors of a made river: of each month, 20 %; of each year's summer, 25 %."""
    e = rng.normal(0, 0.2, v.shape)
    e[..., 5:8] += rng.normal(0, 0.25, v.shape[:2])[..., None]
    return v * np.exp(e)


def tell(name, r, on, got, refs):
    x, span = shares(got[on], {k: v[on] for k, v in refs.items()}, r.block[on])
    print(f"    {name:48s}" + " | ".join(f"{k} {a:.2f} ({b:.2f} to {c:.2f})" for k, a, (b, c) in zip(("old", "new", "steady"), x, span, strict=False)), f"| left over {x[3]:.1f} | signs", np.median(got[on], 0).round(2))


def soils(r):
    """The kinds under wold's soil, and under the same soil asked for 15 % less."""
    return {"wold's soil": {k: r.fit(r.made(k)) for k in KINDS}, "a less thirsty soil": {k: r.fit(r.made(f"{k}, soft")) for k in KINDS}}


def made():
    rng, known = np.random.default_rng(5), {}
    for title, (r, on) in sets(*sys.argv[2:4]).items():
        if title == "Britain":
            continue
        if r.name not in known:
            kinds = {k: r.made(k) for k in (*KINDS, "old, drunk by the valley", "old, soft", "new, soft", "steady, soft")}
            kinds["half old, half new"] = (kinds["old"] + kinds["new"]) / 2
            kinds["half old, half steady"] = (kinds["old"] + kinds["steady"]) / 2
            known[r.name] = soils(r), {k: r.fit(noisy(v, rng)) for k, v in kinds.items()}
        refs, got = known[r.name]
        print(f"{title}: {on.sum()} rivers in {len(set(r.block[on]))} blocks, {np.median(r.on[on].sum(1)):.0f} summers; July and August over the mean month {np.median(r.level[on]):.2f}")
        for k, v in got.items():
            for soil_, ref in refs.items():
                tell(f"{k} | {soil_}", r, on, v, ref)


def read():
    known = {}
    for title, (r, on) in sets(*sys.argv[2:4]).items():
        if r.name not in known:
            known[r.name] = soils(r), r.fit(np.nan_to_num(r.flow), r.mean)
        refs, got = known[r.name]
        print(f"{title}: {on.sum()} rivers in {len(set(r.block[on]))} blocks")
        for soil_, ref in refs.items():
            tell(f"MEASURED | {soil_}", r, on, got, ref)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"soil": soil, "made": made, "read": read, "bound": lambda: bound(*sys.argv[2:4])}[sys.argv[1]]()
