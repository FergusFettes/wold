"""Whose winters a river's flood years should follow, by the build flood gauges (flood_soak.yaml).

uv run python experiments/flood_winters.py STORE     WOLD_RAW_PATH set, after gauge_basins.py and floods_fetch.py"""

import sys

import numpy as np
from autumn_rise import nearest
from dry_months import CLIMATE, ROOT
from floods_seen import gauges

from wold import rivers
from wold.engine import Engine, Places, Record, Weather
from wold.engine.params import VALUE
from wold.engine.stream import flow_swing, some
from wold.sources import Raw
from wold.store import fetch, load_manifest

MOST = 40  # cells of a basin
COLD = np.array([10, 11, 12, 1, 2, 3])


def cells_flow(tas, pr, pet, record, table: str) -> np.ndarray:
    """What each cell sends the river, (years, cells, 12), mm; three years to settle."""
    n, one = len(tas), np.ones((len(tas), 1))
    same = Record(record.years, *(np.repeat(getattr(record, k)[:, :1], n, 1) for k in CLIMATE))
    w = Weather(tas, pr, pet, same, np.arange(len(record.years))[None], np.zeros(1, int), ["simple"])
    e = Engine(Places([str(i) for i in range(n)], ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam")), ["fine"], [table], ["off"], cover="grass")
    out = np.zeros((len(record.years), n, 12))
    for y in range(-3, len(record.years)):
        c = w.year(max(y, 0))
        for m in range(12):
            before = e.books[0, :, 3].copy()
            e.month(*(c[k][..., m] for k in CLIMATE))
            if y >= 0:
                out[y, :, m] = e.books[0, :, 3] - before
    return out


def waited(q: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The flow of a basin whose cells hold back `share` of their water in a store that empties over RECORDED_DAYS."""
    keep, held = np.exp(-365.25 / 12 / rivers.RECORDED_DAYS), 0.0
    series, out = q.transpose(0, 2, 1).reshape(-1, q.shape[1]), []
    held = share * series.mean(0) * keep / (1 - keep)
    for row in series:
        held = held + share * row
        out.append(((1 - share) * row + (1 - keep) * held).mean())
        held = held * keep
    return np.array(out).reshape(len(q), 12)


def winters(q, years, want):
    """October to March of each water year in `want`, from (years, 12) of calendar years."""
    at = {int(y): i for i, y in enumerate(years)}
    return np.array([q[at[y - 1], 9:].sum() + q[at[y], :3].sum() for y in want])


def main(store: str) -> None:
    d = np.load(ROOT / "out/rivers/basins.npz")
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    row = {str(int(i)): j for j, i in enumerate(d["id"])}
    raw = Raw.default(download=False)
    t = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    at = some(np.isfinite(t["pr"]).all(-1) & np.isfinite(t["pet"]).all(-1) & (t["land_fraction"] > 0.5))
    country = [t[c][at[:, 0], at[:, 1]].astype(float) for c in CLIMATE]
    share = np.array([rivers.RECORDED[k] for k in rivers.WAITS])[rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])]
    has = [r for r in gauges("build") if r["id"] in row]
    record = nearest(raw, *(np.array([float(r[c]) for r in has]) for c in ("easting", "northing")))
    power, out, rain = VALUE["flood_power"], [], []
    over = lambda v: v / v.mean()  # noqa: E731
    for i, r in enumerate(has):
        one = Record(record.years, *(getattr(record, c)[:, [i]] for c in CLIMATE))
        km2 = d["km2"][row[r["id"]]]
        own = np.flatnonzero((km2 > 0) & ok)
        own = own[np.unique(np.linspace(0, len(own) - 1, MOST).round().astype(int))]
        air = [d[c][own].astype(float) for c in CLIMATE]
        want = [y for y in np.unique(r["year"]) if y - 1 in one.years and y in one.years]
        cold = np.isin(r["month"], COLD)
        seen = np.array([r["q"][(r["year"] == y) & cold].mean() for y in want])
        got = {"whole country": flow_swing(*country, one)[:-1], "own basin": flow_swing(*air, one)[:-1], "own basin, rock waits": waited(cells_flow(*air, one, "off"), share[own])}
        got = {k: over(over(winters(q, one.years, want)) ** power) for k, q in got.items()} | {"one number": np.ones(len(want))}
        f, days = over(over(seen) ** power), np.array([r["by_year"][np.unique(r["year"]) == y][0] for y in want], float)
        rain.append(d["pr"][own].sum(1).mean())
        out.append([[np.quantile(f, 0.9), np.quantile(f, 0.1), 0.0, np.abs(f - days / max(days.mean(), 1e-9)).mean()]] + [[np.quantile(g, 0.9), np.quantile(g, 0.1), np.abs(g - f).mean(), np.abs(g - days / max(days.mean(), 1e-9)).mean()] for g in got.values()])
    out, rain = np.array(out), np.array(rain)
    for name, on in (("all", rain > 0), ("rain under 800", rain < 800), ("800 to 1500", (rain >= 800) & (rain < 1500)), ("over 1500", rain >= 1500)):
        print(f"{name}: {on.sum()} gauges; flood year over the mean: wettest of ten, driest of ten, error against the measured winter's, error against the days counted")
        for k, v in zip(["measured winter", *got], np.median(out[on], 0) if on.any() else [], strict=False):
            print(f"  {k:22s}", v.round(2))


if __name__ == "__main__":
    main(sys.argv[1])
