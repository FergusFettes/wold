"""Whose winters a river's flood years should follow, by the build flood gauges (flood_soak.yaml).

uv run python experiments/flood_winters.py STORE LINES     WOLD_RAW_PATH set, after floods_fetch.py; LINES from python -m wold.rivers"""

import csv
import sys

import numba as nb
import numpy as np
from autumn_rise import nearest
from dry_months import CLIMATE
from floods_bank import YEARS
from floods_seen import ROOT, gauges

from wold import rivers
from wold.engine import Engine, Places, Record, Weather
from wold.engine.params import VALUE
from wold.engine.stream import flow_swing, some
from wold.sources import Raw
from wold.store import fetch, load_manifest

MOST = 40  # cells of a basin
COLD = np.array([10, 11, 12, 1, 2, 3])


@nb.njit(cache=True)
def _above(down: np.ndarray, start: int) -> np.ndarray:
    """Marks a channel pixel and all that run into it. Every pixel stands before the one downstream of it."""
    on = np.zeros(down.size, np.bool_)
    on[start] = True
    for i in range(start - 1, -1, -1):
        on[i] = down[i] >= 0 and on[down[i]]
    return on


def basin(net, x: float, y: float, km2: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The land that drains to the largest river in the square kilometre of a point, or to the one whose basin is nearest `km2`: rows from
    the north, columns and km2 of its squares.
    `net` is a `rivers.Network` of all Great Britain."""
    if not net.complete:
        raise ValueError("a basin needs a network that no river enters from outside")
    west, _, _, north = net.bounds
    row, col = np.divmod(net.cell, net.shape[1])
    per = round(1000 / rivers.RES)
    here = np.flatnonzero((row // per == int((north - y) // 1000)) & (col // per == int((x - west) // 1000)))
    if not here.size:
        raise ValueError(f"no river in the square of {x:.0f}, {y:.0f}")
    own = net.area_km2.astype(float)
    np.subtract.at(own, net.down[net.down >= 0], net.area_km2[net.down >= 0].astype(float))
    on = _above(net.down, int(here[net.mean[here].argmax() if km2 is None else np.abs(np.log(net.area_km2[here] / km2)).argmin()]))
    squares, at = np.unique(row[on] // per * 100_000 + col[on] // per, return_inverse=True)
    return squares // 100_000, squares % 100_000, np.bincount(at, own[on])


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


def main(store: str, lines: str) -> None:
    net = rivers.Network.load(lines)
    raw = Raw.default(download=False)
    t = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    ok = np.isfinite(t["pr"]).all(-1) & np.isfinite(t["pet"]).all(-1) & (t["land_fraction"] > 0.5)
    at = some(ok)
    country = [t[c][at[:, 0], at[:, 1]].astype(float) for c in CLIMATE]
    share = np.array([rivers.RECORDED[k] for k in rivers.WAITS])[rivers.waiting_rock(t["bedrock_class"], t["superficial_class"])]
    area = {q["id"]: float(q["catchment-area"]) for q in csv.DictReader(open(ROOT / "data/raw/nrfa/bankfull.csv")) if q["catchment-area"]}
    has, land, every = [], [], [g for g in gauges("build") if g["id"] in area]
    for g in every:
        try:
            rows, columns, km2 = basin(net, float(g["easting"]), float(g["northing"]), area[g["id"]])
        except ValueError:
            continue
        on = ok[rows, columns]
        if on.any() and abs(km2.sum() / area[g["id"]] - 1) < 0.2:
            has.append(g)
            land.append((rows[on], columns[on]))
    print(len(has), "of", len(every), "gauges with a basin within a fifth of the archive's area")
    record = nearest(raw, *(np.array([float(r[c]) for r in has]) for c in ("easting", "northing")))
    power, out, rain = VALUE["flood_power"], [], []
    over = lambda v: v / v.mean()  # noqa: E731
    for i, r in enumerate(has):
        one = Record(record.years, *(getattr(record, c)[:, [i]] for c in CLIMATE))
        pick = np.unique(np.linspace(0, len(land[i][0]) - 1, MOST).round().astype(int))
        own = land[i][0][pick], land[i][1][pick]
        air = [t[c][own].astype(float) for c in CLIMATE]
        want = [y for y in np.unique(r["year"]) if y - 1 in one.years and y in one.years]
        cold = np.isin(r["month"], COLD)
        seen = np.array([r["q"][(r["year"] == y) & cold].mean() for y in want])
        got = {"whole country": flow_swing(*country, one)[:-1], "own basin": flow_swing(*air, one)[:-1], "own basin, rock waits": waited(cells_flow(*air, one, "off"), share[own])}
        halves = got["whole country"][np.searchsorted(one.years, want)][:, COLD - 1].sum(1)  # January to March with the October to December after
        got = {k: over(over(winters(q, one.years, want)) ** power) for k, q in got.items()} | {"country, calendar year": over(over(halves) ** power), "one number": np.ones(len(want))}
        bank = np.quantile([r["q"][r["year"] == y].max() for y in np.unique(r["year"])], 1 - 1 / YEARS)
        f, days = over(over(seen) ** power), np.array([(r["q"][r["year"] == y] > bank).sum() for y in want], float)
        rain.append(air[1].sum(1).mean())
        out.append([[np.quantile(f, 0.9), np.quantile(f, 0.1), 0.0, np.abs(f - days / max(days.mean(), 1e-9)).mean()]] + [[np.quantile(g, 0.9), np.quantile(g, 0.1), np.abs(g - f).mean(), np.abs(g - days / max(days.mean(), 1e-9)).mean()] for g in got.values()])
    out, rain = np.array(out), np.array(rain)
    for name, on in (("all", rain > 0), ("rain under 800", rain < 800), ("800 to 1500", (rain >= 800) & (rain < 1500)), ("over 1500", rain >= 1500)):
        print(f"{name}: {on.sum()} gauges; flood year over the mean: wettest of ten, driest of ten, error against the measured winter's, error against the days counted")
        for k, v in zip(["measured winter", *got], np.median(out[on], 0) if on.any() else [], strict=False):
            print(f"  {k:22s}", v.round(2))
        draw = np.random.default_rng(0).integers(0, on.sum(), (4000, on.sum()))
        for k, col in (("measured winter's", 2), ("days counted", 3)):
            for name2, j in (("own basin", 2), ("own basin, rock waits", 3), ("country, calendar year", 4)):
                gap = (out[on][:, j, col] - out[on][:, 1, col])[draw].mean(1)
                print(f"    {name2} less whole country, mean error against the {k}: {gap.mean():+.3f} ({np.quantile(gap, 0.05):+.3f} to {np.quantile(gap, 0.95):+.3f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
