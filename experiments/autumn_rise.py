"""When rivers begin to rise in autumn, wold against the build gauges (autumn_rise.yaml).

uv run python experiments/autumn_rise.py out/rivers/basins.npz     (experiments/monthly_flows.py and gauge_basins.py first; WOLD_RAW_PATH set)"""

import csv
import re
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.optimize import least_squares

from waited_twice import TWICE, TWICE_DAYS
from wold import rivers
from wold.engine import Engine, Places, Record
from wold.sources import Raw
from wold.sources.records import terraclimate

ROOT = Path(__file__).parents[1]


def climb(q: np.ndarray) -> np.ndarray:
    """(rivers, 12) to months after 1 June at which flow has climbed half way from its lowest month to its highest."""
    out = []
    for f in q:
        r = np.roll(np.asarray(f, float), -5)  # June first
        low = int(np.argmin(r[:7]))
        high = low + int(np.argmax(r[low:]))
        half = (r[low] + r[high]) / 2
        k = next(i for i in range(low, high + 1) if r[i] >= half)
        out.append(k if k == low else k - 1 + (half - r[k - 1]) / (r[k] - r[k - 1]))
    return np.array(out)


def seen(ids: list[str]) -> np.ndarray:
    total = {}
    for r in csv.DictReader(open(ROOT / "data/raw/nrfa/monthly_build.csv")):
        total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    return np.array([[np.mean(total[i, m]) for m in range(12)] for i in ids])


def runoff(tas, pr, pet, record: Record | None = None, table: str = "simple", settle: int = 3) -> np.ndarray:
    """Water leaving the soil, (basins, 12): wold's rivers' own rule, in the average year or as the mean of recorded years."""
    n = len(tas)
    one = np.ones((n, 1))
    e = Engine(Places(["b"] * n, ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam")), ["fine"], [table], ["off"], cover="grass")
    years = 1 if record is None else len(record.years)
    out = np.zeros((n, 12))
    for y in range(-settle, years):
        for m in range(12):
            before = e.books[0, :, 3].copy()
            t, p, d = (tas[:, m], pr[:, m], pet[:, m]) if record is None else (
                tas[:, m] + record.tas[max(y, 0), :, m], pr[:, m] * record.pr[max(y, 0), :, m], pet[:, m] * record.pet[max(y, 0), :, m])
            e.month(t[None], p[None], d[None])
            if y >= 0:
                out[:, m] += e.books[0, :, 3] - before
    return out / years


def one_wait(q: np.ndarray, part: np.ndarray, djf_jja: np.ndarray, basin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flow when water waits once, each gauge by shares and days fitted without its own basin; the fit to all; and its flow.
    `part` is the share of each gauge's land in each group of WAITS. The fit is that of river_season.py."""
    n = part.shape[1]

    def flow(p, on=slice(None)):
        held = (part[on] @ p[:n])[:, None]
        return (1 - held) * q[on] + held * rivers.wait(q[on], np.exp(p[n]))

    def fit(on):
        f = lambda p: np.r_[np.log(winter(flow(p, on)) / djf_jja[on]), (p[:n] - p[:n].mean()) * 0.5]  # noqa: E731
        return least_squares(f, [0.5] * n + [np.log(90)], bounds=([0] * n + [np.log(20)], [1] * n + [np.log(1500)]), loss="soft_l1", f_scale=0.3).x

    out, names = np.zeros_like(q), np.unique(basin)
    for fold in range(6):
        left = np.isin(basin, names[fold::6])
        out[left] = flow(fit(~left), left)
    p = fit(np.ones(len(q), bool))
    return out, np.r_[p[:n], np.exp(p[n])], flow(p)


def winter(q: np.ndarray) -> np.ndarray:
    return q[:, [11, 0, 1]].mean(1) / np.maximum(q[:, 5:8].mean(1), 1e-9)


def nearest(raw: Raw, x, y) -> Record:
    """The kept record nearest each point, so that nothing is fetched."""
    files = [p for r in raw.dirs for p in (Path(r) / "terraclimate").glob("*.csv") if re.fullmatch(r"-?[\d.]+_-?[\d.]+\.csv", p.name)]
    spots = np.array([[float(v) for v in p.stem.split("_")] for p in files])
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    away = np.hypot((lat[:, None] - spots[:, 0]) * 111, (lon[:, None] - spots[:, 1]) * 65)
    print(f"weather records: {len(files)} kept, the nearest {np.median(away.min(1)):.0f} km off in the middle, {away.min(1).max():.0f} at most")
    return Record.of([terraclimate(raw, spots[i, 1], spots[i, 0]) for i in away.argmin(1)])


def main(path: str) -> None:
    d = np.load(path)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    tas, pr, pet = (share @ np.where(ok[:, None], np.nan_to_num(d[c].astype(float)), 0) / (share @ ok)[:, None] for c in ("tas", "pr", "pet"))
    group = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
    held = share @ np.array(list(TWICE.values()))[group]
    lead = np.array([share[:, group == j].sum(1) for j in range(len(rivers.WAITS))]).argmax(0)
    sup, bed = np.nan_to_num(d["superficial_class"]).astype(int), np.nan_to_num(d["bedrock_class"]).astype(int)
    from wold.sources.ground import BEDROCK, SUPERFICIAL
    till, mud, peat = share @ (sup == SUPERFICIAL.index("till")), share @ (bed == BEDROCK.index("mudstone_shale")), share @ (sup == SUPERFICIAL.index("peat"))
    river = lambda q: (1 - held)[:, None] * q + held[:, None] * rivers.wait(q, TWICE_DAYS)  # noqa: E731
    months = seen(ids)
    real, want = climb(months), winter(months)
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    record = nearest(Raw.default(download=False), x, y)
    part = np.stack([share[:, group == j].sum(1) for j in range(len(rivers.WAITS))], 1)
    basin = np.array([int(i) // 1000 for i in ids])
    flows = {"twice, average year": river(runoff(tas, pr, pet)), "twice, recorded years": river(runoff(tas, pr, pet, record))}
    for name, rec in (("average year", None), ("recorded years", record)):
        flows[f"once, {name}"], p, _ = one_wait(runoff(tas, pr, pet, rec, "off"), part, want, basin)
        print(f"once, {name}: share that waits {dict(zip(rivers.WAITS, p[:-1].round(2).tolist(), strict=True))}, {p[-1]:.0f} days")
    for name, q in flows.items():
        e = np.exp(np.abs(np.log(winter(q) / want)))
        shape = np.abs(q / q.mean(1, keepdims=True) - months / months.mean(1, keepdims=True)).mean(1)
        print(f"{name:24s} winter over summer: middle {np.median(e):.2f} out, within 1.5 {np.mean(e <= 1.5):.0%}; month by month {np.median(shape):.2f} of the mean flow out")
    late = {n: climb(q) - real for n, q in flows.items()}
    rain = pr.sum(1)
    sets = {"all": rain > 0} | {n: lead == j for j, n in enumerate(rivers.WAITS)} | {"other, till over half": (lead == 3) & (till > 0.5), "other, mudstone over half": (lead == 3) & (mud > 0.5),
            "peat over a fifth": peat > 0.2, "rain under 800": rain < 800, "800 to 1500": (rain >= 800) & (rain < 1500), "over 1500": rain >= 1500, "mudstone or till, under 1000": (lead == 3) & (till + mud > 0.5) & (rain < 1000)}
    print(f"{'months late':32s}   n   gauge climbs at |", " | ".join(f"{n}" for n in late))
    for n, on in sets.items():
        if on.sum() > 2:
            print(f"{n:32s} {on.sum():3d} {np.median(real[on]):8.2f}        |", " | ".join(f"{np.median(v[on]):+.2f}  {np.quantile(v[on], 0.25):+.2f} to {np.quantile(v[on], 0.75):+.2f}" for v in late.values()))


if __name__ == "__main__":
    main(sys.argv[1])
