"""2.4 The water table under open land against hand-dipped English boreholes, 1991 to 2020 (experiments/wells.yaml)."""

import csv
import warnings

import numpy as np

from wold.engine import Engine, Places, Record, Weather

CHECK = dict(
    id="2.4", mark="middle error under 0.5 m where the table lies under 3 m down; elsewhere the yearly swing within a factor of 1.5 at 2 wells in 3",
    data=["checks/data/wells.npz", "checks/data/wells.csv"],
    licence="Open Government Licence v3, Environment Agency (levels) and Met Office HadUK-Grid (climate); TerraClimate, CC BY 4.0 (years)",
    kind="split", parts=["build", "test", "sealed"], expected="fails on both counts: rock is drained as if it were soil (experiments/wells.yaml)", levels=["full"], minutes=1,
)
SUMMER, WINTER = [5, 6, 7, 8], [11, 0, 1, 2]


def modelled(d, table: str = "simple", rock_table: bool = False) -> np.ndarray:
    """The table's height over the stream (m), (wells, years, months) under grass."""
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"], rock=[str(r) for r in d["rock"]])
    w = d["weather"]
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], [table], ["off"], cover="grass", rock_table=rock_table)
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    out = [e.year(weather.year(y), keep=True)["months"]["table"][0] for y in range(len(r.years))]
    return np.stack(out[1:], 1) / 1000 / e._yield[:, None, None]


def summary(level):
    """Mean of summer, mean of winter, and the middle yearly swing, from months by year; years with 8 months or more."""
    level = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
    return np.nanmean(level[..., SUMMER], (1, 2)), np.nanmean(level[..., WINTER], (1, 2)), np.nanmedian(np.nanmax(level, -1) - np.nanmin(level, -1), 1)


def pumped(level) -> np.ndarray:
    """Likely pumped or otherwise not free, by the record's shape alone."""
    year = np.nanmean(level - np.nanmean(level, -1, keepdims=True), 1)
    late = np.isin(np.nanargmax(np.where(np.isnan(year), -np.inf, year), 1), [6, 7, 8, 9, 10])
    each = np.nanmean(level, -1)
    t = np.arange(each.shape[1])
    drift = np.array([abs(np.polyfit(t[~np.isnan(v)], v[~np.isnan(v)], 1)[0]) * np.ptp(t[~np.isnan(v)]) for v in each])
    return late | (drift > 2 * summary(level)[2])


def compare(data, rock_table: bool = False):
    """Per well of the part: measured and modelled depths (summer, winter) and swing."""
    at = {r["id"]: r for r in csv.DictReader(open(data.file("wells.csv")))}
    d = np.load(data.file("wells.npz"))
    on = np.array([at[i]["part"] == data.part for i in d["id"]])
    if not on.any():
        raise FileNotFoundError(f"no {data.part} wells fetched")
    d = {k: d[k] if k in ("habitats", "years") or k.startswith("year_") else d[k][on] for k in d.files}
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    place = {r["id"]: float(r["over_stream_m"]) for r in csv.DictReader(open(data.file("wells_place.csv")))}
    over = np.array([place[i] for i in d["id"]])  # over the nearest channel, at the well itself (experiments/wells_place.py)
    with np.errstate(all="ignore"):
        seen = summary(d["level"].astype(float))
        made = summary(np.where(np.isnan(d["level"]), np.nan, modelled(d, rock_table=rock_table)))  # the same months
    depth = lambda z, s: np.maximum(np.stack([z - s[0], z - s[1]], 1), 0)  # noqa: E731
    return d, np.stack([datum - seen[0], datum - seen[1]], 1), depth(over, made), seen[2], made[2]


def score(data, rock_table: bool) -> dict:
    """Over the wells whose record does not look pumped."""
    d, depth, guess, swing, swung = compare(data, rock_table)
    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    free = ~pumped(full)
    depth, guess, swing, swung = (v[free] for v in (depth, guess, swing, swung))
    low = depth.mean(1) < 3
    near = lambda a: float((np.abs(np.log(np.maximum(a, 0.01) / swing[~low])) < np.log(1.5)).mean())  # noqa: E731
    return {"wells": int(low.size), "left_out": int((~free).sum()), "shallow_wells": int(low.sum()), "shallow_error_m": float(np.median(np.abs(guess[low] - depth[low]))),
            "one_depth_error_m": float(np.median(np.abs(depth[low] - np.median(depth[low], 0)))), "swing_within_1.5": near(swung[~low]),
            "one_swing_within_1.5": near(np.median(swing[~low])), "swing_measured_m": float(np.median(swing[~low])), "swing_wold_m": float(np.median(swung[~low]))}


def run(level, data):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, rock = score(data, False), score(data, True)
    keep = ("shallow_error_m", "swing_within_1.5", "swing_wold_m")
    return dict(value=s["shallow_error_m"], unit="m, middle error of depth at shallow wells", n=s["wells"], baseline=s["one_depth_error_m"],
                passed=s["shallow_error_m"] < 0.5 and s["swing_within_1.5"] >= 2 / 3, parts=s | {f"by_rock_{k}": rock[k] for k in keep},
                note=f"swing within a factor of 1.5 at {s['swing_within_1.5']:.0%} of deeper wells, one number {s['one_swing_within_1.5']:.0%}; with the table by rock, an option, "
                     f"{rock['shallow_error_m']:.2f} m and {rock['swing_within_1.5']:.0%}. {s['left_out']} likely pumped wells left out")
