"""2.4 The water table under open land against hand-dipped English boreholes, 1991 to 2020 (experiments/wells.yaml)."""

import csv

import numpy as np

from wold.engine import Engine, Places, Record, Weather

CHECK = dict(
    id="2.4", mark="middle error under 0.5 m where the table lies under 3 m down; elsewhere the yearly swing within a factor of 1.5 at 2 wells in 3",
    data=["checks/data/wells.npz", "checks/data/wells.csv"],
    licence="Open Government Licence v3, Environment Agency (levels) and Met Office HadUK-Grid (climate); TerraClimate, CC BY 4.0 (years)",
    kind="split", parts=["build", "test", "sealed"], expected="fails on both counts: rock is drained as if it were soil (experiments/wells.yaml)", levels=["full"], minutes=1,
)
SUMMER, WINTER = [5, 6, 7, 8], [11, 0, 1, 2]


def modelled(d, table: str = "simple") -> np.ndarray:
    """The table's height over the stream (m), (wells, years, months) under grass."""
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"])
    w = d["weather"]
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], [table], ["off"], cover="grass")
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    out = [e.year(weather.year(y), keep=True)["months"]["table"][0] for y in range(len(r.years))]
    return np.stack(out[1:], 1) / 1000 / e._yield[:, None, None]


def summary(level):
    """Mean of summer, mean of winter, and the middle yearly swing, from months by year; years with 8 months or more."""
    level = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
    return np.nanmean(level[..., SUMMER], (1, 2)), np.nanmean(level[..., WINTER], (1, 2)), np.nanmedian(np.nanmax(level, -1) - np.nanmin(level, -1), 1)


def compare(data):
    """Per well of the part: measured and modelled depths (summer, winter) and swing."""
    at = {r["id"]: r for r in csv.DictReader(open(data.file("wells.csv")))}
    d = np.load(data.file("wells.npz"))
    on = np.array([at[i]["part"] == data.part for i in d["id"]])
    if not on.any():
        raise FileNotFoundError(f"no {data.part} wells fetched")
    d = {k: d[k] if k in ("habitats", "years") or k.startswith("year_") else d[k][on] for k in d.files}
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    over = np.maximum(datum - (d["cell_height"] - (d["area"] * d["height"]).sum(1)), 0)  # the well over its stream
    with np.errstate(all="ignore"):
        seen = summary(d["level"].astype(float))
        made = summary(np.where(np.isnan(d["level"]), np.nan, modelled(d)))  # the same months
    depth = lambda z, s: np.maximum(np.stack([z - s[0], z - s[1]], 1), 0)  # noqa: E731
    return d, np.stack([datum - seen[0], datum - seen[1]], 1), depth(over, made), seen[2], made[2]


def run(level, data):
    _, depth, guess, swing, swung = compare(data)
    low = depth.mean(1) < 3
    error = float(np.median(np.abs(guess[low] - depth[low])))
    flat = float(np.median(np.abs(depth[low] - np.median(depth[low], 0))))
    near = lambda a: float((np.abs(np.log(np.maximum(a, 0.01) / swing[~low])) < np.log(1.5)).mean())  # noqa: E731
    share, same = near(swung[~low]), near(np.median(swing[~low]))
    return dict(value=error, unit="m, middle error of depth at shallow wells", n=int(low.size), baseline=flat, passed=error < 0.5 and share >= 2 / 3,
                parts={"shallow_wells": int(low.sum()), "swing_within_1.5": share, "swing_simplest_rule": same, "middle_swing_measured": float(np.median(swing[~low])),
                       "middle_swing_wold": float(np.median(swung[~low]))},
                note=f"swing within a factor of 1.5 at {share:.0%} of deeper wells, simplest rule {same:.0%}; pumped wells cannot be told apart")
