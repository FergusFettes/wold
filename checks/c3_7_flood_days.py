"""3.7 How long English rivers stand over their natural bank, and when, 1990 to 2020 (experiments/floods.yaml).

It cannot see how often banks are topped, which the natural bank fixes by definition, nor how far or how deep the water spreads."""

import csv

import numpy as np

from wold.engine.flood import flood_days

CHECK = dict(
    id="3.7", mark="middle error of days a year at least a fifth under one number's; winter share within 0.1", data=["checks/data/flood_days.csv", "checks/data/flood_basins.csv"],
    licence="Open Government Licence v3, Environment Agency (flows) and British Geological Survey (rock)", kind="split", parts=["build", "test", "sealed"],
    expected="beats one number by about 15 %, short of the fifth (experiments/floods.yaml)", levels=["full"], minutes=1,
)
WOLD_TODAY = 10.0  # days, every floodplain


def run(level, data):
    seen = [r for r in csv.DictReader(open(data.file("flood_days.csv")))]
    basin = {r["id"]: r for r in csv.DictReader(open(data.file("flood_basins.csv")))}
    usual = float(np.median([float(r["days"]) for r in seen if r["part"] == "build"]))
    seen = [r for r in seen if r["part"] == data.part and r["id"] in basin]
    if not seen:
        raise FileNotFoundError(f"no {data.part} gauges fetched")
    real = {k: np.array([float(r[k]) for r in seen]) for k in ("days", "longest", "wet_year", "winter")}
    chalk = np.array([float(basin[r["id"]]["chalk"]) for r in seen])
    made = flood_days(chalk, [[float(basin[r["id"]][f"m{k}"]) for k in range(1, 13)] for r in seen])
    off = lambda a, b: np.abs(np.log(np.maximum(a, 0.03) / np.maximum(b, 0.03)))  # noqa: E731
    error, flat = (float(np.median(off(v, real["days"]))) for v in (made["days"], usual))
    winter = float(np.median(np.abs(made["winter"] - real["winter"])))
    two = lambda v, k="days": float(np.mean(off(v, real[k]) < np.log(2)))  # noqa: E731
    parts = {"days_measured": float(np.median(real["days"])), "days_rule": float(np.median(made["days"])), "within_2": two(made["days"]), "one_number_within_2": two(usual),
             "wold_today_within_2": two(WOLD_TODAY), "longest_within_2": two(made["longest"], "longest"), "wet_year_within_2": two(made["wet_year"], "wet_year"), "winter_error": winter,
             "chalk_rivers": int((chalk > 0.5).sum())}
    if (chalk > 0.5).any():
        parts |= {"chalk_days_measured": float(np.median(real["days"][chalk > 0.5])), "chalk_days_rule": float(np.median(made["days"][chalk > 0.5]))}
    return dict(value=float(np.exp(error)), unit="times out, middle gauge, days a year over the bank", n=len(seen), baseline=float(np.exp(flat)), passed=error <= 0.8 * flat and winter <= 0.1, parts=parts,
                note=f"error {error / flat:.2f} of one number's; within 2 at {parts['within_2']:.0%}, one number {parts['one_number_within_2']:.0%}, the 10 days wold gives every floodplain {parts['wold_today_within_2']:.0%}")
