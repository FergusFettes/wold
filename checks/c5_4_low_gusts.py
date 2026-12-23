"""5.4 Gusts passed once in 10 and once in 50 years at three British stations, from their published curves."""

import numpy as np

from wold.engine import storm

CHECK = dict(
    id="5.4", mark="1-in-10 and 1-in-50 within 10 % at each station", data=["a figure read by eye"],
    licence="numbers read from Forestry Commission Bulletin 114, figure 2.12", kind="spent", expected="fails by a little: about 13 % at Eskdalemuir, as the rule by altitude did at Tiree", levels=["full"], minutes=1,
)
# easting, northing, hill lift (wold.cut.hill_lift, 200 m squares); then gust m/s and years between passings
STATIONS = {
    "Larkhill": ((413500, 144800, 0.024), [(35, 8.6), (40.2, 49), (42.1, 90)]),
    "Eskdalemuir": ((323500, 602600, -0.043), [(35, 4), (40, 14.5), (45, 58)]),
    "Tiree": ((99900, 744600, 0.003), [(40, 3), (45, 11), (49, 31)]),
}


def run(level, data):
    off, flat = {}, {}
    for name, (place, seen) in STATIONS.items():
        speed, years = np.array(seen).T
        slope, zero = np.polyfit(-np.log(-np.log(1 - 1 / years)), speed, 1)  # the straight line of a Gumbel plot
        for t in (10, 50):
            real = zero - slope * np.log(-np.log(1 - 1 / t))
            off[f"{name} {t}"] = float(storm.gust(storm.fifty_year_gust(*place), 1 - 1 / t)) / real - 1
            flat[f"{name} {t}"] = real
    middle = {t: np.mean([v for k, v in flat.items() if k.endswith(f" {t}")]) for t in (10, 50)}
    simple = max(abs(middle[int(k.split()[1])] / v - 1) for k, v in flat.items())
    worst = max(off, key=lambda k: abs(off[k]))
    return dict(value=abs(off[worst]), unit="largest error", n=len(off), baseline=float(simple), passed=abs(off[worst]) < 0.1, parts=off,
                note=f"worst at {worst} years; the spread from year to year was fitted to these stations")
