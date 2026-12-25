"""What the yearly flow of rivers lacks where nothing lies under the soil that roots are known to drink: rain or the air's demand (river_miss.yaml).

uv run python experiments/river_miss.py STORE BASINS.npz     under a minute; WOLD_RAW_PATH set. Tells middles of many gauges and never one gauge's flow"""

import sys

import numpy as np
from deep_rivers import basins, leaves


def main(store, path):
    b = basins(store, path)
    few = sum(b["of"].values()) < 0.1
    want = {t: v.sum(1) for t, v in b["asked"].items()}
    rain = b["pr"].sum(1)
    flow = {t: leaves(b["tas"], b["pr"], v, b["record"], None) for t, v in b["asked"].items()}
    closed = {t: leaves(b["tas"], b["pr"], v, b["record"], None, crowns=1.0) for t, v in b["asked"].items()}
    lost = rain - b["gauged"]
    for name, on in {"rain under 1,000 mm": rain < 1000, "of these, without towns": (rain < 1000) & b["country"], "rain 1,000 to 1,500": (rain >= 1000) & (rain < 1500), "rain over 1,500": rain >= 1500, "over 1,000, all": rain >= 1000}.items():
        on = on & few
        mid = lambda v: f"{np.median(v[on]):5.0f}"  # noqa: B023, E731
        print(f"{name}: {on.sum()} gauges; rain {mid(rain)}, flow {mid(b['gauged'])}, rain less flow {mid(lost)}; our rain over the gauge notes' {np.nanmedian((rain / b['told'])[on]):.3f}")
        for t in flow:
            used = rain - flow[t]
            print(f"  {t:12s} asked {mid(want[t])}; lost {mid(used)}; flow too small by {mid(b['gauged'] - flow[t])}; a tenth of it under wood would take {np.median((flow[t] - closed[t])[on]) / 10:.0f} more; share of what is asked: ours {np.median((used / want[t])[on]):.2f}, gauges' {np.median((lost / want[t])[on]):.2f}; rain short, if the loss is right, by {np.median(((b['gauged'] - flow[t]) / rain)[on]):.1%}; the air asks less than the gauges lose at {np.mean((want[t] < lost)[on]):.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
