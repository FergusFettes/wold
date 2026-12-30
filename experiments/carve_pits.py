"""Recompute the bed and slope of the recorded national network with the bounded `rivers.carve`, beside the stored bed.

    uv run python experiments/carve_pits.py [britain-recorded-3f8ee24f.npz]

Without a path it takes the network `checks/data/network.txt` names. The stored bed was made by the old rule, which let
the lowest pixel anywhere upstream set every bed below it. Prints how far each bed sits below its own terrain, the three
reaches named in wold #109, and summer depth at the River Habitat Survey build sites under each slope (experiments/river_size.py).
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from wold import habitat, rivers  # noqa: E402
import rivers_data  # noqa: E402

n = rivers.Network.load(sys.argv[1]) if len(sys.argv) > 1 else rivers_data.network()
bed = rivers.carve(n.down, n.floor, n.area_km2)
span = np.clip(
    rivers.P["slope_widths"] * habitat.P["width_coef"] * np.sqrt(habitat.P["bankfull_x_mean"] * n.mean),
    rivers.P["slope_min_m"],
    rivers.P["slope_max_m"],
)
slope = rivers._slope(n.cell, n.down, bed, n.shape[1], rivers.RES, span, rivers.P["slope_floor"])


def report(name, b, s):
    on = n.down >= 0
    rise = b[n.down[on]] - b[on]
    print(
        f"{name}: below terrain by >10 m {(n.floor - b > 10).sum()}, >20 m {(n.floor - b > 20).sum()}; "
        f"above it by >20 m {(b - n.floor > 20).sum()}; bed rises downstream at {(rise > 0).sum()} steps; "
        f"slope at its floor {(s <= rivers.P['slope_floor']).sum()}, of which upland and >10 m below terrain "
        f"{((s <= rivers.P['slope_floor']) & (n.floor > 50) & (n.floor - b > 10)).sum()}"
    )


report("stored bed", n.z, n.slope)
report("bounded bed", bed, slope)


def trace(easting, northing):
    j, out = int(np.argmin((n.x - easting) ** 2 + (n.y - northing) ** 2)), []
    while True:
        out.append(j)
        if n.down[j] < 0:
            return np.array(out)
        j = n.down[j]


for name, at, big in (
    ("Trent and Humber from the pit feeder", trace(481_475, 349_975), lambda a: n.mean[a] >= 80),
    ("Teign from the pit feeder", trace(285_125, 75_625), lambda a: n.area_km2[a] >= 200),
    ("the Highland line that climbs", trace(202_725, 773_425), lambda a: np.ones(a.size, bool)),
):
    a = at[big(at)]
    depth = lambda s: rivers.depth(n.mean[a], n.mean[a], s[a]).mean()  # noqa: E731
    print(
        f"{name}: {a.size} pixels, bed {n.z[a].min():.1f} to {bed[a].min():.1f} m at its lowest, "
        f"{n.z[at[0]]:.1f} to {bed[at[0]]:.1f} m at the pixel traced from (terrain {n.floor[at[0]]:.1f} m), "
        f"mean depth at mean flow {depth(n.slope):.2f} to {depth(slope):.2f} m"
    )


class Data:
    def file(self, name):
        return Path(__file__).parents[1] / "checks/data" / name


s, at, given = rivers_data.survey(Data(), n, "build")
flow, mean, _ = rivers_data.in_month(n, at, s["month"])
summer = (s["month"] >= 5) & (s["month"] <= 9)
fold = ((s["x"] // 50_000 + 7 * (s["y"] // 50_000)).astype(int) % 5)[summer]


def robust(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return minimize(lambda p: np.sum(np.sqrt((y - X @ p) ** 2 + 0.01)), b).x


for name, whole in (("stored slope", n.slope), ("bounded slope", slope)):
    at_sites = whole[at]
    shipped = np.log(rivers.depth(flow, mean, at_sites)[summer] / s["depth_m"][summer])
    X = np.stack([np.ones(at.size), np.log(mean), np.log(at_sites), (s["at"] == "riffle") * 1.0], 1)[summer]
    y = (np.log(s["depth_m"]) - 0.40 * np.log(flow / mean))[summer]
    held = np.zeros(summer.sum())
    for q in range(5):
        f = fold == q
        held[f] = y[f] - X[f] @ robust(X[~f], y[~f])
    near = lambda e: np.mean(np.abs(e) <= np.log(1.5))  # noqa: E731
    print(
        f"{name}, {summer.sum()} summer build depths of {given} given: as shipped, middle error {np.median(np.abs(shipped)):.3f} in log, "
        f"{near(shipped):.1%} within 1.5; refitted on land left out, {np.median(np.abs(held)):.3f}, {near(held):.1%}"
    )
