"""Width and depth against flow, fitted to the build sites of the River Habitat Survey.

uv run python experiments/river_size.py"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from rivers_data import in_month, network, survey  # noqa: E402


class Data:
    def file(self, name):
        return Path(__file__).parents[1] / "checks/data" / name


n = network()
s, at, _ = survey(Data(), n, "build")
flow, mean, slope = in_month(n, at, s["month"])
fold = (s["x"] // 50_000 + 7 * (s["y"] // 50_000)).astype(int) % 5
one, L = np.ones(at.size), np.log
near = lambda e: f"{np.mean(np.abs(e) <= L(1.5)):.0%} within 1.5"  # noqa: E731


def line(name, y, *x):
    X = np.stack([one, *x], 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = np.zeros(at.size)
    for k in range(5):
        t = fold == k
        e[t] = y[t] - X[t] @ np.linalg.lstsq(X[~t], y[~t], rcond=None)[0]
    print(f"{name:52s} {np.exp(b[0]):.3f} {b[1:].round(3)}  on land not fitted: {near(e)}, log sd {e.std():.2f}")


print(at.size, "sites")
line("bankfull ~ mean flow", L(s["bankfull_m"]), L(mean))
line("bankfull ~ drained area", L(s["bankfull_m"]), L(n.area_km2[at]))
line("bankfull ~ mean flow, slope", L(s["bankfull_m"]), L(mean), L(slope))
line("water width ~ mean flow", L(s["width_m"]), L(mean))
line("water width ~ mean flow, month over mean", L(s["width_m"]), L(mean), L(flow / mean))
line("water width ~ mean flow, slope", L(s["width_m"]), L(mean), L(slope))
line("depth ~ mean flow", L(s["depth_m"]), L(mean))
line("depth ~ mean flow, slope", L(s["depth_m"]), L(mean), L(slope))
line("depth ~ month's flow, slope", L(s["depth_m"]), L(flow), L(slope))
line("depth ~ month's flow over seen width, slope", L(s["depth_m"]), L(flow / s["width_m"]), L(slope))
r = s["at"] == "riffle"
print("depth seen: riffle over others at the same flow", np.exp(np.linalg.lstsq(np.stack([one, L(mean), r * 1.0], 1), L(s["depth_m"]), rcond=None)[0][2]).round(2))

# As used: size at mean flow, fitted by least absolute error (a few sites are matched to the wrong river), times (flow / mean flow)
# to the power Leopold and Maddock 1953 give for one place: 0.26 for width, 0.40 for depth.



def robust(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return minimize(lambda p: np.sum(np.sqrt((y - X @ p) ** 2 + 0.01)), b).x


Lm, Lq, Ls, La = L(mean), L(flow / mean), L(slope), L(n.area_km2[at])
summer = (s["month"] >= 5) & (s["month"] <= 9)
for name, y, power, xs in (("width", L(s["width_m"]), 0.26, {"mean flow": [Lm], "area": [La]}),
                           ("depth, May to September", L(s["depth_m"]), 0.40, {"mean flow": [Lm], "mean flow, slope": [Lm, Ls], "area": [La], "area, slope": [La, Ls]}),
                           ("bankfull", L(s["bankfull_m"]), 0.0, {"mean flow": [Lm]})):
    k = summer if "May" in name else np.ones(at.size, bool)
    for what, x in xs.items():
        for p in (power, 0.0):
            X, t = np.stack([one, *x], 1)[k], (y - p * Lq)[k]
            e = np.zeros(k.sum())
            for q in range(5):
                f = fold[k] == q
                e[f] = t[f] - X[f] @ robust(X[~f], t[~f])
            b = robust(X, t)
            print(f"{name} ~ {what}, flow at a place ^{p}: {np.exp(b[0]):.3f} {b[1:].round(3)}  on land not fitted: {near(e)}, typical {np.median(np.abs(e)):.2f}")

r = (s["at"] == "riffle") * 1.0
X, y = np.stack([one, Lm, Ls, r], 1)[summer], (L(s["depth_m"]) - 0.40 * Lq)[summer]
e = np.zeros(summer.sum())
for q in range(5):
    f = fold[summer] == q
    e[f] = y[f] - X[f] @ robust(X[~f], y[~f])
b = robust(X, y)
print(f"used for depth: run_at_mean {np.exp(b[0]):.3f}, depth_exp {b[1]:.3f}, depth_slope_exp {b[2]:.3f}, riffle_share {np.exp(b[3]):.2f}; on land not fitted: {near(e)}")
b = robust(np.stack([one, Lm], 1), L(s["width_m"]) - 0.26 * Lq)
print(f"used for width: width_at_mean {np.exp(b[0]):.2f}, width_exp {b[1]:.3f}")
