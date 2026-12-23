# ruff: noqa
"""The wells' memories tried on the build rivers' winter over summer flow. Run in a checkout that has river_season.py and its flows.

uv run --with scipy python PATH/rock_water_rivers.py out/rivers/basins.npz
"""


src = open("experiments/river_season.py").read()
i = src.index("total = km2.sum(1)")
exec(
    compile(
        src[:i].replace("Path(__file__).parents[1]", "Path('.').resolve()"),
        "rs",
        "exec",
    )
)
import numpy as np
from scipy.optimize import least_squares

WELL = {"chalk": 180.0, "limestone": 60.0, "sand and sandstone": 120.0, "other": 90.0}
days = np.array([WELL[g] for g in GROUPS])
S = {d: [wait(part[j], d) for j in range(N)] for d in set(days) | {47.0}}


def fl(sh, dd):
    return sum((1 - s) * part[j] + s * S[dd[j]][j] for j, s in enumerate(sh))


def fitw(on, dd):
    f = lambda p: np.r_[np.log(ratio(fl(p, dd)) / real)[on], (p - p.mean()) * 0.5]
    return least_squares(
        f, [0.5] * N, bounds=([0] * N, [1] * N), loss="soft_l1", f_scale=0.3
    ).x


tell("no waiting", ratio(part.sum(0)))
tell("one number", np.full(len(g), np.median(real)))
names = np.unique(basin)
order = np.random.default_rng(0).permutation(len(names))
fold = np.array([order[np.searchsorted(names, b)] % 6 for b in basin])
for nm, dd in (("47 days everywhere", np.full(N, 47.0)), ("wells days by rock", days)):
    out = np.empty(len(g))
    for f in range(6):
        te = fold == f
        out[te] = ratio(fl(fitw(~te, dd), dd))[te]
    print(nm, "shares", dict(zip(GROUPS, fitw(np.ones(len(g), bool), dd).round(2))))
    tell("  left-out basins", out)
    ch = (km2 @ (group == 0)[:, None].astype(float)).ravel() / km2.sum(1) > 0.5
    e = np.exp(np.abs(np.log(out / real)))
    print(
        "   chalk rivers",
        ch.sum(),
        "middle",
        np.median(e[ch]).round(2),
        "model/seen",
        np.median((out / real)[ch]).round(2),
    )
