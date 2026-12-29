"""Rain that swells and fades in even cycles: do the stores of two_clocks.py keep the hill's beat? Synthetic; see rain_beat.yaml.

    uv run python experiments/groundwater/rain_beat.py [checks|beats|limit|others]     all of them without a word
"""

import sys

import numpy as np
from mound_length import DEEP, soil
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from two_clocks import AGES, LENGTH, LONG, SHORT, SLOW, store, true

from wold.physics import Hillslope

K, SY = soil("loam")
D = K * DEEP / SY  # m2/day
HILL = Hillslope(LENGTH, K, DEEP, SY)
PERIODS = (3.0, 15.0, 30.0, 90.0, 365.0)  # days
MARK = 0.10
GRIDS = (400, 800, 1600)
# Clocks in days and shares of the fast stores as two_clocks.py ladder found them, by how many; frozen.
FAST = {
    1: ([649.6676810489687], [0.1894305308612978]),
    2: ([7.81592567797692, 1100.0639203043022], [0.014746041288558652, 0.17468448957273913]),
    3: ([1.6195213252195153, 46.528602046484956, 1336.759679966995], [0.004897604287641382, 0.022888773999121582, 0.1616441525745349]),
    4: ([0.5756624755882958, 9.497642923374936, 156.69810857091073, 2585.304314744196], [0.0026378155308463083, 0.00923069891920337, 0.0382070264532173, 0.13935498995827908]),
    5: ([0.22054705062574728, 2.303464177458175, 24.058119125958672, 251.2707171845428, 2624.3520112222654], [0.0017024071664581571, 0.003424883729856053, 0.012569559574645402, 0.03871218978125614, 0.13302149060908205]),
}


def ladder(n):
    clocks, shares = FAST[n]
    return np.r_[HILL.late_rate, 1 / np.array(clocks)], np.r_[SLOW, shares]


def strip(period):
    """Outflow's swing over the rain's, as one complex number: tanh(z) / z, z = L sqrt(i w / D)."""
    z = LENGTH * np.sqrt(2j * np.pi / np.asarray(period, float) / D)
    return np.tanh(z) / z


def stores(rates, shares, period):
    w = 2 * np.pi / np.asarray(period, float)
    return (shares * rates / (rates + 1j * w[..., None])).sum(-1)


def off(rates, shares, period):
    return np.abs(stores(rates, shares, period) / strip(period) - 1)


def lag(h, period):
    """Days by which the outflow's peak follows the rain's."""
    return -np.angle(h) * np.asarray(period) / (2 * np.pi)


def resolved(period, n):
    """The repeating state itself: S dx (dh/dt) = rain + what flows in, for rain of mean 1 per unit length. Mean and swing of head, and outlet conductance."""
    edges = LENGTH * np.linspace(0, 1, n + 1) ** 2
    dx = np.diff(edges)
    out, links = 2 * K * DEEP / dx[0], 2 * K * DEEP / (dx[:-1] + dx[1:])

    def solve(turn):
        diag = np.r_[out, links] + np.r_[links, 0] + turn * SY * dx
        return solve_banded((1, 1), np.array([np.r_[0, -links], diag, np.r_[-links, 0]]), dx + 0 * turn)

    return solve(0.0), solve(2j * np.pi / period), out, dx


def checks():
    print("cells; swing off the closed form, worst period; lowest head and flow over a cycle, share of their means; rain over a cycle less outflow; the same at 2,000 moments with storage; change from the last grid")
    was = None
    for n in GRIDS:
        got, low, flow, cycle, now = [], np.inf, np.inf, 0.0, 0.0
        for period in PERIODS:
            mean, swing, out, dx = resolved(period, n)
            w, t = 2 * np.pi / period, np.arange(2000) / 2000 * period
            h = swing[0] * out / LENGTH
            got.append(h)
            low = min(low, ((mean - np.abs(swing)) / mean).min())
            turn = np.exp(1j * w * t)
            q = mean[0] * out / LENGTH + (h * turn).real
            flow = min(flow, q.min())
            cycle = max(cycle, abs(q.mean() - 1))
            gains = (1j * w * SY * (dx @ swing) / LENGTH * turn).real
            now = max(now, np.abs(1 + turn.real - q - gains).max())
        got = np.array(got)
        change = "" if was is None else f"{np.abs(got / was - 1).max():.1e}"
        print(f"  {n:5} {np.abs(got / strip(PERIODS) - 1).max():.1e}  {low:.5f} {flow:.5f}  {cycle:.1e} {now:.1e}  {change}")
        assert low > 0 and flow > 0 and cycle < 1e-7 and now < 1e-7
        was = got
    # The same swing summed from the strip's own shapes, each share 8 / (pi odd)^2.
    odd = 2 * np.arange(200000) + 1.0
    many = np.array([stores(HILL.late_rate * odd**2, 8 / (np.pi * odd) ** 2, p) for p in PERIODS])
    print(f"  200,000 shapes of the strip against the closed form: {np.abs(many / strip(PERIODS) - 1).max():.1e}")
    rates, shares = ladder(4)
    told = [abs(sum(store(s, r, a, h) for r, s in zip(rates, shares, strict=True)) / true(a, h).item() - 1) for a in AGES for h in (SHORT, LONG)]
    print(f"  frozen stores: shares add to 1 within {abs(shares.sum() - 1):.0e}; worst on single storms of five ages {100 * max(told):.2f} % (two_clocks.yaml has 8.2 for every age)")


def beats():
    rates, shares = ladder(4)
    print("period days; resolved swing % of the rain's, lag degrees and days; stores; error of the swing as a complex number, of its size, lag's error days; lowest flow of the stores over the mean")
    for p in PERIODS:
        a, b = strip(p), stores(rates, shares, p)
        print(
            f"  {p:4.0f}  {100 * abs(a):.4f} {-np.degrees(np.angle(a)):.2f} {lag(a, p):.3f}   {100 * abs(b):.4f} {-np.degrees(np.angle(b)):.2f} {lag(b, p):.3f}"
            f"   {100 * abs(b / a - 1):.2f} {100 * (abs(b / a) - 1):+.2f} {lag(b, p) - lag(a, p):+.3f}   {1 - abs(b):.5f}"
        )
    fine = np.geomspace(0.05, 1e7, 200001)
    e = off(rates, shares, fine)
    bad = np.flatnonzero(e > MARK)
    edge = brentq(lambda p: off(rates, shares, p) - MARK, fine[bad[-1]], fine[bad[-1] + 1])
    above = fine > edge
    i = np.flatnonzero(above)[e[above].argmax()]
    print(f"  over every period from 0.05 days: over 10 % last at {edge:.3f} days; beyond it never worse than {100 * e[i]:.2f} %, near {fine[i]:.4g} days")
    print("  peaks of the error beyond it, days and %:", ", ".join(f"{fine[j]:.3g} {100 * e[j]:.1f}" for j in np.flatnonzero((e[1:-1] > e[:-2]) & (e[1:-1] > e[2:])) + 1 if fine[j] > edge))


def limit():
    rates, shares = ladder(4)
    pull = shares @ rates
    print(f"quick cycles: strip's gain nears sqrt(D / w) / L at 45 degrees; the stores' nears sum(share x rate) / w = {pull:.6f} / w at 90. Period days: strip's gain over its limit, lag; stores' gain over theirs, lag; stores over strip, and by the two limits")
    for p in (10.0, 3.0, 1.0, 0.3, 0.1, 0.01, 0.001):
        w = 2 * np.pi / p
        a, b = strip(p), stores(rates, shares, p)
        la, lb = np.sqrt(D / w) / LENGTH, pull / w
        print(f"  {p:6}  {abs(a) / la:.4f} {-np.degrees(np.angle(a)):.2f}   {abs(b) / lb:.4f} {-np.degrees(np.angle(b)):.2f}   {abs(b / a):.4f} {lb / la:.4f}   error {100 * abs(b / a - 1):.1f} %")
    w = (pull * LENGTH) ** 2 / D
    print(f"  the limits cross at a period of {2 * np.pi / w:.3f} days; the quickest store's clock {1 / rates.max():.3f}")


def others():
    print("other stores, error of the swing % by period; then the least period beyond which all pass")
    rows = {f"slow and {n} fast": ladder(n) for n in FAST}
    rows |= {"one store, exact clock": (np.array([HILL.late_rate]), np.ones(1)), "one store, engine now": (np.array([4 * HILL.late_rate]), np.ones(1))}
    fine = np.geomspace(0.05, 1e8, 100001)
    for name, (rates, shares) in rows.items():
        e = off(rates, shares, fine)
        bad = np.flatnonzero(e > MARK)
        print(f"  {name:24}", " ".join(f"{100 * off(rates, shares, p):7.2f}" for p in PERIODS), f"   {fine[bad[-1]]:.3g}")
    a = strip(365.0)
    print("  over a year, swing % of the rain's and lag days: strip", f"{100 * abs(a):.3f} {lag(a, 365):.1f};", "; ".join(f"{k} {100 * abs(stores(*rows[k], 365.0)):.3f} {lag(stores(*rows[k], 365.0), 365):.1f}" for k in list(rows)[-2:]))


if __name__ == "__main__":
    ways = {"checks": checks, "beats": beats, "limit": limit, "others": others}
    for word in sys.argv[1:] or ways:
        ways[word]()
