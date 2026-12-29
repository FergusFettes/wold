"""How far from the stream must rain's beat be known to tell the outflow's? Synthetic; see rain_reach.yaml.

    uv run python experiments/groundwater/rain_reach.py [checks|pairs|depth|bigger|worst]     all of them without a word

Rain has one mean everywhere and swings from nought to twice that. Inland of r = c sqrt(2 D / w) it swings the other way.
The forecast is the uniform hill's swing times the mean swing of the rain between the stream and r, which is 1 in every case here.
"""

import sys

import numpy as np
from rain_beat import D, K, LENGTH, SY, lag, strip
from mound_length import DEEP
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize_scalar

PERIODS = (30.0, 90.0, 365.0)
SPLITS = (0.5, 1.0, 2.0, 3.0, 4.0)  # c
MARK = 0.10
GRIDS = (20, 40, 80)  # cells to a depth sqrt(2 D / w)


def depth(period):
    """sqrt(2 D / w), m: over this the rain's beat fades by e and falls back by a radian on its way to the stream."""
    return np.sqrt(D * period / np.pi)


def tail(r, period):
    """The part of the uniform swing that comes from inland of r, on the strip: sinh(k (L - r)) / sinh(k L), k = (1 + i) / depth."""
    k = (1 + 1j) / depth(period)
    return np.exp(-k * r) * -np.expm1(-2 * k * (LENGTH - r)) / -np.expm1(-2 * k * LENGTH)


def grid(period, n):
    """Even cells to six depths, so that every boundary is a face, then cells that grow to the divide."""
    d = depth(period)
    near = d * np.arange(6 * n + 1) / n
    return np.r_[near, near[-1] * np.geomspace(1, LENGTH / near[-1], 6 * n + 1)[1:-1], LENGTH]


def resolved(edges, swing, period):
    """Mean head, and head's swing for rain that swings by `swing` in each cell; conductance to the stream; cell widths."""
    dx = np.diff(edges)
    out, links = 2 * K * DEEP / dx[0], 2 * K * DEEP / (dx[:-1] + dx[1:])

    def solve(turn, rain):
        diag = np.r_[out, links] + np.r_[links, 0] + turn * SY * dx
        return solve_banded((1, 1), np.array([np.r_[0, -links], diag, np.r_[-links, 0]]), rain * dx + 0 * turn)

    return solve(0.0, 1.0), solve(2j * np.pi / period, swing), out, dx


def outflow(period, r, n):
    """Swing of the outflow over the rain's for the pair: beating together, and reversed inland of r."""
    edges = grid(period, n)
    assert np.isclose(edges, r, rtol=1e-12).any()
    inland = edges[:-1] >= r * (1 - 1e-12)
    return [resolved(edges, s, period) for s in (np.ones(inland.size), np.where(inland, -1.0, 1.0))]


def checks():
    print("cells to a depth; swings off the closed form, worst of all pairs; lowest head and flow over a cycle, share of their means; a cycle's rain less its outflow; rain, outflow and storage at 1,000 moments; change from the last grid")
    was = None
    for n in GRIDS:
        got, off, low, flow, cycle, now = [], 0.0, np.inf, np.inf, 0.0, 0.0
        for period in PERIODS:
            w, t = 2 * np.pi / period, np.arange(1000) / 1000 * period
            turn = np.exp(1j * w * t)
            for c in SPLITS:
                r = c * depth(period)
                for sign, (mean, swing, out, dx) in zip((0, 1), outflow(period, r, n), strict=True):
                    h = swing[0] * out / LENGTH
                    got.append(h)
                    off = max(off, abs(h / (strip(period) * (1 - 2 * sign * tail(r, period))) - 1))
                    low = min(low, ((mean - np.abs(swing)) / mean).min())
                    q = mean[0] * out / LENGTH + (h * turn).real
                    flow, cycle = min(flow, q.min()), max(cycle, abs(q.mean() - 1))
                    beat = 1 - sign * 2 * (LENGTH - r) / LENGTH  # of all the rain on the hill
                    gains = (1j * w * SY * (dx @ swing) / LENGTH * turn).real
                    now = max(now, np.abs(1 + (beat * turn).real - q - gains).max())
        got = np.array(got)
        change = "" if was is None else f"{np.abs(got / was - 1).max():.1e}"
        print(f"  {n:4} {off:.1e}  {low:.5f} {flow:.5f}  {cycle:.1e} {now:.1e}  {change}")
        assert low > 0 and flow > 0 and cycle < 1e-7 and now < 1e-7
        was = got


def pairs():
    print("period days, depth m; c, boundary m; swing % of the rain's and lag days, resolved: together, reversed inland, forecast for both; the reversed one's error over the uniform swing, by hand 2 e^-c; size's and lag's part; error of both if the rain inside is taken as all there is, by hand e^-c")
    for period in PERIODS:
        print(f"  {period:.0f} days, {depth(period):.4f} m")
        said = strip(period)
        for c in SPLITS:
            r = c * depth(period)
            one, two = (s[0] * out / LENGTH for _, s, out, _ in outflow(period, r, GRIDS[-1]))
            alone = said * (1 - tail(r, period))
            print(
                f"    {c:3} {r:7.3f}  {100 * abs(one):.4f} {lag(one, period):7.3f}  {100 * abs(two):.4f} {lag(two, period):7.3f}  {100 * abs(said):.4f} {lag(said, period):7.3f}"
                f"   {100 * abs(two - said) / abs(one):6.2f} {200 * np.exp(-c):6.2f}   {100 * (abs(said) / abs(two) - 1):+6.2f} % {lag(said, period) - lag(two, period):+.3f} d"
                f"   {100 * abs(one - alone) / abs(one):.2f} {100 * abs(two - alone) / abs(one):.2f} {100 * np.exp(-c):.2f}"
            )


def depth_needed():
    print("least depth that passes: period days; c and m, forecast as asked; c and m, rain inside taken as all; share of the hill; by hand ln 20 =", f"{np.log(20):.5f}, ln 10 = {np.log(10):.5f}")
    for period in (3.0, *PERIODS, 3650.0, 36500.0):
        d = depth(period)
        a, b = (brentq(lambda c, f=f: f * abs(tail(c * d, period)) - MARK, 0.01, LENGTH / d * 0.999) for f in (2, 1))
        print(f"  {period:6.0f}  {a:.5f} {a * d:7.3f}   {b:.5f} {b * d:7.3f}   {a * d / LENGTH:.4f}   {a * d / np.sqrt(period):.5f} m over the root of the period")


def bigger():
    size = lambda c: abs(1 - 2 * np.exp(-(1 + 1j) * c))  # noqa: E731
    print("reversed over uniform swing on an endless hill is |1 - 2 e^-(1+i)c|: over 1 where cos c < e^-c")
    edges = [brentq(lambda c: np.cos(c) - np.exp(-c), *x) for x in ((1.0, 2.0), (4.0, 5.0))]
    top, least = (minimize_scalar(f, bounds=b, method="bounded", options={"xatol": 1e-10}) for f, b in ((lambda c: -size(c), (1, 4)), (size, (0.01, 1.2))))
    print(f"  larger from c = {edges[0]:.4f} to {edges[1]:.4f}; most at {top.x:.4f}, {100 * (size(top.x) - 1):+.2f} %; least at {least.x:.4f}, {100 * (size(least.x) - 1):+.2f} %")
    for period in PERIODS:
        # That boundary falls on no face of the even grid, so one is made for it.
        r, e = top.x * depth(period), grid(period, GRIDS[-1])
        e[np.abs(e - r).argmin()] = r
        h = [resolved(e, s, period) for s in (np.ones(e.size - 1), np.where(e[:-1] >= r, -1.0, 1.0))]
        print(f"  resolved, {period:.0f} days, boundary {r:.3f} m: {100 * (abs(h[1][1][0]) / abs(h[0][1][0]) - 1):+.2f} %")


def worst():
    print("beyond the pair, 30 days: any beat inland, of any lag and up to full size; then the same mean inside but not even there")
    period = 30.0
    d = depth(period)
    edges = grid(period, GRIDS[-1])
    dx = np.diff(edges)
    # The reply to rain in one cell, for every cell at once: the problem is its own mirror, so one solve with the source at the outlet gives it.
    out, links = 2 * K * DEEP / dx[0], 2 * K * DEEP / (dx[:-1] + dx[1:])
    diag = np.r_[out, links] + np.r_[links, 0] + 2j * np.pi / period * SY * dx
    reply = solve_banded((1, 1), np.array([np.r_[0, -links], diag, np.r_[-links, 0]]), np.r_[out, np.zeros(dx.size - 1)] + 0j) * dx / LENGTH
    said = reply.sum()
    print(f"  reply summed against the uniform swing {abs(said / strip(period) - 1):.1e}")
    for c in SPLITS:
        far = edges[:-1] >= c * d * (1 - 1e-12)
        half = edges[:-1] >= c * d / 2 * (1 - 1e-12)
        any_beat = (abs(reply[far].sum()) + np.abs(reply[far]).sum()) / abs(said)
        turned = np.where(far, 0, np.where(half, -1.0, 1.0)) @ reply / said
        print(f"  c {c:3}  worst inland beat {100 * any_beat:6.2f} %, by hand {100 * (1 + np.sqrt(2)) * np.exp(-c):6.2f}; near half with, far half against, none inland: rain's mean swing inside 0, so forecast 0, outflow {100 * abs(turned):6.2f} % of the uniform")
    print(f"  worst inland beat passes from c = ln(10 (1 + sqrt 2)) = {np.log(10 * (1 + np.sqrt(2))):.4f}, {np.log(10 * (1 + np.sqrt(2))) * d:.2f} m")


if __name__ == "__main__":
    ways = {"checks": checks, "pairs": pairs, "depth": depth_needed, "bigger": bigger, "worst": worst}
    for word in sys.argv[1:] or ways:
        ways[word]()
