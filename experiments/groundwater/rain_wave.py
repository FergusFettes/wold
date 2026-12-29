"""Rain that travels up or down the hill, read by one gauge weighted as e^(-x/d): does the direction show at the stream? Synthetic; see rain_wave.yaml.

    uv run python experiments/groundwater/rain_wave.py [checks|pairs|short|speed|moment]     all of them without a word

Every place has the same mean rain, swinging from nought to twice it as cos(w t -+ k x): - goes inland, + to the stream. q = k d, d = sqrt(2 D / w).
Swings are complex and told over the uniform hill's, so uniform rain gives 1 at the stream and 1 in the gauge.
"""

import sys

import numpy as np
from rain_beat import LENGTH, SY, strip
from rain_reach import depth, grid, resolved
from scipy.optimize import brentq, minimize, minimize_scalar

PERIOD = 30.0  # days
WAVES = (0.25, 0.5, 1.0, 2.0, 4.0)  # q
WAY = {"inland": 1, "streamward": -1}
MARK = 0.10
GRIDS = (20, 40, 80)  # cells to a depth d


def stream(z):
    """Outflow for a wave, z = i q inland and - i q streamward, on an endless hill: (1 + i) times the integral of e^-(1 + i + z) u."""
    return (1 + 1j) / (1 + 1j + z)


def gauge(z):
    """Rain weighted by e^-u."""
    return 1 / (1 + z)


def moment(z):
    """Rain weighted by u e^-u."""
    return 1 / (1 + z) ** 2


# Prices of gauge and moment that are right for uniform rain and for the first bend away from it.
SLOW_WAVE = (1.5 + 0.5j, -0.5 - 0.5j)


def over(edges, a):
    """Integral of e^(-a u) over each cell, u in depths d."""
    return -np.diff(np.exp(-a * edges)) / a


def run(q, way, n, period=PERIOD):
    """The strip, cell by cell: outflow, gauge and moment over uniform rain's, and the state."""
    e, d = grid(period, n), depth(period)
    u, z = e / d, 1j * q * way
    dx = np.diff(e)
    rain = over(u, z) / np.diff(u) if q else np.ones(dx.size)
    mean, swing, out, _ = resolved(e, rain, period)
    weigh = lambda a: ((u[:-1] + 1 / a) * np.exp(-a * u[:-1]) - (u[1:] + 1 / a) * np.exp(-a * u[1:])).sum() / a  # noqa: E731, integral of u e^(-a u)
    return swing[0] * out / LENGTH / strip(period), over(u, 1 + z).sum(), weigh(1 + z), (mean, swing, out, dx, rain)


def checks():
    print("cells to a depth; outflow off the endless hill's, over the uniform swing; gauges off; traces of a pair apart once shifted; lowest rain, head and flow over their means; a cycle's rain less outflow; rain, outflow and storage at 1,000 moments; change from the last grid")
    was = None
    for n in GRIDS:
        got, off, read, apart, cycle, now = [], 0.0, 0.0, 0.0, 0.0, 0.0
        low = np.full(3, np.inf)
        t = np.arange(1000) / 1000 * PERIOD
        w = 2 * np.pi / PERIOD
        for q in (0.0, *WAVES):
            traces = []
            for way in WAY.values():
                h, g, m, (mean, swing, out, dx, rain) = run(q, way, n)
                shift = np.conj(g) / abs(g)  # the starting phase that puts the gauge's peak at nought
                turn = np.exp(1j * w * t) * shift
                z = 1j * q * way
                got.append(h)
                off, read = max(off, abs(h - stream(z))), max(read, abs(g - gauge(z)), abs(m - moment(z)))
                traces.append((g * turn).real)
                flow = mean[0] * out / LENGTH + (h * strip(PERIOD) * turn).real
                low = np.minimum(low, [1 - np.abs(rain).max(), ((mean - np.abs(swing)) / mean).min(), flow.min()])
                cycle = max(cycle, abs(flow.mean() - 1))
                falls, gains = (1 + (dx @ rain / LENGTH * turn).real), (1j * w * SY * (dx @ swing) / LENGTH * turn).real
                now = max(now, np.abs(falls - flow - gains).max())
            apart = max(apart, np.abs(traces[0] - traces[1]).max())
        got = np.array(got)
        change = "" if was is None else f"{np.abs(got - was).max():.1e}"
        print(f"  {n:3} {off:.1e}  {read:.1e}  {apart:.1e}  {low[0]:.1e} {low[1]:.5f} {low[2]:.5f}  {cycle:.1e} {now:.1e}  {change}")
        assert low.min() >= -1e-12 and cycle < 1e-7 and now < 1e-7
        was = got


def pairs():
    d, w = depth(PERIOD), 2 * np.pi / PERIOD
    print(f"{PERIOD:.0f} days, d {d:.4f} m, uniform swing {100 * abs(strip(PERIOD)):.4f} % of the rain's. q, wavelength m, speed m/day; the gauge's swing, which is the forecast for both")
    print("  each way: outflow's size and its lag behind the forecast, days; error % of the uniform swing, by hand q / (|1 + i(1 +- q)| sqrt(1 + q^2)); error % of its own swing. Then half the gap of the pair, the least error of any rule on this gauge")
    for q in WAVES:
        print(f"  {q:4}  {2 * np.pi * d / q:7.2f} {w * d / q:6.3f}   {1 / np.hypot(1, q):.4f}")
        put = []
        for name, way in WAY.items():
            h, g, _, _ = run(q, way, GRIDS[-1])
            h, said = h * np.conj(g) / abs(g), abs(g)
            put.append(h)
            hand = q / (np.hypot(1, 1 + way * q) * np.hypot(1, q))
            print(f"      {name:10} {abs(h):.4f} {-np.angle(h) / w:+.3f}   {100 * abs(h - said):6.2f} {100 * hand:6.2f}   {100 * abs(h - said) / abs(h):6.2f}")
        print(f"      half the gap {50 * abs(put[0] - put[1]):6.2f}")


def short():
    d, w = depth(PERIOD), 2 * np.pi / PERIOD
    error = lambda q, way: q / (np.hypot(1, 1 + way * q) * np.hypot(1, q)) - MARK  # noqa: E731
    print("the gauge alone passes for waves longer than, and again for ripples shorter than: q, wavelength in d and m, speed m/day")
    for name, way in WAY.items():
        for a, b in ((1e-6, 0.8), (1.5, 100)):
            q = brentq(error, a, b, args=(way,))
            print(f"  {name:10} q {q:.4f}  {2 * np.pi / q:7.2f} d  {2 * np.pi * d / q:7.2f} m  {w * d / q:.3f} m a day")
    for period in (90.0, 365.0):
        q = brentq(error, 1e-6, 0.8, args=(-1,))
        h, g, _, _ = run(q, -1, GRIDS[-1], period)
        print(f"  {period:.0f} days, streamward at that q: error {100 * abs(h - g):.3f} %, wavelength {2 * np.pi * depth(period) / q:.1f} m, speed {2 * np.pi / period * depth(period) / q:.3f} m a day")
    print("  a storm of 1 km a day at 30 days has q", f"{w * d / 1000:.1e} and errs by {100 * (error(w * d / 1000, -1) + MARK):.3f} %")


def speed():
    d, w = depth(PERIOD), 2 * np.pi / PERIOD
    top = minimize_scalar(lambda q: -abs(stream(-1j * q)), bounds=(0.01, 5), method="bounded", options={"xatol": 1e-10})
    print(f"largest outflow for a streamward wave at q = {top.x:.6f}: {-top.fun:.6f} of the uniform, sqrt 2 = {np.sqrt(2):.6f}; resolved {abs(run(1.0, -1, GRIDS[-1])[0]):.6f}")
    print(f"  its speed w d = sqrt(2 D w): {w * d:.4f} m a day at 30 days; " + ", ".join(f"{2 * np.pi / p * depth(p):.4f} at {p:.0f}" for p in (90.0, 365.0)))
    print(f"  swing over the uniform's from q = 0 to {brentq(lambda q: abs(stream(-1j * q)) - 1, 1.5, 3):.4f}; inland waves always under it")
    # No rain between nought and twice its mean can do more: each place then comes at full size and in step.
    e, dep = grid(PERIOD, GRIDS[-1]), depth(PERIOD)
    print(f"  bound for any rain, the kernel's size summed over the uniform's: {over(e / dep, 1.0).sum() / abs(1 / (1 + 1j)):.6f}")


def worst(price, waves):
    """Largest error over the waves, both ways, for prices of gauge and moment."""
    z = np.concatenate([1j * np.asarray(waves), -1j * np.asarray(waves)])
    return np.abs(price[0] * gauge(z) + price[1] * moment(z) - stream(z)).max()


def fit(waves, free):
    """Prices with the least largest error, uniform rain kept exact unless `free`."""

    def price(v):
        a = v[0] + 1j * v[1]
        return a, (v[2] + 1j * v[3]) if free else 1 - a

    best = None
    for start in ([1.5, 0.5, -0.5, -0.5], [1.0, 0.0, 0.0, 0.0], [0.5, 1.0, 0.5, -1.0]):
        v = np.array(start if free else start[:2])
        for _ in range(6):
            got = minimize(lambda v: worst(price(v), waves), v, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000})
            v = got.x
        best = got if best is None or got.fun < best.fun else best
    return price(best.x), best.fun


def rescue():
    print("gauge and moment, prices right for uniform rain and slow waves, (3 + i) / 2 and -(1 + i) / 2: error %, inland then streamward, resolved and by hand q^2 / (sqrt 2 |1 + i(1 +- q)| (1 + q^2))")
    a, b = SLOW_WAVE
    for q in WAVES:
        row = []
        for way in WAY.values():
            h, g, m, _ = run(q, way, GRIDS[-1])
            row.append(f"{100 * abs(a * g + b * m - h):6.2f} {100 * q**2 / (np.sqrt(2) * np.hypot(1, 1 + way * q) * (1 + q * q)):6.2f}")
        print(f"  {q:4}  ", "  ".join(row))
    d = depth(PERIOD)
    for name, way in WAY.items():
        f = lambda q, way=way: q**2 / (np.sqrt(2) * np.hypot(1, 1 + way * q) * (1 + q * q)) - MARK  # noqa: E731
        q = brentq(f, 1e-3, 1.0)
        print(f"  {name:10} passes to q {q:.4f}, wavelength {2 * np.pi / q:.2f} d, {2 * np.pi * d / q:.1f} m")
    print("prices chosen for the least worst error: waves; the gauge alone at any price; with the moment, uniform kept exact; with the moment, free; error % by wave of the last but one, inland then streamward")
    every = np.linspace(0, 4, 161)
    for name, waves in (("the five", WAVES), ("every q to 4", every)):
        z = np.concatenate([1j * np.asarray(waves), -1j * np.asarray(waves)])
        one = min(minimize(lambda v, z=z: np.abs((v[0] + 1j * v[1]) * gauge(z) - stream(z)).max(), v, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11}).fun for v in ([1, 0], [0.7, 0.3], [1, -0.5]))
        kept, free = fit(waves, False), fit(waves, True)
        print(f"  {name:12} {100 * one:6.2f} {100 * kept[1]:6.2f} {100 * free[1]:6.2f}   prices {kept[0][0]:.4f} {kept[0][1]:.4f}")
        if waves is WAVES:
            print("     ", "; ".join(f"{q} " + " ".join(f"{100 * abs(kept[0][0] * gauge(1j * s * q) + kept[0][1] * moment(1j * s * q) - stream(1j * s * q)):.2f}" for s in (1, -1)) for q in WAVES))
    reach = brentq(lambda q: fit(np.linspace(0, q, 41), False)[1] - MARK, 0.3, 2.0, xtol=1e-3)
    print(f"  with prices chosen for it, uniform kept exact, the two pass for every wave from the longest to q {reach:.3f}, wavelength {2 * np.pi / reach:.2f} d, {2 * np.pi * d / reach:.1f} m")


if __name__ == "__main__":
    ways = {"checks": checks, "pairs": pairs, "short": short, "speed": speed, "moment": rescue}
    for word in sys.argv[1:] or ways:
        ways[word]()
