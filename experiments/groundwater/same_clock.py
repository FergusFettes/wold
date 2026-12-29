"""Two starts with the same water and the same mean time to leave: do they drain alike tomorrow? Synthetic; see same_clock.yaml.

    uv run python experiments/groundwater/same_clock.py [checks|pairs|bounds|later]     all of them without a word
"""

import sys

import numpy as np
from clay_band import K0, LENGTH, THICK, VOLUME, YIELD, Strip, climb, layers, uniform
from scipy.special import erfc

HALF = 2.0  # m, half width of every pulse
SINGLES, NEAR, FAR = (10.0, 20.0, 35.0), 5.0, 45.0  # m from the stream
DAYS = (1.0, 5.0, 10.0)
HILLS = {"uniform": uniform(K0), "band x100": layers(22.5, 5.0, 100)}
GRIDS = (400, 800, 1600)
D = K0 * THICK / YIELD  # m2/day


def pulse(edges, centre):
    """Share of the water in each cell, a raised cosine."""
    u = np.clip((edges - centre) / HALF, -1, 1)
    return np.diff(u + np.sin(np.pi * u) / np.pi) / 2


def pulse_clock(lay, centre):
    """a(x) averaged over the pulse. No layer ends inside one, so a is a parabola there and the pulse's variance is enough."""
    (k,) = [k for a, b, k in lay if a <= centre - HALF and centre + HALF <= b]
    return climb(lay, centre) - YIELD / (2 * k * THICK) * HALF**2 * (1 / 3 - 2 / np.pi**2)


def near_share(lay, centre):
    near, far, one = (pulse_clock(lay, c) for c in (NEAR, FAR, centre))
    return (far - one) / (far - near)


class Hill(Strip):
    def left(self, share, t):
        """Water in each cell after t days, as a share of the start."""
        return self.root * (self.modes @ (np.exp(-self.rates * t) * (self.modes.T @ (share / self.root))))

    def out(self, share, t):
        w = self.modes.T @ (share / self.root)
        return self.outlet / self.root[0] * np.sum(self.modes[0] * w * -np.expm1(-self.rates * t) / self.rates)

    def clocks(self):
        """The solver's own mean days to leave, from each cell."""
        return self.modes @ ((self.modes.T @ self.root) / self.rates) / self.root

    def reach(self, t):
        """Share of water put in each cell that has left after t days."""
        return self.modes @ ((self.modes.T @ self.root) * -np.expm1(-self.rates * t)) / self.root


def matched(hill, lay, centre):
    w = near_share(lay, centre)
    return w, pulse(hill.edges, centre), w * pulse(hill.edges, NEAR) + (1 - w) * pulse(hill.edges, FAR)


def checks():
    mass = low = clock = rematch = 0.0
    seen = {}
    for name, lay in HILLS.items():
        for n in GRIDS:
            h = Hill(lay, n)
            a = h.clocks()
            for c in SINGLES:
                w, one, two = matched(h, lay, c)
                clock = max(clock, abs(one @ a / (two @ a) - 1), abs(one @ a / pulse_clock(lay, c) - 1))
                p5, p45, pc = (pulse(h.edges, x) @ a for x in (NEAR, FAR, c))
                w_grid = (p45 - pc) / (p45 - p5)
                rematch = max(rematch, abs(w_grid - w))
                again = w_grid * pulse(h.edges, NEAR) + (1 - w_grid) * pulse(h.edges, FAR)
                for share in (one, two, again):
                    for t in (0, 0.01, 0.1, *DAYS, 100, 1000):
                        left = h.left(share, t)
                        mass, low = max(mass, abs(left.sum() + h.out(share, t) - 1)), min(low, left.min())
                seen[name, c, n] = np.array([h.out(s, t) for s in (one, again) for t in DAYS])
    print(f"water made or lost, at most {mass:.1e} of the start; lowest cell {low:.1e} of the start, unclipped")
    print(f"clocks of a pair apart, or off the exact a(x), by at most {clock:.1e}; weight rematched on a grid moves by at most {rematch:.1e}")
    first = max(np.abs(seen[k, c, 800] - seen[k, c, 400]).max() for k in HILLS for c in SINGLES)
    last = max(np.abs(seen[k, c, 1600] - seen[k, c, 800]).max() for k in HILLS for c in SINGLES)
    rel = max(np.abs(seen[k, c, 1600] / seen[k, c, 800] - 1).max() for k in HILLS for c in SINGLES)
    print(f"rematched, share drained moves by {first:.1e} from 400 to 800 cells, {last:.1e} from 800 to 1600; at most {rel:.1e} of itself")
    assert mass < 1e-7 and low > -1e-12 and clock < 1e-4

    h = Hill(HILLS["uniform"], 1600)
    print("a point of water on the uniform hill, share drained: metres, days, solver, erfc without a divide, with the divide's images")
    for x in (5, 10, 20, 35, 45):
        i = np.searchsorted(h.edges, x)  # the point sits on a face, so the two cells beside it are averaged
        for t in (0.1, 1, 5, 10):
            got, s = h.reach(t)[i - 1 : i + 1].mean(), np.sqrt(4 * D * t)
            walls = sum((-1) ** m * (erfc((2 * m * LENGTH + x) / s) + erfc((2 * (m + 1) * LENGTH - x) / s)) for m in range(20))
            print(f"  {x:3} {t:5}  {got:.5f} {erfc(x / s):.5f} {walls:.5f}")


def pairs():
    print("share of the start drained by day 1, 5, 10; the pair's gap in shares; best possible error of any one guess for both")
    print("then the near pulse: its share of the water, of what the pair drained, and what each pulse adds to the gap")
    for name, lay in HILLS.items():
        h = Hill(lay, 1600)
        for c in SINGLES:
            w, one, two = matched(h, lay, c)
            clock = pulse_clock(lay, c)
            print(f"  {name:9} {c:3.0f} m against {NEAR:.0f} and {FAR:.0f}: clock {clock:.2f} d, near share {w:.4f}")
            for t in DAYS:
                a, b = h.out(one, t), h.out(two, t)
                near = w * h.out(pulse(h.edges, NEAR), t)
                # Each pulse is set against the same amount of water lying at the single pulse.
                extra = near - w * a
                print(
                    f"    day {t:4.0f}  one {a:.4f} ({1000 * VOLUME * a:6.2f} l/m)  two {b:.4f} ({1000 * VOLUME * b:6.2f})  gap {b - a:+.4f}  two/one {b / a:7.3f}"
                    f"  best error {abs(b - a) / (a + b):6.1%} | near drains {near / b:6.1%}, gap from near {extra:+.4f}, from far {b - a - extra:+.4f}; one store says {-np.expm1(-t / clock):.4f}"
                )


def hull(x, y, sign):
    """Lowest (sign 1) or highest (-1) value of a mixture of points whose mean x is given: corners of the hull."""
    keep = []
    for p in zip(x, sign * y, strict=True):
        while len(keep) > 1 and (keep[-1][0] - keep[-2][0]) * (p[1] - keep[-2][1]) <= (keep[-1][1] - keep[-2][1]) * (p[0] - keep[-2][0]):
            keep.pop()
        keep.append(p)
    return np.array(keep) * (1, sign)


def bounds():
    print("over every way of laying the same water with the same clock: least and most drained, share of the start")
    for name, lay in HILLS.items():
        h = Hill(lay, 1600)
        a = np.r_[0, climb(lay, (h.edges[1:] + h.edges[:-1]) / 2)]
        for t in DAYS:
            p = np.r_[1, h.reach(t)]
            row = []
            for c in SINGLES:
                clock = pulse_clock(lay, c)
                lo, hi = (np.interp(clock, *hull(a, p, s).T) for s in (1, -1))
                row.append(f"{c:.0f} m, {clock:.1f} d: {lo:.4f} to {hi:.4f}")
            print(f"  {name:9} day {t:3.0f}  ", " | ".join(row))


def later():
    print("each start left to drain, then read again: water left, its clock, share of it leaving next day; one store 1 - exp(-1 / clock); gap of the pair")
    for name, lay in HILLS.items():
        h = Hill(lay, 800)
        a = h.clocks()
        for c in SINGLES:
            _, one, two = matched(h, lay, c)
            for t in (0, 1, 2, 5, 10, 20):
                row, rate = [], []
                for share in (one, two):
                    left = h.left(share, t)
                    m = left.sum()
                    rate.append(h.out(left, 1.0) / m)
                    row.append(f"{m:.3f} {left @ a / m:7.2f} {rate[-1]:.4f} ({-np.expm1(-m / (left @ a)):.4f})")
                print(f"  {name:9} {c:3.0f} m day {t:2}  ", " | ".join(row), f" two/one {rate[1] / rate[0]:.3f}")
        print(f"    slowest shape: clock {a @ (h.modes[:, 0] * h.root) / (h.modes[:, 0] @ h.root):.2f} d, next day {-np.expm1(-h.rates[0]):.4f}")


if __name__ == "__main__":
    ways = {"checks": checks, "pairs": pairs, "bounds": bounds, "later": later}
    for word in sys.argv[1:] or ways:
        ways[word]()
