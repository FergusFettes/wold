"""Does it matter where a thin tight band lies in a hill when total resistance is the same? Synthetic; see clay_band.yaml.

    uv run python experiments/groundwater/clay_band.py [checks|main|implied|sweep|amount|stores]     all of them without a word
"""

import sys

import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import brentq

from wold.physics import Hillslope

LENGTH, THICK, YIELD, K0 = 50.0, 2.0, 0.1, 5.0  # m, m, -, m/day: the hill of docs/hillslope.md
WIDTH, VOLUME = 5.0, 0.2  # m; m3 per m of stream
PLACES = {"stream": 0.0, "middle": 22.5, "divide": 45.0}  # lower edge of the band
CONTRASTS = (1, 10, 100)
CELLS = 800


def layers(start, width, contrast):
    """[(lower edge, upper edge, conductivity)] from stream to divide."""
    cut = [(0.0, start, K0), (start, start + width, K0 / contrast), (start + width, LENGTH, K0)]
    return [c for c in cut if c[1] > c[0]]


def harmonic(lay):
    return LENGTH / sum((b - a) / k for a, b, k in lay)


class Strip:
    """Finite volumes with the resistances of two half cells in series, solved by modes exactly in time."""

    def __init__(self, lay, n=CELLS):
        self.edges = np.linspace(0, LENGTH, n + 1)
        self.dx = np.diff(self.edges)
        mid = (self.edges[1:] + self.edges[:-1]) / 2
        for a, b, _ in lay:
            assert np.isclose(self.edges, a).any() and np.isclose(self.edges, b).any(), "a layer must end on a face"
        k = np.array([next(k for a, b, k in lay if a < x < b) for x in mid])
        half = self.dx / (2 * k * THICK)
        self.outlet, links = 1 / half[0], 1 / (half[:-1] + half[1:])
        self.cap = YIELD * self.dx
        self.root = np.sqrt(self.cap)
        diag = (np.r_[self.outlet, links] + np.r_[links, 0]) / self.cap
        self.rates, self.modes = eigh_tridiagonal(diag, -links / (self.root[:-1] * self.root[1:]))
        assert self.rates[0] > 0

    def begin(self, start):
        if start == "even":
            return np.full(self.dx.size, VOLUME / (YIELD * LENGTH))
        return Hillslope(LENGTH, K0, THICK, YIELD).pulse(self.edges, 42, 8, VOLUME)

    def head(self, h0, t):
        w = self.modes.T @ (h0 * self.root)
        return self.modes @ (np.exp(-self.rates * t) * w) / self.root

    def drained(self, h0, t):
        """The stream's flux summed over time, apart from the change in storage."""
        w = self.modes.T @ (h0 * self.root)
        return self.outlet / self.root[0] * np.sum(self.modes[0] * w * -np.expm1(-self.rates * t) / self.rates)

    def half_time(self, h0):
        total = h0 @ self.cap
        return brentq(lambda t: self.head(h0, t) @ self.cap - total / 2, 0, 5 / self.rates[0], xtol=1e-9)

    def mean_time(self, h0):
        """Storage summed over all time, over the storage at the start."""
        w = self.modes.T @ (h0 * self.root)
        return (self.modes.T @ self.root) @ (w / self.rates) / (h0 @ self.cap)


def climb(lay, x):
    """Mean days until water put at x leaves: the integral from 0 to x of S (L - s) / T(s) ds."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    for a, b, k in lay:
        top = np.clip(x, a, b)
        out += YIELD * ((LENGTH - a) ** 2 - (LENGTH - top) ** 2) / (2 * k * THICK)
    return out


def mean_even(lay):
    """The same averaged over the hill: S / L times the integral of (L - x)^2 / T(x) dx."""
    return YIELD / LENGTH * sum(((LENGTH - a) ** 3 - (LENGTH - b) ** 3) / (3 * k * THICK) for a, b, k in lay)


def slowest(lay):
    """Slowest rate of the continuum: carry head and flux through each layer from the stream, no flux at the divide."""

    def flux(rate):
        h, q = 0.0, 1.0
        for a, b, k in lay:
            trans = k * THICK
            m = np.sqrt(rate * YIELD / trans)
            c, s = np.cos(m * (b - a)), np.sin(m * (b - a))
            h, q = h * c + q * s / (trans * m), q * c - h * trans * m * s
        return q

    # 1 / mean_even bounds the rate from above by Rayleigh's quotient, 1 / climb(L) from below by the trace.
    return brentq(flux, 0.999 / climb(lay, LENGTH), 1.001 / mean_even(lay), xtol=1e-15, rtol=1e-13)


def numbers(lay, start, n=CELLS):
    s = Strip(lay, n)
    h0 = s.begin(start)
    return 1000 * s.drained(h0, 1.0), s.half_time(h0), s.rates[0], s.mean_time(h0)


def uniform(k):
    return [(0.0, LENGTH, k)]


def cases():
    for c in CONTRASTS:
        for name, at in PLACES.items():
            yield c, name, layers(at, WIDTH, c)


def checks():
    worst_mass, lowest, worst_same, worst_mean, worst_rate, worst_order = 0, 0, 0, 0, 0, []
    days = [0, 0.01, 0.1, 1, 10, 100, 1000]
    for c, name, lay in cases():
        s = Strip(lay)
        worst_rate = max(worst_rate, abs(s.rates[0] / slowest(lay) - 1))
        assert mean_even(lay) <= 1 / slowest(lay) <= climb(lay, LENGTH)
        worst_mean = max(worst_mean, abs(s.mean_time(s.begin("even")) / mean_even(lay) - 1))
        for start in ("even", "pulse"):
            h0 = s.begin(start)
            for t in days:
                h = s.head(h0, t)
                worst_mass = max(worst_mass, abs(h @ s.cap + s.drained(h0, t) - VOLUME))
                lowest = min(lowest, h.min())
            if c == 1:
                ref = Hillslope(LENGTH, K0, THICK, YIELD).drain(s.edges, h0, days)
                worst_same = max(worst_same, np.abs(ref.drained - [s.drained(h0, t) for t in days]).max())
            got = np.array([numbers(lay, start, n) for n in (100, 200, 400, 800)])
            step = np.abs(np.diff(got, axis=0))
            worst_order.append((c, name, start, step[-1] / got[-1], step[1] / step[2]))
    print(f"water made or lost, at most {worst_mass:.1e} of {VOLUME} m3/m; lowest head {lowest:.1e} m, unclipped")
    print(f"contrast 1 against Hillslope.drain: {worst_same:.1e} m3/m")
    print(f"mean time of an even start against the integral: {worst_mean:.1e}; slowest rate against the continuum: {worst_rate:.1e}")
    print("400 to 800 cells, relative change; then the ratio of the last two changes (4 is second order): first day, half time, slowest rate, mean time")
    for c, name, start, last, order in worst_order:
        print(f"  {c:4} {name:7} {start:6}", " ".join(f"{x:8.1e}" for x in last), " | ", " ".join(f"{x:5.2f}" for x in order))
    assert worst_mass < 1e-7 and lowest > -1e-12 and worst_same < 1e-10


def main():
    print("resolved, then the uniform hill of the same total resistance: first day litres/m, half time days, slowest rate per day, mean time days")
    for start in ("even", "pulse"):
        for c, name, lay in cases():
            a, b = numbers(lay, start), numbers(uniform(harmonic(lay)), start)
            print(f"  {start:6} {c:4} {name:7} K {harmonic(lay):5.3f} ", " ".join(f"{x:9.4g}" for x in a), " | ", " ".join(f"{x:9.4g}" for x in b))


def implied():
    print("the uniform conductivity that gives each number by itself, m/day: first day, half time, slowest rate, mean time")
    for start in ("even", "pulse"):
        for c, name, lay in cases():
            want = numbers(lay, start)
            ks = []
            for i, w in enumerate(want):
                if i == 0 and w < 1e-3:  # under a millilitre: too little to tell a conductivity by
                    ks.append(np.nan)
                    continue
                ks.append(np.exp(brentq(lambda lk, i=i, w=w: numbers(uniform(np.exp(lk)), start, 200)[i] / w - 1, np.log(0.02), np.log(12), xtol=1e-6)))
            print(f"  {start:6} {c:4} {name:7} harmonic {harmonic(lay):5.3f} ", " ".join(f"{k:7.3f}" for k in ks))


def sweep():
    print("a 5 m band moved up the hill, even start: lower edge m; contrast 10 then 100: first day, half time, 1/slowest rate, mean time")
    for at in (0, 1, 2, 5, 10, 15, 22.5, 30, 35, 40, 45):
        row = []
        for c in (10, 100):
            d, half, rate, mean = numbers(layers(at, WIDTH, c), "even")
            row.append(f"{d:7.3f} {half:7.2f} {1 / rate:7.2f} {mean:7.2f}")
        print(f"  {at:5}", " | ".join(row))


def amount():
    print("contrast 10, the band widened from its lower or upper side; then 1 m carrying the added resistance of 5 m at 100. Even start")
    for name in PLACES:
        for w, c in ((1, 10), (2.5, 10), (5, 10), (10, 10), (5, 100), (1, 496)):
            at = {"stream": 0.0, "middle": 25 - w / 2, "divide": 50 - w}[name]
            lay = layers(at, w, c)
            print(f"  {name:7} {w:4} m x{c:<4} harmonic {harmonic(lay):5.3f} ", " ".join(f"{x:9.4g}" for x in numbers(lay, "even", 1000)))


def stores(count, lay):
    """Equal blocks joined so that the mean time from an even start in any block is exact. Capacity and symmetric rate matrix."""
    s = Strip(lay)
    fine = climb(lay, s.edges[1:] - s.dx / 2).reshape(count, -1).mean(axis=1)
    cap = np.full(count, YIELD * LENGTH / count)
    above = np.cumsum(cap[::-1])[::-1]
    link = above / np.diff(np.r_[0, fine])
    m = np.diag((link + np.r_[link[1:], 0]) / cap)
    for i in range(1, count):
        m[i, i - 1] = m[i - 1, i] = -link[i] / np.sqrt(cap[i] * cap[i - 1])
    return cap, eigh(m)


def lumped(count, lay, s, h0):
    cap, (rates, modes) = stores(count, lay)
    root = np.sqrt(cap)

    def left(water, t):
        return root @ (modes @ (np.exp(-rates * t) * (modes.T @ (water / root))))

    def blocks(h):
        return (h * s.cap).reshape(count, -1).sum(axis=1)

    w0 = blocks(h0)
    half = brentq(lambda t: left(w0, t) - VOLUME / 2, 0, 20 / rates[0])
    w10 = blocks(s.head(h0, 10.0))
    return 1000 * (VOLUME - left(w0, 1.0)), half, rates[0], 1000 * (w10.sum() - left(w10, 1.0))


def report_stores():
    print("ratio to the resolved strip: first day, half time, slowest rate, day 10 to 11 told from the water in each part on day 10 (for a K, all of it in the slowest shape)")
    for start in ("even", "pulse"):
        for c, name, lay in cases():
            s = Strip(lay)
            h0 = s.begin(start)
            true = np.array([1000 * s.drained(h0, 1.0), s.half_time(h0), s.rates[0], 1000 * (s.drained(h0, 11.0) - s.drained(h0, 10.0))])
            print(f"  {start:6} {c:4} {name:7} resolved", " ".join(f"{x:9.4g}" for x in true))
            for label, k in (("harmonic K", harmonic(lay)), ("weighted K", YIELD * LENGTH**2 / (3 * THICK * mean_even(lay)))):
                u = Strip(uniform(k))
                ten = s.head(h0, 10.0)
                got = np.array([1000 * u.drained(h0, 1.0), u.half_time(h0), u.rates[0], 1000 * (ten @ s.cap) * -np.expm1(-u.rates[0])])
                print(f"      {label:11}", " ".join(f"{x:7.3f}" for x in got / true))
            for count in (1, 2, 4, 8):
                print(f"      {count} stores   ", " ".join(f"{x:7.3f}" for x in np.array(lumped(count, lay, s, h0)) / true))


if __name__ == "__main__":
    ways = {"checks": checks, "main": main, "implied": implied, "sweep": sweep, "amount": amount, "stores": report_stores}
    for word in sys.argv[1:] or ways:
        ways[word]()
