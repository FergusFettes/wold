"""Does the engine's side-flow use the same length of hill as wold.physics.Hillslope? Issue 63, synthetic strips; see mound_length.yaml.

    uv run python experiments/groundwater/mound_length.py [flat|channel|slope|law|step|peat|pair]     all of them without a word

"now" is the engine as it is. "strip" is the mound taken over 2 x to_channel and the slope term left alone. No code is changed for it:
twice the distance and twice the slope give the engine just that, since the slope enters only as slope / (2 x distance).
"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.sparse import diags
from scipy.special import jn_zeros

from wold.engine import Engine, Places
from wold.engine.core import STEPS, _full, _look, _shed, _under
from wold.engine.params import DAYS, SQUARE_M, VALUE
from wold.habitat import fifths
from wold.history import peat
from wold.history.start import LINES_ACROSS, to_channel
from wold.physics import Hillslope

LENGTHS, TEXTURES, DEEP = (50.0, 100.0, 300.0, 600.0, 1200.0), ("sandy_loam", "loam", "clay"), 0.5  # stream to divide, m; -; m
GRIDS = (200, 400, 800)
LEVELS = (["simple"], ["simple"], ["off"])


def soil(texture):
    """Conductivity m/day and yield, as the engine reads them."""
    k, sy = _look(np.array([[texture]]), (2, 3))[0, 0]
    return k / 1000, float(sy)


def strips(lengths, texture="loam", slope=0.0, deep=DEEP, **how):
    """Flat uniform strips whose ground lies half their length from the stream on average."""
    n = len(lengths)
    one = np.ones((n, 1))
    return Places([str(i) for i in range(n)], ["lower_slope"], one, deep * one, 5 * one, 0 * one, np.full((n, 1), texture), to_channel=np.asarray(lengths, float) / 2, slope=slope * one, **how)


def as_strip(p):
    return replace(p, to_channel=2 * p.to_channel, slope=2 * p.slope)


def days(p):
    return Engine(p, *LEVELS, cover="grass")._seep[:, 0]


def floors(n):
    on = np.ones((n, 1))
    return {"tight": {"tight": on > 0}, "perch": {"perch": DEEP * on, "perch_leak": 0.2 * on}}


def flat():
    print("days to fall by e on flat ground, 0.5 m deep: texture, length m; Hillslope over the length; engine now and strip, over it; the same with a leaking layer")
    for texture in TEXTURES:
        k, sy = soil(texture)
        true = np.array([1 / Hillslope(x, k, DEEP, sy).late_rate for x in LENGTHS])
        got = [days(f(strips(LENGTHS, texture, **how))) / true for how in floors(len(LENGTHS)).values() for f in (lambda p: p, as_strip)]
        for i, x in enumerate(LENGTHS):
            print(f"  {texture:10} {x:5.0f} {true[i]:12.1f}  " + " ".join(f"{g[i]:.12f}" for g in got))
    k, sy = soil("loam")
    hill = Hillslope(300, k, DEEP, sy)
    for n in GRIDS:
        edges = np.linspace(0, 300, n + 1)
        r = hill.drain(edges, np.full(n, 0.1), 2 / hill.late_rate + np.array([0, 1000.0]))
        print(f"  loam 300 m resolved on {n} cells: {1000 / np.log(r.stored[0] / r.stored[1]):.2f} days for {1 / hill.late_rate:.2f}")
    p = strips([300.0], tight=np.ones((1, 1), bool))
    for name, q in (("now", p), ("strip", as_strip(p))):
        e = Engine(q, *LEVELS, cover="grass")
        e.state["held"][:] = was = 20.0
        put = e.residual().copy()  # the water just put in
        for _ in range(10):
            e.year({"tas": np.full((1, 1, 12), 8.0), "pr": np.zeros((1, 1, 12)), "pet": np.zeros((1, 1, 12))})
        left = e.state["held"].item() / was
        print(f"  ten dry years through Engine.year, {name}: {left:.6f} left, {-120 * DAYS / np.log(left):.1f} days; water lost {np.abs(e.residual() - put).max():.0e} mm")
    print("  loose bog peat, 2 m, water 0.05 to 0.3 m down: mound flow over what Hillslope gives for its transmissivity, now and strip")
    sy, base = VALUE["bog_yield"], 2.0
    for z in (0.05, 0.1, 0.3):
        trans = 10 ** (VALUE["loose_flow"] - VALUE["loose_fade"] * z)
        full = _full(base, sy, 150.0)
        lo, hi = 0.0, full
        for _ in range(80):
            held = (lo + hi) / 2
            lo, hi = (held, hi) if _under((full - held) / 1000, base, sy) > z else (lo, held)
        want = Hillslope(300, trans / base, base, 1.0).late_rate * (base - z) * 1000
        print(f"    {z:4}", " ".join(f"{_shed(held, 1e-6, base, sy, far, 0.0) / 1e-6 / want:.5f}" for far in (150.0, 300.0)))
    e = Engine(replace(strips([300.0], deep=1.0), habitats=["floodplain"], plain_m=np.array([600.0])), *LEVELS, cover="grass")
    k, sy = soil("loam")
    print(f"  floodplain 600 m wide, half on each side: engine over Hillslope(300) {e._seep[0, 0] * Hillslope(300, k, 1.0, sy).late_rate:.12f}")


def channel():
    print("start.to_channel on made-up parallel rivers: stream to divide m; mean way over it")
    at = np.stack(np.meshgrid(np.arange(100, 146), np.arange(100, 146), indexing="ij"), -1).reshape(-1, 2)
    for wide in (550, 650, 1150, 1350, 2350):
        r, c = np.meshgrid(np.arange(1900, 3000), np.arange(0, 3200 * 50 // wide) * (wide // 50), indexing="ij")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lines.npz"
            np.savez(path, cell=(r * LINES_ACROSS + c).ravel())
            way = to_channel(path, at)
        print(f"  {wide / 2:6.0f} {way.mean() / (wide / 2):.4f}")
    print("other shapes with the stream all round: slow rate x mean way^2 / (T / S); strip taken over 2 x way gives", f"{np.pi**2 / 16:.4f}, now {np.pi**2 / 4:.4f}")
    j = jn_zeros(0, 1)[0]
    print(f"  strip {(np.pi / 2) ** 2 / 4:.4f}  round island {j**2 / 9:.4f}  square island {2 * np.pi**2 / 36:.4f}")
    res, half = 5.0, 300.0
    x = (np.arange(960) + 0.5) * res
    way = np.abs((x + half) % (2 * half) - half)
    z = np.broadcast_to(0.02 * way, (120, 960)).copy()
    parts = fifths(z, np.ones(z.shape), np.broadcast_to(way < res, z.shape), res, 120)
    m = parts["part_to_hollow"].mean((0, 1))
    k, sy = soil("loam")
    rate = 1 / days(as_strip(strips(2 * m, tight=np.ones((5, 1), bool)))), 1 / days(strips(2 * m, tight=np.ones((5, 1), bool)))
    true = Hillslope(half, k, DEEP, sy).late_rate
    print("fifths of a 300 m slope, slowest first: mean way over the length", " ".join(f"{v / half:.3f}" for v in m))
    print("  each fifth's flat mound rate over the whole strip's slow rate: now", " ".join(f"{v / true:.2f}" for v in rate[1]), "; strip", " ".join(f"{v / true:.2f}" for v in rate[0]))


def tilted(length, slope, texture, n):
    """Slow rate, and the mean stay of even rain, on a floor that falls to the stream: S h_t = K (b h_x + s h)_x, h nought at the stream."""
    k, sy = soil(texture)
    dx = length / n
    a, v = k * DEEP / sy / dx**2, k * slope / sy / (2 * dx)
    assert v < a
    diag = np.full(n, -2 * a)
    diag[0], diag[-1] = -(3 * a) + v, -a - v
    up, down = np.full(n - 1, a + v), np.full(n - 1, a - v)  # what comes from the cell above, and from the one below
    slow = -eigh_tridiagonal(diag, np.sqrt(up * down), select="i", select_range=(n - 1, n - 1))[0][0]
    held = solve_banded((1, 1), np.array([np.r_[0, up], diag, np.r_[down, 0]]), -np.ones(n))
    return slow, held.mean()


def slope():
    print("sloping floor, 0.5 m of soil: texture, length, slope; grids' change; then rates over the resolved slow rate: now, strip; and over 1 / mean stay of even rain: now, strip, strip with the slope over the mean way")
    for texture in ("loam", "sandy_loam"):
        k, sy = soil(texture)
        for length in (100.0, 300.0, 600.0):
            for s in (0.0, 0.001, 0.003, 0.01, 0.05, 0.2):
                if texture != "loam" and length != 300:
                    continue
                runs = [tilted(length, s, texture, n) for n in (400, 800, 1600)]
                slow, stay = runs[-1]
                p = strips([length], texture, s, tight=np.ones((1, 1), bool))
                now, strip = (1 / days(q)[0] for q in (p, as_strip(p)))
                other = strip + k * s / (sy * length)
                change = max(abs(runs[2][i] / runs[1][i] - 1) for i in (0, 1))
                print(f"  {texture:10} {length:4.0f} {s:6}  {change:.0e}   {now / slow:6.3f} {strip / slow:6.3f}   {now * stay:6.3f} {strip * stay:6.3f} {other * stay:6.3f}   mound's part of the rate now {1 - (k * s / (sy * length)) / now:.2f}")


def law():
    """The mound lying on its floor: S h_t = K (h h_x)_x, from full. Time in S L^2 / (K b)."""
    print("flat mound whose flow thins as it falls, from full, against the linear strip and the engine: time to half and to a tenth, in S L^2 / (K b)")
    for n in GRIDS:
        dx = 1 / n

        def move(t, h, dx=dx):
            q = np.r_[h[0] ** 2 / dx, (h[1:] ** 2 - h[:-1] ** 2) / (2 * dx), 0]
            return np.diff(q) / dx

        out = solve_ivp(move, (0, 30), np.ones(n), method="BDF", rtol=1e-7, atol=1e-10, dense_output=True, jac_sparsity=diags([1.0, 1.0, 1.0], [-1, 0, 1], (n, n)))
        t = np.geomspace(1e-3, 30, 4000)
        m = out.sol(t).mean(0)
        print(f"  {n:4} cells: thinning {np.interp(-0.5, -m, t):.4f} {np.interp(-0.1, -m, t):.4f}")
    hill = Hillslope(1, 1, 1, 1)
    edges = np.linspace(0, 1, 801)
    t = np.geomspace(1e-4, 4, 6000)
    m = hill.drain(edges, np.ones(800), t).stored
    print(f"  linear strip {np.interp(-0.5, -m, t):.4f} {np.interp(-0.1, -m, t):.4f}; engine strip {np.log(2) * 4 / np.pi**2:.4f} {np.log(10) * 4 / np.pi**2:.4f}; now {np.log(2) / np.pi**2:.4f} {np.log(10) / np.pi**2:.4f}")
    print("under steady rain that just fills the divide, mean water as a share of full: thinning", f"{np.pi / 4:.3f}; linear {1 / 3:.3f}; engine strip {4 / np.pi**2:.3f}; now {1 / np.pi**2:.3f}")


def step():
    print("even rain, share gone sideways after one engine step: length m, days; resolved, engine now, strip. Loam and sandy loam, flat")
    for texture in ("loam", "sandy_loam"):
        k, sy = soil(texture)
        for length in (100.0, 300.0):
            hill = Hillslope(length, k, DEEP, sy)
            edges = length * np.linspace(0, 1, 1601) ** 2  # fine by the stream
            for d in (DAYS / 20, DAYS / STEPS["simple"], DAYS, 12 * DAYS):
                r = hill.drain(edges, np.ones(1600), [d])
                print(f"  {texture:10} {length:4.0f} {d:7.2f}  {r.drained[0] / (sy * length):.5f} {-np.expm1(-4 * hill.late_rate * d):.5f} {-np.expm1(-hill.late_rate * d):.5f}")


def grown(rain, slope, length, conv, every=100, years=10):
    p = strips(length, "loam", 0.0, peat.SOIL_M, tight=np.ones((len(length), 1), bool), bog=np.zeros(len(length), bool))
    p = replace(p, slope=np.asarray(slope, float)[:, None])
    p = as_strip(p) if conv == "strip" else p
    m = np.cos(2 * np.pi * (np.arange(12) - 6.5) / 12)
    n = len(length)
    k = {"tas": np.broadcast_to(8 + 6 * m, (n, 12)), "pet": np.broadcast_to(500 / 12 * (1 + 0.9 * m), (n, 12)), "pr": np.asarray(rain, float)[:, None] / 12 * np.ones(12)}
    out, lost = peat.bogs(p, lambda age: k, every=every, years=years)
    assert lost < 1e-6
    return out[-1, 0]


def grow():
    cases = [(r, s, x) for r in (800, 1140, 1600) for s in (0.0, 0.01, 0.05) for x in (100.0, 300.0, 1000.0)]
    rain, tan, length = zip(*cases, strict=True)
    now, strip = (grown(rain, tan, length, c) for c in ("now", "strip"))
    print(f"peat after {peat.START} years through history.peat.bogs, m: rain mm, slope, length m; now, strip, difference. Evaporation 500 mm, 8 degrees, tight loam, years drawn with seed 0")
    for (r, s, x), a, b in zip(cases, now, strip, strict=True):
        print(f"  {r:5} {s:5} {x:5.0f}  {a:.3f} {b:.3f} {b - a:+.3f}")


def pair():
    """The paired test proposed, run on both ways."""
    far, tan = np.array([50.0, 150.0, 600.0]), 0.05
    k, sy = soil("loam")
    want = np.array([Hillslope(2 * x, k, DEEP, sy).late_rate for x in far])
    print("the paired test: flat rate over Hillslope(2 x to_channel); what a slope of 0.05 adds, over K s / (S 2 x to_channel); floodplain's days changed by")
    for name, f in (("now", lambda p: p), ("strip", as_strip)):
        for floor, how in floors(3).items():
            level = 1 / days(f(strips(2 * far, **how)))
            tilt = 1 / days(f(strips(2 * far, slope=tan, **how)))
            print(f"  {name:5} {floor:5} ", " ".join(f"{v:.9f}" for v in level / want), " | ", " ".join(f"{v:.9f}" for v in (tilt - level) / (k * tan / (sy * 2 * far))))
    plain = replace(strips(2 * far), habitats=["floodplain"], area=np.ones((3, 1)))
    print(f"  floodplain {np.abs(days(as_strip(plain)) / days(plain) - 1).max():.0e}, on a square of {SQUARE_M:.0f} m")


if __name__ == "__main__":
    ways = {"flat": flat, "channel": channel, "slope": slope, "law": law, "step": step, "peat": grow, "pair": pair}
    for word in sys.argv[1:] or ways:
        ways[word]()
