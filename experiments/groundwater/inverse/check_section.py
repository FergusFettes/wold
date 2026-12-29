"""Is the forward solver right? uv run python experiments/groundwater/inverse/check_section.py"""
import numpy as np
from section import DEEP, LONG, RAIN, Section, Tight, exact, ground, stepped

from wold.physics import Hillslope

DAYS = [2, 5, 10, 20, 30]
MM = 1000 / LONG
LAYERS = {"uniform": [], "whole layer": [Tight(1, .5, 1000)], "gap at 70-80 m": [Tight(1, .5, 1000, ((70, 80),))], "gap at 10-20 m": [Tight(1, .5, 1000, ((10, 20),))]}


def main():
    K, Sy = 8., .1
    print("uniform ground against the paper answer: worst head cm at or beyond 5 m, worst flow mm")
    for nx, nz in ((50, 10), (100, 20), (200, 40), (400, 40)):
        s = Section(np.ones((nx, nz)))
        h, q = s.run(K, Sy, DAYS)
        H, Q = exact(K, Sy, DAYS, s.x)
        print(f"  {nx}x{nz}", np.round([100 * abs(h - H)[:, s.x >= 5].max(), MM * abs(q - Q).max()], 5))
    x = (np.arange(200) + .5) / 2
    print("1D limit, by upright flow speed: worst head cm, worst flow mm (solver; paper)")
    H, Q = exact(K, Sy, DAYS, x, flat=True)
    for kz in (.1, 1, 10, 1000):
        h, q = Section(np.ones((200, 20)), kz).run(K, Sy, DAYS)
        p, w = exact(K, Sy, DAYS, x, kz)
        print(f"  kz {kz}", np.round([100 * abs(h - H).max(), MM * abs(q - Q).max(), 100 * abs(p - H).max(), MM * abs(w - Q).max()], 5))
    r = Hillslope(LONG, DEEP, K, Sy).drain(np.linspace(0, LONG, 201), np.full(200, .1), np.array([1., 5., 20.]))
    m = (np.arange(4000) + .5) * np.pi / LONG
    paper = (.1 * 2 / (LONG * m) * np.exp(-K * DEEP / Sy * m**2 * np.array([[1.], [5.], [20.]]))) @ np.sin(np.outer(m, x))
    print("  wold's Hillslope against the same 1D modes, sudden 10 cm: worst cm", np.round(100 * abs(r.head_m - paper).max(), 5))
    for name, layers in LAYERS.items():
        print(name)
        fine = Section(ground(layers, 400, 40))
        hf, qf = fine.run(K, Sy, DAYS)
        for nx, nz in ((50, 10), (100, 20), (200, 40)):
            s = Section(ground(layers, nx, nz))
            h, q = s.run(K, Sy, DAYS)
            lost = abs(q + Sy * h.sum(axis=1) * s.dx - RAIN * LONG).max() / (RAIN * LONG)
            at = [abs(np.interp(X, s.x, a) - np.interp(X, fine.x, b)) for a, b in zip(h, hf) for X in (10, 25, 50, 75, 90)]
            print(f"  {nx}x{nz} from 400x40: head {100 * max(at):.4f} cm, flow {MM * abs(q - qf).max():.4f} mm; water unaccounted {lost:.1e}; asymmetry {s.asymmetry:.1e}; least head {h.min():.1e}")
        s = Section(ground(layers, 100, 20))
        h, q = s.run(K, Sy, DAYS)
        for Ss, dt in ((0., .02), (0., .01), (1e-4, .01)):
            hh, qq, worst = stepped(ground(layers, 100, 20), K, Sy, Ss, DAYS, dt)
            print(f"  stepped, Ss {Ss:g}, dt {dt}: head {100 * abs(hh - h).max():.4f} cm, flow {MM * abs(qq - q).max():.4f} mm; water unaccounted {worst / (RAIN * LONG):.1e}")


if __name__ == "__main__":
    main()
