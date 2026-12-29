"""Checks of recharge.py and the choice of the second reading. uv run python experiments/groundwater/inverse/recharge_check.py"""
import numpy as np
from recharge import (RAIN_1, RAIN_2, first, keep, respond, second, table)
from section import LONG, Section, Tight, ground


def scaling():
    s = Section(ground([Tight(1, .5, 1000, ((25, 35),))], 100, 20))
    print("scaling: f, K and Sy all times 1.7. Heads and flows by the first batch's own solver, the rain scaled by f")
    f, K, Sy = .4, 1.9, .08
    (h1, q1), (h2, q2) = (s.run(c * K, c * Sy, [2, 5, 10, 20, 30]) for c in (1, 1.7))
    print("  worst relative change of head", abs(1.7 * h2 / h1 - 1).max(), "; flow over flow", np.ptp(1.7 * q2 / q1), (1.7 * q2 / q1)[0])
    q, h = respond(s, K / Sy, 0, 1, [2, 5, 10, 20, 30])
    print("  respond against run: head", abs(f * 10 * h / Sy - f * 100 * h1).max(), "cm, flow", abs(f * 10 * q - f * 1000 / LONG * q1).max(), "mm")
    q, h = respond(s, K / Sy, 1, 10, [1, 5, 11, 40])
    print("  late part: arrived less sent less held, mm", np.round(np.array([0, .4, 1, 1]) - q - 10 * h.mean(axis=1), 13))
    parts = [respond(s, K / Sy, 1 + i, 1, [5, 11, 40]) for i in range(10)]
    whole = respond(s, K / Sy, 1, 10, [5, 11, 40])
    print("  ten one-day parts against one of ten days:", abs(np.mean([p[0] for p in parts], axis=0) - whole[0]).max(), abs(np.mean([p[1] for p in parts], axis=0) - whole[1]).max())


def algebra():
    """The ranges against brute force: many f, Sy and second shares tried one by one."""
    t, rng = table(), np.random.default_rng(3)
    worst = [0., 0., 0.]
    for i in rng.choice(len(t.hill), 12, replace=False):
        f, y = rng.uniform(.4, .9), rng.uniform(.07, .2)
        flow, head = f * RAIN_1 * t.flow[i, :4], f / y * RAIN_1 * t.head[i, :4, 1]
        k = keep(flow, head60=head)
        F, Y, S = (a.ravel() for a in np.meshgrid(np.linspace(.3, 1, 141), 1 / np.linspace(4, 20, 161), [.3, 1.], indexing="ij"))
        for j in rng.choice(len(k.n), 5):
            m = k.n[j]
            ok = (abs(F[:, None] * RAIN_1 * t.flow[m, :4] - flow).max(axis=1) <= .25) & (abs((F / Y)[:, None] * RAIN_1 * t.head[m, :4, 1] - head).max(axis=1) <= 1)
            if not ok.any():
                continue
            one = type(k)(k.n[j:j + 1], *(tuple(a[j:j + 1] for a in p) for p in k[1:]))
            a = (F / Y * RAIN_1 * t.head[m, 4, 2])[ok]
            b = (F / Y * (RAIN_1 * t.head[m, 6, 2] + RAIN_2 * t.head[m, 1, 2]))[ok]
            c = (F / Y * RAIN_1 * t.head[m, 6, 2] + S / Y * RAIN_2 * t.head[m, 1, 2])[ok]
            for w, (v, (lo, hi)) in enumerate(((a, first(one)), (b, second(one)), (c, second(one, True)))):
                assert lo.min() - 1e-9 <= v.min() and v.max() <= hi.max() + 1e-9
                worst[w] = max(worst[w], (v.min() - lo.min()) / hi.max(), (hi.max() - v.max()) / hi.max())
    print("algebra encloses brute force; brute force falls short by at most, share of the head:", np.round(worst, 3))


def choose():
    """Mean width left with 100 of the fit's own hills as the truth, for each second reading beside flow and the 60 m well."""
    t, rng = table(), np.random.default_rng(5)
    rows = {}
    for i in rng.choice(len(t.hill), 100, replace=False):
        f, y, f2 = rng.uniform(.35, .95), rng.uniform(.06, .24), rng.uniform(.35, .95)
        flow, h = f * RAIN_1 * t.flow[i], f / y * RAIN_1 * t.head[i]
        seen = h[5, 1] + f2 / y * RAIN_2 * t.head[i, 0, 1]
        base = {"head60": h[:4, 1]}
        for name, more in (("flow alone", {}), ("60 m well", base), ("and 10 m well", base | {"head10": h[:4, 0]}), ("and flow to day 30", base | {"extra": {"flow30": flow[4]}}),
                           ("and yield +-0.02", base | {"extra": {"yield": y}}), ("and flow speed +-30 %", base | {"extra": {"speed": t.speed[i] * y}}),
                           ("and share +-0.1", base | {"extra": {"share": f}}), ("and 60 m on day 32", base)):
            k = keep(flow[:4], **more)
            ranges = first(k), second(k), second(k, True, seen if "32" in name else None)
            rows.setdefault(name, []).append([hi.max() - lo.min() for lo, hi in ranges] + [k.f[1].max() - k.f[0].min()])
    print("mean width, cm: 75 m on day 30; day 35 with the same share; day 35 with any share; and of the share itself")
    for name, r in rows.items():
        print(f"  {name:22}", np.round(np.mean(r, axis=0), 2))


if __name__ == "__main__":
    scaling()
    algebra()
    choose()
