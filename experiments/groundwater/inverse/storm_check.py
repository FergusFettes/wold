"""Check the storm bounds independently by linear programming in g, w and 1/Sy."""

import numpy as np
from scipy.optimize import linprog

from storm import HEAD_CM, RAIN_1, RAIN_2, SHARES, changed, draw, keep, table


def check():
    rng = np.random.default_rng(95)
    t = table()
    flow, wells, fresh, _ = draw(rng, "gap")
    for well, key in enumerate(("head10", "head60")):
        k = keep(flow, **{key: wells[:, well]})
        for j in rng.choice(len(k.n), 32, replace=False):
            h = t.head[k.n[j]]
            objective = np.array([RAIN_1 * h[6, 2], RAIN_2 * h[1, 2], 0])
            one = type(k)(
                k.n[j : j + 1], *(tuple(x[j : j + 1] for x in pair) for pair in k[1:])
            )
            for seen in (None, fresh[well], -2.0):
                # f_lo u <= g <= f_hi u, and similarly for w.
                rows = [
                    [-1, 0, k.f[0][j]],
                    [1, 0, -k.f[1][j]],
                    [0, -1, SHARES[0]],
                    [0, 1, -SHARES[1]],
                ]
                limits = [0.0] * 4
                if seen is not None:
                    at = np.array([RAIN_1 * h[5, well], RAIN_2 * h[0, well], 0])
                    rows.extend([at, -at])
                    limits.extend([seen + HEAD_CM, HEAD_CM - seen])
                bounds = [(k.g[0][j], k.g[1][j]), (0, None), (k.u[0][j], k.u[1][j])]
                pair = changed(one) if seen is None else changed(one, well, seen)
                for sign, values in zip((1, -1), pair):
                    fit = linprog(sign * objective, rows, limits, bounds=bounds)
                    if fit.status == 2:
                        assert not len(values)
                    else:
                        assert fit.success and len(values) == 1
                        np.testing.assert_allclose(values[0], sign * fit.fun, rtol=1e-8)


if __name__ == "__main__":
    check()
