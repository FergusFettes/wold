"""Two hills with like readings that part after the second rain. uv run python experiments/groundwater/inverse/recharge_pair.py"""
import numpy as np
from family import hills
from recharge import LAG, RAIN_1, RAIN_2, TIMES, heads, keep, respond, table
from section import Section, ground


def main():
    t, rng = table(), np.random.default_rng(8)
    best = {"same share": (0,), "all of the second rain arrives": (0,)}
    for i in rng.choice(len(t.hill), 400, replace=False):
        f, y = rng.uniform(.35, .95), rng.uniform(.06, .24)
        # each within 0.4 of the tolerance of a third hill, so within 0.8 of it of each other
        k = keep(f * RAIN_1 * t.flow[i, :4], head10=f / y * RAIN_1 * t.head[i, :4, 0], head60=f / y * RAIN_1 * t.head[i, :4, 1], tight=.4)
        old, new = RAIN_1 * t.head[k.n, 6, 2], RAIN_2 * t.head[k.n, 1, 2]
        for name, lo, hi in (("same share", k.g[0] * (old + new), k.g[1] * (old + new)),
                                       ("all of the second rain arrives", k.g[0] * old + np.maximum(k.u[0], k.g[0] / k.f[1]) * new, k.g[1] * old + np.minimum(k.u[1], k.g[1] / k.f[0]) * new)):
            a, b = lo.argmin(), hi.argmax()
            if hi[b] - lo[a] > best[name][0]:
                two = []
                for m, g, u in ((a, k.g[0][a], np.maximum(k.u[0][a], k.g[0][a] / k.f[1][a])), (b, k.g[1][b], np.minimum(k.u[1][b], k.g[1][b] / k.f[0][b]))):
                    two.append((k.n[m], g / u, 1 / u))
                best[name] = hi[b] - lo[a], two
    for name, (_, two) in best.items():
        print(f"\n{name}")
        rows = []
        for n, f, y in two:
            layers, v, d = hills()[int(t.hill[n])], t.speed[n], t.late[n]
            print(f"   {layers} K {v * y:.3g} Sy {y:.3f} share {f:.3f} late {d:.2f}")
            s = Section(ground(layers, 400, 40))
            fast, slow = (respond(s, v, *w, TIMES) for w in ((0, 1), (1, LAG)))
            q, h = (1 - d) * fast[0] + d * slow[0], heads(s, (1 - d) * fast[1] + d * slow[1]) / y
            f2 = f if name == "same share" else 1.
            rows.append((RAIN_1 * f * q[:5], RAIN_1 * f * h[:5], RAIN_1 * f * h[5:] + RAIN_2 * f2 * h[:2]))
        a, b = rows
        for x in rows:
            print("   flow mm", np.round(x[0], 2), "10 m cm", np.round(x[1][:4, 0], 2), "60 m", np.round(x[1][:4, 1], 2), "75 m day 30", round(x[1][4, 2], 2), "| 60 m day 32", round(x[2][0, 1], 2), "75 m day 35", round(x[2][1, 2], 2))
        print("   apart at most: flow", round(abs(a[0] - b[0])[:4].max(), 3), "mm; 10 m", round(abs(a[1] - b[1])[:4, 0].max(), 3), "; 60 m", round(abs(a[1] - b[1])[:4, 1].max(), 3), "cm")


if __name__ == "__main__":
    main()
