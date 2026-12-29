"""Two hills alike at the stream and unlike uphill. uv run python experiments/groundwater/inverse/pair.py"""
import numpy as np
from family import DAYS, FLOW_MM, HEAD_CM, WELLS, hills, seen, table
from section import LONG, Section, ground

SY = .1


def main():
    flow, top, deep, late, which = table()
    top, deep = top / SY, deep / SY
    kind = np.array([0 if not h else 1 if not h[0].gaps else 2 for h in hills()])[which[:, 0].astype(int)]
    speed = which[:, 1]
    for name, a, b, same_k in (("gap against whole layer", 2, 1, False), ("gap against whole layer, same K", 2, 1, True),
                               ("gap against gap", 2, 2, False), ("gap against uniform", 2, 0, False)):
        ia, ib = np.flatnonzero(kind == a), np.flatnonzero(kind == b)
        best = (0,)
        for i in ia:
            ok = ib[abs(flow[ib] - flow[i]).max(axis=1) <= .8 * FLOW_MM]  # room for the days between and the finer mesh
            if same_k:
                ok = ok[speed[ok] == speed[i]]
            if len(ok):
                far = abs(top[ok] - top[i]).max(axis=(1, 2))
                if far.max() > best[0]:
                    best = far.max(), i, ok[far.argmax()]
        print(f"\n{name}: ", end="")
        if len(best) == 1:
            print("none")
            continue
        _, i, j = best
        print(f"table apart by up to {best[0]:.2f} cm at a well")
        fine, days = [], np.r_[1:31]
        for n in (i, j):
            y = hills()[int(which[n, 0])]
            print("  ", y, f"K {speed[n] * SY:.3g} m a day")
            s = Section(ground(y, 400, 40))
            q, h, d = seen(s, speed[n], days)
            fine.append((s, q, h / SY, d / SY))
        (s, q, h, d), (_, q2, h2, d2) = fine
        print("   fine mesh, flow apart mm, worst of all days 1-30:", round(abs(q - q2).max(), 3), "; days 2,5,10,20,30:", np.round(q[[1, 4, 9, 19, 29]], 2), np.round(q2[[1, 4, 9, 19, 29]], 2))
        for label, u in (("top", h - h2), ("deep", d - d2)):
            print(f"   {label}, first less second, cm, at", WELLS.astype(int))
            for day in (*DAYS, 30):
                print(f"     day {day:2}", np.round([np.interp(x, s.x, u[day - 1]) for x in WELLS], 2))
            most = abs(u[[t - 1 for t in DAYS]]).max(axis=0)
            print(f"     widest at {s.x[most.argmax()]:.1f} m, {most.max():.2f} cm; beyond two tolerances over {100 * (most > 2 * HEAD_CM).mean():.0f} % of the {LONG:.0f} m")


if __name__ == "__main__":
    main()
