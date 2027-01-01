"""Can the water wold cannot lose leave sideways through the drained subsoil of Welsh hills, and would that spare Scotland and England? (sub_path.yaml). Hand sums; grows nothing.

By SCRIPT=sub_path.py, as bases_mark.py, then LAND (leak/2's land.npz, its soils.npz beside it)."""

import sys
from pathlib import Path

import numpy as np
import thin_top as tt

SPEEDS = {"Pontbren subsoil": 0.014, "Svartberget": 0.76, "Brianne cores": 1.08, "Brianne as a hillside": 6.6, "Brianne's fastest as a hillside": 21.6}  # K x D, m2 a day
DEEP, PORES, DAYS, RIVER = 0.75, (0.03, 0.1, 0.2), 10, 1.97


def main(*a):
    paths, land = a[:10], a[10]
    s, g, n, on, share, like, _, runs = tt.setting(paths, land)
    import whole_range as wr

    nations = {"Wales": s.wales, "England": s.england, "Scotland": s.scots}
    there, tan, far, deg = g["there"][n], g["tan"][n], 2 * g["way"][n], np.degrees(np.arctan(g["slope"][n]))
    lose = np.repeat((like["spare"] / 365.25)[:, None], 5, 1)
    cold = (on & (like["warm"] < 14.0))[:, None] & there
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    deep = np.all([r["deep"][n] >= cut for d in tt.DRAWS for r in runs[d]], 0)
    pull = 1000 * tan / far  # mm a day for each m2 a day
    mid = lambda v: "{:.2g} ({:.2g} to {:.2g})".format(*np.quantile(v, (0.5, 0.25, 0.75)))  # noqa: E731
    for text, q in (("fifths of 4 to 12 degrees", cold & (deg >= 4) & (deg < 12)), ("fifths with wold's deep bog", cold & deep)):
        print(text)
        for name, who in nations.items():
            k = q & who[:, None]
            print(f"  {name}: {k.sum()} fifths; slope {mid(deg[k])} degrees, fall {mid(tan[k])}, length {mid(far[k])} m, water to lose {mid(lose[k])} mm a day")
            for d in tt.DRAWS:
                w = {a: float(b) for a, b in wr.values(np.load(Path(paths[9]) / f"{d}.npz")["u"]).items()}
                print(f"    {d}: wold's own slab, {w['depth']:.2f} m thick, carries {mid(w['side'] * w['depth'] * pull[k])} mm a day on bare soil at its last speed, {mid(w['side_under'] * w['depth'] * pull[k])} under peat; straight down {w['leak']:.2f}")
            print(f"    K x D to carry 2 mm a day {mid(2 / pull[k])}, 4 mm {mid(4 / pull[k])}, all {mid(lose[k] / pull[k])} m2 a day")
            for t, v in SPEEDS.items():
                q_ = v * pull[k]
                print(f"    {t}, {v}: carries {mid(q_)} mm a day; 2 or more on {100 * (q_ >= 2).mean():.0f} % of fifths, 4 or more {100 * (q_ >= 4).mean():.0f}; keeps dry the top {100 * np.median(np.minimum(q_ / lose[k], 1)):.0f} % of the slope")
                if v > 5:
                    for p in PORES:
                        left = np.minimum(q_, lose[k]) * np.clip(1 - v / DEEP * tan[k] / p * DAYS / far[k], 0, 1)
                        print(f"      pores {p}: on day {DAYS} the path still gives {mid(left)}; with a leak of 1.07 {np.median(left) + 1.07:.2f}, of 1.54 {np.median(left) + 1.54:.2f}, for at most {RIVER}")
    print("who loses, if bog goes where the path carries the largest share of the water")
    order = np.where(there, pull / np.maximum(lose, 0.1), -1.0)
    for d in tt.DRAWS:
        fifth = np.mean([r["deep"][n] >= cut for r in runs[d]], 0) * s.free[:, None] / 5
        grown, a = fifth.sum(1), on & s.wales
        wa, va = fifth[a].ravel(), order[a].ravel()
        o = np.argsort(-va, kind="stable")
        at = va[o][np.searchsorted(np.cumsum(wa[o]) / wa.sum(), tt.CURE)]
        lost = {k: 100 * (fifth[on & q] * (order[on & q] >= at)).sum() / fifth[on & q].sum() for k, q in nations.items()}
        right = np.minimum(grown, share[:, 0]) / np.maximum(grown, 1e-9)
        good = {k: 100 * ((fifth * (order >= at)).sum(1) * right)[on & q].sum() / (grown * right)[on & q].sum() for k, q in nations.items()}
        print(f"  {d}: " + ", ".join(f"{k} loses {v:.0f} %" for k, v in lost.items()) + "; of bog wold has right " + ", ".join(f"{v:.0f}" for v in good.values()) + f"; {'passes' if lost['Scotland'] <= 19 and lost['England'] <= 33 else 'fails'}; it is cut where K x D of {1 / at:.1f} carries all the water")


if __name__ == "__main__":
    main(*sys.argv[1:])
