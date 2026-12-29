"""What the stream alone, and a well besides, leave open. Reads no answers.
uv run python experiments/groundwater/inverse/fit.py choose
uv run python experiments/groundwater/inverse/fit.py fit SEEN.npz WELL_M RANGES.npz [errors]     errors: each reading off by up to half its tolerance, evenly drawn
"""
import sys

import numpy as np
from family import FLOW_MM, HEAD_CM, SPEEDS, WELLS, YIELDS, table


def kept(flow, well, sy, w, which_head, known):
    """Unseen heads (cm) and hills of every candidate within tolerance. `well` None: the stream alone."""
    F, T, D, L, which = table()
    near = np.flatnonzero(abs(F - flow).max(axis=1) <= FLOW_MM)
    late, hill = [], []
    for y in [sy] if known else YIELDS:
        ok = near
        if well is not None:
            H = (T if which_head == "top" else D)[near][:, :, w] / y
            ok = near[abs(H - well).max(axis=1) <= HEAD_CM]
        late.append(L[ok] / y)
        hill.append(which[ok, 0])
    return np.concatenate(late), np.unique(np.concatenate(hill))


def choose():
    """Which well narrows the unseen reading most, with 300 of the fit's own hills in turn as the truth."""
    F, T, D, L, _ = table()
    some = np.random.default_rng(7).choice(len(F), 300, replace=False)
    print("mean width (cm) left at the unseen point, Sy 0.1 and known; then Sy unknown. The stream alone, then a well at", WELLS.astype(int))
    for known in (True, False):
        print(" stream", round(np.mean([np.ptp(kept(F[i], None, .1, 0, "top", known)[0]) for i in some]), 3))
        for name, H in (("top", T), ("deep", D)):
            print(f" {name:6}", np.round([np.mean([np.ptp(kept(F[i], H[i, :, w] / .1, .1, w, name, known)[0]) for i in some]) for w in range(len(WELLS))], 3))


def fit(seen, metres, to, errors=""):
    s = dict(np.load(seen))
    if errors:
        rng = np.random.default_rng(11)
        for name, most in (("flow", FLOW_MM / 2), ("top", HEAD_CM / 2), ("deep", HEAD_CM / 2)):
            s[name] = s[name] + rng.uniform(-most, most, s[name].shape)
    w = int(np.flatnonzero(WELLS == float(metres))[0])
    out = []
    for i in range(len(s["flow"])):
        for known in (True, False):
            for name, well in (("top", None), ("top", s["top"][i, :, w]), ("deep", s["deep"][i, :, w])):
                late, hill = kept(s["flow"][i], well, s["sy"][i], w, name, known)
                out.append([len(late), len(hill), *((late.min(), np.median(late), late.max()) if len(late) else [np.nan] * 3)])
    F, which = table()[0], table()[4]
    print("closest any candidate's flow comes, mm at the worst day, by named hill")
    for i in range(5):
        far = abs(F - s["flow"][i]).max(axis=1)
        print(f"  {far.min():.3f} by hill {which[far.argmin(), 0]:.0f} at K / Sy {which[far.argmin(), 1]:.0f}; hidden", np.round(s["flow"][i], 2), "candidate's", np.round(F[far.argmin()], 2))
    np.savez(to, ranges=np.array(out).reshape(-1, 2, 3, 5), well=float(metres), speeds=SPEEDS)


if __name__ == "__main__":
    {"choose": choose, "fit": fit}[sys.argv[1]](*sys.argv[2:])
