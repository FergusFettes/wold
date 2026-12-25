"""Both sets of bogs on the store with rain carried to the coast (bogs_coast.yaml). Squares grow each by itself, so only those whose ground or air changed are grown, with some unchanged as a check.

uv run python experiments/bogs_coast.py some OLD_IN.npz NEW_IN.npz CHECK SOME.npz     changed squares and CHECK others, of files `wold peat run` or bog_time.py reads
uv run python experiments/bogs_coast.py squares IN.npz PARTS.npz SQUARES.npz          the squares of a file of bogs in parts, in its order
uv run python experiments/bogs_coast.py usual OLD_NATION.npz NEW_IN.npz SOME.npz GROWN.npz OUT.npz
uv run python experiments/bogs_coast.py parts OLD.npz NEW_READY.npz SOME.npz GROWN.npz NEW_IN.npz NEW_NATION.npz OUT.npz"""

import subprocess
import sys

import numpy as np
from bog_sixteenth import place

from wold.history.grown import ON_SILT

WHOLE, UNREAD, SLACK = ("change", "climate", "b_square"), ("k_sun",), 1  # of the whole map; for the other evaporation; cm between two kinds of processor


def pick(k, v, s):
    return v if k in WHOLE or not v.ndim else v[:, s] if k == "s_levels" else v[s]


def some(old, new, check, out):
    with np.load(old) as a, np.load(new) as b:
        assert set(a.files) == set(b.files) and np.array_equal(a["at"], b["at"])
        n, moved = len(b["at"]), {}
        for k in b.files:
            x, y = a[k], b[k]
            same = (x == y) | ((x != x) & (y != y))
            if k in WHOLE or not y.ndim:
                assert same.all(), k
            elif k not in UNREAD:
                moved[k] = ~(same.T if k == "s_levels" else same).reshape(n, -1).all(1)
        on = np.any(list(moved.values()), 0)
        rest = np.random.default_rng(0).permutation(np.flatnonzero(~on))[: int(check)]
        s = np.sort(np.r_[np.flatnonzero(on), rest])
        np.savez_compressed(out, **{k: pick(k, b[k], s) for k in b.files}, square=s, moved=on[s])
        print(f"{on.sum():,} of {n:,} squares changed: " + ", ".join(f"{k} {v.sum():,}" for k, v in moved.items() if v.any()) + f"; {len(rest):,} others")


def squares(path, parts, out):
    whole, want = place(np.load(path)["at"]), place(np.load(parts)["at"])
    order = np.argsort(whole)
    s = order[np.searchsorted(whole, want, sorter=order)]
    assert np.array_equal(whole[s], want)
    np.savez(out, square=s)
    print(f"{len(s):,} squares")


def usual(old, path, part, grown, out):
    with np.load(old) as n, np.load(path) as z, np.load(part) as p, np.load(grown) as g:
        assert np.array_equal(n["at"], z["at"]) and np.array_equal(g["at"], p["at"]) and str(n["rules"]) == str(g["rules"]) and np.array_equal(n["age"], g["age"])
        s, on, new = p["square"], p["moved"], {}
        for k in ("bog", ON_SILT, "silt"):
            new[k] = n[k].copy()
            gap = np.abs(new[k][..., s].astype(int) - g[k])
            print(f"{k}: unchanged squares {(gap[..., ~on] > 0).sum()} of {gap[..., ~on].size:,} depths differ, the most by {gap[..., ~on].max()} cm; changed ones {(gap[..., on] > 0).mean():.1%}, the most by {gap[..., on].max()} cm")
            if gap[..., ~on].max() > SLACK:
                sys.exit(1)
            new[k][..., s[on]] = g[k][..., on]
        np.savez_compressed(out, **{k: n[k] for k in n.files if k not in (*new, "floodplain")}, floodplain=z["floodplain"], **new)
        for t in (9000, 6000, 3000, 0):
            i = int(np.flatnonzero(n["age"] == t)[0])
            print(f"{t:5d} years ago, bog from 0.1 m: changed squares {(n['bog'][i, 0][s[on]] >= 10).mean():.1%} before, {(new['bog'][i, 0][s[on]] >= 10).mean():.1%} now; Britain {(n['bog'][i, 0] >= 10).mean():.2%}, {(new['bog'][i, 0] >= 10).mean():.2%}")


def parts(old, ready, part, grown, path, nation, out):
    with np.load(old) as b, np.load(ready) as k, np.load(part) as p, np.load(grown) as g, np.load(path) as z, np.load(nation) as n:
        m = len(b["at"])
        assert np.array_equal(b["at"], k["at"][:m]) and np.array_equal(n["at"], z["at"])
        mine = p["square"] < m
        s, on, got, bog = p["square"][mine], p["moved"][mine], g["bog"][:, mine], b["bog"].copy()
        gap = np.abs(bog[:, s] - got)
        print(f"unchanged squares: {(gap[:, ~on] > 0).sum()} of {gap[:, ~on].size:,} depths differ, the most by {gap[:, ~on].max():.1e} m; changed ones by {gap[:, on].max():.2f} m at most")
        if gap[:, ~on].max() > 0:
            sys.exit(1)
        bog[:, s[on]] = got[:, on]
        order = np.argsort(place(z["at"]))
        at = order[np.searchsorted(place(z["at"]), place(b["at"]), sorter=order)]
        assert np.array_equal(z["at"][at], b["at"])
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
        new = {"bog": bog, "way": k["b_way"][:m], "tan": k["b_tan"][:m], ON_SILT: n[ON_SILT][:, 0][:, at], "silt": n["silt"][:, 0][:, at], "wold": f"{b['wold']} and {commit}"}
        np.savez_compressed(out, **{q: b[q] for q in b.files if q not in new}, **new)
        print(f"{m:,} squares; today bog from 0.1 m on {(b['bog'][-1] >= 0.1).mean():.2%} before, {(bog[-1] >= 0.1).mean():.2%} now; on the changed ones {(b['bog'][-1][s[on]] >= 0.1).mean():.1%}, {(bog[-1][s[on]] >= 0.1).mean():.1%}")


if __name__ == "__main__":
    {"some": some, "squares": squares, "usual": usual, "parts": parts}[sys.argv[1]](*sys.argv[2:])
