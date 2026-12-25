"""The working bogs on the squares that stand for the height bands of hill blocks, and one file of them with the sixteenth's (bog_bands.yaml).

uv run python experiments/bog_bands.py squares IN.npz BANDS.npz OUT.npz
uv run python experiments/bog_bands.py join IN.npz NATION.npz SIXTEENTH.npz READY.npz GROWN.npz BANDS.npz OUT.npz"""

import subprocess
import sys

import numpy as np
from bog_sixteenth import place


def squares(path, bands, out):
    at, want = np.load(path)["at"], np.load(bands)["square"]
    s = np.flatnonzero(np.isin(place(at), place(want)))
    np.savez(out, square=s)
    print(f"{len(s):,} squares of {len(want):,}; no peat was grown at", want[~np.isin(place(want), place(at))].tolist())


def join(path, nation, before, ready, grown, bands, out):
    with np.load(path) as z, np.load(nation) as n, np.load(before) as b, np.load(ready) as k, np.load(grown) as g:
        mine, old = place(k["at"]), place(b["at"])
        _, i, j = np.intersect1d(mine, old, return_indices=True)
        gap = np.abs(g["bog"][:, i] - b["bog"][:, j])
        print(f"{len(i)} squares grown before: {(gap > 0).sum()} of {gap.size:,} depths differ, the most by {gap.max():.2e} m")
        if gap.max() > 0:
            sys.exit(1)
        new = ~np.isin(mine, old)
        s = np.flatnonzero(np.isin(place(z["at"]), mine[new]))
        assert np.array_equal(z["at"][s], k["at"][new]) and np.array_equal(z["at"], n["at"]) and np.array_equal(b["age"], n["age"])
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
        both = {"at": np.r_[b["at"], k["at"][new]], "bog": np.concatenate([b["bog"], g["bog"][:, new]], 1), "fen": np.concatenate([b["fen"], n["fen"][:, 0][:, s]], 1), "way": np.r_[b["way"], k["b_way"][new]], "tan": np.r_[b["tan"], k["b_tan"][new]]}
        np.savez_compressed(out, **{key: b[key] for key in b.files if key not in both} | {"evaporation": "warmth", "wold": f"{b['wold']} and {commit}"}, **both)
        h = np.load(bands)
        where, whole = np.argsort(place(z["at"])), place(z["at"])
        at = where[np.searchsorted(whole, place(h["square"]), sorter=where).clip(0, len(where) - 1)]
        known = whole[at] == place(h["square"])
        mix = {int(p): q for q, p in enumerate(mine)}
        q = np.array([mix.get(int(p), 0) for p in place(h["square"])])
        print(f"{len(both['at']):,} squares in the file\nbog, % of the ground of hill blocks from 0.1 m, lowest band, middle, highest: parts; whole squares")
        for t in (9000, 7000, 6000, 3000, 0):
            a = int(np.argmin(np.abs(n["age"] - t)))
            say = [[100 * v[known & (h["band"] == c)].mean() for c in range(3)] for v in ((g["bog"][a][q] >= 0.1).mean(1), n["bog"][a, 0][at] >= 10)]
            print(f"{t:5d} years ago: " + "; ".join(", ".join(f"{v:.0f}" for v in row) for row in say))


if __name__ == "__main__":
    {"squares": squares, "join": join}[sys.argv[1]](*sys.argv[2:])
