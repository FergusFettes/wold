"""The working bog set grown for boxes, as the file that history.grown.Grown.read takes: bog in five parts of a square, m; fens as in the national run, cm.

uv run python experiments/bog_file.py IN.npz STORE PARTS UNITS.npz NATION.npz OUT.npz PROCESSES X,Y [X,Y ...]     south-west corners of 10 km boxes, or X,Y,X,Y with the north-east ones, m

WOLD_COMMIT names the code where there is no git."""

import os
import subprocess
import sys

import bog_set
import numpy as np

LABEL = "fails for time, too late; nearer the mapped amount of bog; not shown to beat rain on where"
RULES = "moss and other litter apart; soils clog over 5,000 years; five equal parts, slowest to drain first, each its own way to a hollow and its own tightness"
READ = "a part is bog as wold.exchange has it, by history.grown.lasting; bog in m, (ages, squares, parts); fen in cm, (ages, squares); at is row and column of the national map"
KM, ROWS = 1000, 1229  # the national map's first row is the northernmost


def inside(corners, x, y):
    west, south, *far = (int(v) // KM for v in corners.split(","))
    east, north = far or (west + 10, south + 10)
    return (x >= west) & (x < east) & (y >= south) & (y < north)


def main(path, store, parts, units, nation, out, processes, *corners):
    with np.load(path) as z, np.load(nation) as n:
        at, age, fen = z["at"], n["age"], n["fen"][:, 0]
        by = str(z["evaporation"]) if "evaporation" in z else "warmth"
        if not np.array_equal(at, n["at"]):
            raise ValueError("the fens were grown on other squares")
    x, y, pick = at[:, 1], ROWS - at[:, 0], np.zeros(len(at), bool)
    for c in corners:
        pick |= inside(c, x, y)
    s = np.flatnonzero(pick)
    bog, way, tan = bog_set.grow(path, store, parts, units, s, int(processes), plants=True)
    commit = os.environ.get("WOLD_COMMIT") or subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
    np.savez_compressed(out, at=at[s], age=age, bog=bog, fen=fen[:, s], way=way, tan=tan, evaporation=by, label=LABEL, rules=RULES, read=READ, wold=commit, parts=str(parts))
    for c in corners:
        q = inside(c, x[s], y[s])
        print(c, f"{q.sum()} squares; bog, % of ground at 6,000 years ago and today:", *(round(100 * float((bog[np.argmin(abs(age - t))][q] >= 0.1).mean())) for t in (6000, 0)))


if __name__ == "__main__":
    main(*sys.argv[1:])
