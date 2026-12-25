"""How long both sets of bogs take to grow, on the same squares, by one processor and by many (bog_nation.yaml).

uv run python experiments/bog_time.py ready IN.npz STORE PARTS UNITS.npz SQUARES.npz OUT.npz     what the growing reads of those squares, in one small file
uv run python experiments/bog_time.py grow READY.npz PROCESSES GROWN.npz [default|working]"""

import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bog_set
import numpy as np

from wold.history import nation, peat

ALIKE = ("warm", "rain", "evap", "change", "climate")  # of the whole map, not of its squares


def ready(path, store, parts, units, squares, out):
    s, z = np.load(squares)["square"], np.load(path)
    some = {k: z[k] if k in ALIKE or not z[k].ndim else z[k][:, s] if k == "s_levels" else z[k][s] for k in z.files}
    np.savez_compressed(out, **some, **{f"b_{k}": v for k, v in bog_set.ready(path, store, parts, units, s).items()})
    print(f"{len(s):,} squares, {Path(out).stat().st_size / 1e6:.1f} MB")


def grow(path, processes, out, which="working"):
    z, t, n = np.load(path), time.time(), int(processes)
    s = np.arange(len(z["at"]))
    if which == "working":
        got = {"bog": bog_set.grow_ready(path, {k[2:]: z[k] for k in z.files if k.startswith("b_")}, s, n, plants=True)}
    else:
        got = {k: np.zeros((peat.START // 100, len(s)), "f4") for k in ("bog", "fen")}
        with ProcessPoolExecutor(n) as pool:
            for i, b, f, _ in pool.map(nation.one, [(path, k, 20, 1, peat.RULES["standard"] | {"washes": 3.0}) for k in np.array_split(np.random.default_rng(0).permutation(s), 4 * n)]):
                got["bog"][:, i], got["fen"][:, i] = b[:, 0], f[:, 0]
    np.savez_compressed(out, square=z["b_square"] if "b_square" in z.files else s, **got)
    took, cpu = time.time() - t, sum(getattr(resource.getrusage(resource.RUSAGE_CHILDREN), k) for k in ("ru_utime", "ru_stime"))
    print(f"{which}: {len(s):,} squares, {n} processes, {took:.0f} s, {cpu:.0f} s of processor, {1000 * cpu / len(s):.0f} ms a square")


if __name__ == "__main__":
    {"ready": ready, "grow": grow}[sys.argv[1]](*sys.argv[2:])
