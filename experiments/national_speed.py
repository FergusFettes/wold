"""What a year of water costs over all Britain, with peat, sea, rivers and dealt years; NUMBA_NUM_THREADS sets the threads.

uv run python experiments/national_speed.py STORE IN.npz RUN.npz LINES [YEARS=10] [START=6000]     WOLD_RAW_PATH set"""

import resource
import sys
import time

import numba as nb

from wold.exchange import Dealt, MapGround, aged
from wold.history.grown import Grown
from wold.sources import Raw
from wold.store import load_manifest


def main(store, inputs, run, lines, years="10", start="6000"):
    t, bounds, start, years = time.time(), load_manifest(store, "open")["bounds"], int(start), int(years)
    rows, columns = (g := MapGround(store, bounds)).at
    weather = Dealt(Raw.default(download=False), rows, columns, g.fields["dtr"], aged(store, bounds, g.at, start), years + 2)
    g = MapGround(store, bounds, 10, weather, 4, Grown.read(inputs, run, rows, columns, start), lines)
    made = time.time() - t
    for y in range(2):  # compiles
        g.forcing(range(y, y + 1), slow=False)
    t = time.time()
    for y in range(2, years + 2):
        g.forcing(range(y, y + 1), slow=False)
    print(f"{nb.get_num_threads()} threads: made in {made:.0f} s, {(time.time() - t) / years:.2f} s a year; most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6):.1f} GB")


if __name__ == "__main__":
    main(*sys.argv[1:])
