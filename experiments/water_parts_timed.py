"""Where a national year of water spends its time, by part and number of threads (experiments/water_drops.yaml). WOLD_RAW_PATH set.

uv run python experiments/water_parts_timed.py STORE IN.npz RUN.npz LINES EVERY THREADS[,THREADS...]"""

import sys
import time

import numba as nb
import water_drops

from wold import exchange


def main(store, inputs, run, lines, every, threads):
    water_drops.EVERY = int(every)
    g = water_drops.ground(store, inputs, run, lines)
    spent = {}

    def watch(of, name, label):
        inner = getattr(of, name)

        def timed(*a, **k):
            t = time.perf_counter()
            out = inner(*a, **k)
            spent[label] = spent.get(label, 0) + time.perf_counter() - t
            return out

        setattr(of, name, timed)

    watch(g, "weather", "weather dealt")
    watch(g.engine, "year", "water under trees")
    watch(g.mire, "year", "water of open bogs")
    watch(g, "_lay", "laid on the map")
    watch(exchange, "_mean_level", "ten years' level")
    watch(g, "forcing", "all")
    years, y = 12, 0
    for n in (int(v) for v in threads.split(",")):
        nb.set_num_threads(n)
        for warm in (3, years):
            spent.clear()
            for _ in range(warm):
                g.forcing(range(y, y + 1), slow=False)
                y += 1
        spent["the rest"] = 2 * spent["all"] - sum(spent.values())
        print(f"{n} threads, {len(g.at[0])} squares, ms a year: " + ", ".join(f"{k} {1000 * v / years:.0f}" for k, v in spent.items()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
