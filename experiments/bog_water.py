"""Today's mapped bog with trees on: as dry ground, and with the water of open bog (`MapGround(bog_water=True)`, experiments/bog_water.yaml).

uv run python experiments/bog_water.py STORE RIVERS PEAT_IN PEAT_RUN     average weather, 20 km about Rannoch and in the Lakes; under a minute"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wold import MapGround
from wold.history.grown import Grown

BOXES = {"Rannoch": (230_000, 740_000, 250_000, 760_000), "Lakes": (320_000, 500_000, 340_000, 520_000)}
YEARS = 12
KEYS = ("water_depth", "wetness", "aet_pet_tm", "moisture")


def books(g) -> tuple[float, float, float]:
    """The most that any engine's books are out, mm; and what the bogs shed in the last year and what their squares' other land gave its streams, mm over all the land of the squares with bog."""
    out = max(np.abs(e.residual()).max() for _, e in g._engines())
    if g.mire is None:
        return out, np.nan, np.nan
    b, part = g.bogs, (g.whole * g.on_bog)[g.bogs].sum(1)
    return out, float((g.mire.sent[0].sum(1) * part).mean()), float((g.engine.sent[0].sum(1)[b] * (1 - part)).mean())


def one(job) -> str:
    warnings.simplefilter("ignore")
    store, rivers, *peat, name = job
    lines, had = [name], {}
    for alone in (True, False):  # each square's stream its own, or as the rivers run
        run = {}
        for on in (False, True):
            g = MapGround(store, BOXES[name], rivers=rivers, bog_water=on)
            if alone:
                g.engine.net, g.engine._cut = None, None
            for y in range(YEARS):
                o = g.forcing(range(y, y + 1))
            run[on] = {k: np.asarray(o[k])[0][g.at] for k in KEYS}
            had[on] = g.engine.sent[0].sum(1), books(g)
        bog = g.mapped_bog & (g.whole > 0)  # a class with no ground is handed on as 3 m, twice the rooted depth
        clear = ~bog.any(1)
        odd = np.zeros(len(clear), bool)
        for k in KEYS:
            a, b = (run[v][k].reshape(len(clear), -1) for v in (False, True))
            odd |= ((a != b) & ~(np.isnan(a) & np.isnan(b))).any(1)
        lines.append(f"  {'each stream alone' if alone else 'as the rivers run'}: {bog.any(1).sum()} squares of {len(bog)} with bog; without bog and changed {(odd & clear).sum()} of {clear.sum()}")
        for on in (False, True):
            d, w = run[on]["water_depth"][bog], run[on]["wetness"][bog]
            out, shed, rest = had[on][1]
            lines.append(f"    {'open bog' if on else 'as it is'}: water {np.median(d):.2f} m down, winter {np.median(d[:, [11, 0, 1]]):.2f}, summer {np.median(d[:, 5:8]):.2f}; within 0.5 m {(d < 0.5).mean():.3f}; roots under water {np.median(w):.2f}; books {out:.1e} mm"
                         + (f"; bog sheds {shed:.0f} mm and the other land {rest:.0f}, for {had[False][0][g.bogs].mean():.0f} as it is" if on else ""))
        plain = g.engine.places.habitats
        kind = {}
        for h, n in enumerate(plain):
            on = (bog.any(1)) & ~bog[:, h] & (g.whole[:, h] > 0)
            if on.any():
                a, b = (np.nanmean(run[v]["water_depth"][on, h], -1) for v in (False, True))
                kind[n] = f"{np.median(a):.2f} to {np.median(b):.2f}, most {np.abs(a - b).max():.2f}"
        lines.append(f"    other land of bog squares, yearly depth: {kind}")
    lines.append(grown(store, rivers, peat, name))
    return "\n".join(lines)


def grown(store, rivers, peat, name) -> str:
    """What grown bogs shed and what their squares send to the stream, today."""
    give, told = {}, []
    first = MapGround(store, BOXES[name], rivers=rivers)
    old = Grown.read(Path(peat[0]), Path(peat[1]), *first.squares, start=0, bare=True)
    for on in (False, True):
        g = MapGround(store, BOXES[name], rivers=rivers, grown=old, bog_water=on)
        for y in range(YEARS):
            g.forcing(range(y, y + 1))
        b = g.bogs[g.wet[g.bogs]]
        part = (g.whole * g.under_bog).sum(1)[b] * (g.bog_share[b] if g.parted else 1)
        shed, own = g.mire.sent[0].sum(1)[g.wet[g.bogs]], g.engine.sent[0].sum(1)[b]
        give[on] = shed * part + own * (1 - part) if on else own
        told.append(max(np.abs(e.residual()).max() for _, e in g._engines()))
    return (f"  grown bog, {len(b)} squares, bog on {part.mean():.2f} of their land: their streams get {give[False].mean():.0f} mm a year as it is and {give[True].mean():.0f} with the bog's own; the bog sheds {np.average(shed, weights=part):.0f} a year. "
            f"July and August not told. Books {max(told):.1e} mm")


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        print(*ex.map(one, [(*sys.argv[1:5], n) for n in BOXES]), sep="\n")
