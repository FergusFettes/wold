"""Summer water in the Fens under trees today, without the sea and with it holding the rivers up (fens_networks.yaml, "with the sea").

uv run python experiments/fens_sea.py STORE LINES.npz IN.npz NATION.npz [YEARS=20]     WOLD_RAW_PATH set. IN and NATION: the inputs and the run of national peat with the sea"""

import sys

import numpy as np
from fens_networks import CUT, SETTLE
from river_pass import COVER

from wold.exchange import Dealt, MapGround
from wold.history.grown import Grown
from wold.sources import Raw


def main(store, lines, inputs, nation, years="20"):
    years = int(years)
    g = MapGround(store, CUT)
    rows, columns = g.at[0] + g.grid.y0, g.at[1] + g.grid.x0
    base = {k: g.fields[k] for k in ("tas", "pr", "pet")}
    weather = Dealt(Raw.default(download=False), rows, columns, g.fields["dtr"], lambda y: base, SETTLE + years)
    low, mapped = [c.name for c in g.classes].index("floodplain"), g.engine.fenny
    share, fen = g.share[g.at][:, low], mapped[:, low]
    grown = Grown.read(inputs, nation, rows, columns, SETTLE + years, bare=True)
    for name, peat in (("mapped peat, no sea", None), ("grown peat and the sea", grown)):
        for cover in (COVER, 0.0):
            g = MapGround(store, CUT, 1, weather, 4, rivers=lines, grown=peat)
            crowns, out = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), cover, "f4")}, []
            for y in range(SETTLE + years):
                g.forcing(range(y, y + 1), slow=False)
                g.accept(y, crowns)
                if y >= SETTLE:
                    out.append(g.levels[-1][:, low])
            d = np.mean(out, 0)
            for kind, s in (("mapped fen", fen & (share > 0)), ("other floodplain", ~fen & (share > 0))):
                summer, winter, w = d[s][:, 5:8].mean(1), d[s][:, [11, 0, 1]].mean(1), share[s]
                order = np.argsort(summer)
                middle = summer[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]
                print(f"{name}, crowns {cover:.1f}, {kind}: summer mean {np.average(summer, weights=w):.2f} m, middle square {middle:.2f}; within 0.5 m in summer {w[summer < 0.5].sum() / w.sum():.0%}, within 0.3 in winter {w[winter < 0.3].sum() / w.sum():.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
