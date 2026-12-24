"""Britain's bogs under the finer model's dates alone, on the sample, beside those under the usual air (finer_peat.yaml).

uv run python experiments/finer_peat.py score STORE NAME=USUAL.npz,FINER.npz ...     on the open part of the map; ranges over whole blocks of 50 km"""

import sys
from pathlib import Path

import numpy as np
import peat_sample

from wold import fetch
from wold.history.guard import BRITAIN
from wold.history.peat import BOG_M, START

DATES = (11000, 9000, 7000, 6000, 3000, 0)
FEN_M = 0.3
DRAWS = 1000


def bogs(z, free):
    """Share of each square that is bog, at each of DATES, by a run on whole squares or on equal fifths of the ground `free` of water, bank and floodplain."""
    at = [START // 100 - 1 - a // 100 for a in DATES]
    d = z["bog"][at]
    if d.shape[-1] == 5:
        return (d >= BOG_M).mean(-1) * free
    return (d.reshape(len(at), -1) / (100 if d.dtype.kind == "u" else 1) >= BOG_M) * free


def right(bog, mapped, spare):
    """Of the ground that is bog, the share mapped as peat, %; and of the rainiest ground in equal amount."""
    order = np.argsort(-spare)
    rain = np.clip(bog.sum() - np.r_[0, np.cumsum(np.ones(len(bog)))[:-1]], 0, 1)
    return 100 * (bog * mapped).sum() / bog.sum(), 100 * (rain * mapped[order]).sum() / rain.sum()


def score(store, *pairs):
    k = np.load(peat_sample.PICKED)
    r, c = k["at"].T
    m = np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz")
    assert (m["part"][r, c] == 1).all()
    f = fetch(BRITAIN, "open", store).fields
    whole = np.nan_to_num(f["site_fraction[class]"][r, c])  # water, bank, floodplain and the rest
    free, plain = whole[:, 3:].sum(1), whole[:, 2]
    mapped, spare = (m["percent"][r, c] >= 50).astype(float), (f["pr"][r, c] - f["pet"][r, c]).sum(-1)
    blocks = peat_sample.block(k["at"], 50)
    rows = [np.flatnonzero(blocks == b) for b in range(blocks.max() + 1)]
    rng = np.random.default_rng(1)
    draws = [np.concatenate([rows[b] for b in rng.integers(len(rows), size=len(rows))]) for _ in range(DRAWS)]
    ranged = lambda of: "{:+.1f} ({:+.1f} to {:+.1f})".format(of(np.arange(len(r))), *np.quantile([of(q) for q in draws], (0.05, 0.95)))  # noqa: E731
    north = r < 1230 - 550
    print(f"mapped as peat {100 * mapped.mean():.1f} % of {len(r):,} squares, {len(rows)} blocks")
    for pair in pairs:
        name, files = pair.split("=")
        z = [np.load(p) for p in files.split(",")]
        b = [bogs(v, free) for v in z]
        for v, w in zip(("usual", "finer"), b, strict=False):
            print(f"{name}, {v}: bog % of ground at", dict(zip(DATES, [round(100 * float(q), 1) for q in w.mean(1)], strict=True)), "| on the map right {:.1f}, the rainiest {:.1f}".format(*right(w[-1], mapped, spare)))
        if len(z) < 2:
            continue
        u, v = b
        print("  finer less usual: right on the map", ranged(lambda q, u=u, v=v: right(v[-1][q], mapped[q], spare[q])[0] - right(u[-1][q], mapped[q], spare[q])[0]))
        for i, a in enumerate(DATES):
            print(f"  bog at {a:6,d} BP, points: all", ranged(lambda q, i=i, u=u, v=v: 100 * (v[i][q] - u[i][q]).mean()), "| south {:+.1f}, north {:+.1f}".format(*(100 * (v[i] - u[i])[j].mean() for j in (~north, north))))
        if "fen" in z[0].files:
            fen = [100 * (((d := w["fen"][-1].reshape(-1)) / (100 if d.dtype.kind == "u" else 1) >= FEN_M) * plain).sum() for w in z]
            print(f"  floodplain under {FEN_M} m of fen or more: {fen[1] / fen[0] - 1:+.1%}")


if __name__ == "__main__":
    {"score": score}[sys.argv[1]](*sys.argv[2:])
