"""How much colder a kilometre higher is, by month, in the store's own climate (HadUK-Grid), within blocks of 10 km (cell_height.yaml).

uv run python experiments/cell_height.py STORE     seconds"""

import sys

import numpy as np

from wold.history.guard import BRITAIN
from wold.store import fetch


def slopes(z, t, block, on):
    """K a km, by month: one slope over all blocks, each about its own mean."""
    n = np.bincount(block[on], minlength=block.max() + 1)
    mean = lambda v: np.bincount(block[on], v[on], block.max() + 1) / np.maximum(n, 1)  # noqa: E731
    dz = z[on] - mean(z)[block[on]]
    return np.array([(dz * (t[:, m][on] - mean(t[:, m])[block[on]])).sum() / (dz**2).sum() * 1000 for m in range(t.shape[1])])


def main(store):
    f = fetch(BRITAIN, "open", store).fields
    r, c = np.nonzero(np.isfinite(f["tas"]).all(-1) & (np.nan_to_num(f["land_fraction"]) > 0.9))
    z, t, block = f["elevation"][r, c].astype(float), f["tas"][r, c].astype(float), r // 10 * 100 + c // 10
    rough = np.bincount(block, z**2) / np.maximum(np.bincount(block), 1) - (np.bincount(block, z) / np.maximum(np.bincount(block), 1)) ** 2 > 50**2
    x, y = c + 0.5, 1230 - r - 0.5
    for name, on in (("Britain", np.ones(len(r), bool)), ("the west of Scotland, 150 to 300 km E, 550 to 850 N", (x > 150) & (x < 300) & (y > 550) & (y < 850)), ("Arran", (x > 185) & (x < 207) & (y > 619) & (y < 653))):
        on = on & rough[block]
        s = slopes(z, t, block, on)
        print(f"{name}: {on.sum():,} squares; K a km by month", s.round(1), f"year {s.mean():.2f}")
    pr = np.log(f["pr"][r, c].sum(-1).astype(float))[:, None]
    print("rain, share more a 100 m higher, Britain and west:", *(f"{np.exp(slopes(z, pr, block, on & rough[block])[0] / 10) - 1:.3f}" for on in (np.ones(len(r), bool), (x > 150) & (x < 300) & (y > 550) & (y < 850))))


if __name__ == "__main__":
    main(*sys.argv[1:])
