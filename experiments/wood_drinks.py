"""How many early bogs a closed wood could hold back (wood_drinks.yaml).

uv run python experiments/wood_drinks.py IN.npz READY.npz     READY: Arran and its ring for the parts (bog_time.py ready); two processes, some minutes"""

import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bog_set
import numpy as np
import peat_early

from wold.engine import Engine
from wold.history import nation, peat
from wold.store import fetch

TAKE, PLAIN_CANOPY = nation.take, Engine._canopy
END, CATCH, LATE = 9_700, 0.3, 11_000
ARMS = {  # by wold's own rule or not; more rain caught than on open ground; more breathed, of what the air asks; from when
    "open": (False, 0, 0, peat.START),
    "wood, wold's own": (True, 0, 0, peat.START),
    "wood, on top": (False, CATCH, 0, peat.START),
    "wood from 11,000": (False, CATCH, 0, LATE),
    "pine": (False, 0.24, 0.18, peat.START),
    "pine, less caught": (False, 0.16, 0.18, peat.START),
    "pine from 11,000": (False, 0.24, 0.18, LATE),
}
TOLD = (11_500, 11_000, 10_500, 9_700)


def crowned(self):
    """Closed crowns everywhere, by wold's own rule."""
    caught, demand = PLAIN_CANOPY(self)
    return caught * 0 + CATCH, demand


def one(args):
    path, s, arm, kind = args
    own, catch, breathe, since = ARMS[arm]
    Engine._canopy = crowned if own else PLAIN_CANOPY
    peat.range = lambda *a: range(a[0], END, a[2]) if len(a) == 3 else range(*a)  # the first two thousand years alone
    if kind == "parts":

        def take(z, k):
            p, at = TAKE(z, k)
            return p, lambda age: dried(at(age), (catch, breathe) if age <= since else (0, 0))

        nation.take = take
        z = np.load(path)
        k = {n[2:]: z[n][s] for n in z.files if n.startswith("b_")}
        many = k["way"].shape[1]
        peat_early.peat.bogs = functools.partial(bog_set.PLAIN, by_plant=True)
        on = k["there"].ravel()
        out = np.zeros((len(on), (peat.START - END) // 100), "f4")
        got = peat_early.one((path, np.repeat(s, many)[on], None, bog_set.SIDE, bog_set.CLOGS, np.repeat(k["clayey"], many)[on], np.stack([k["way"].ravel(), k["tan"].ravel()], 1)[on], k["tight"].ravel()[on]))
        out[on] = got[1].T
        return out.reshape(len(s), many, -1)
    with np.load(path) as z:
        p, at = TAKE(z, s)
    peat.Engine = Engine
    bog, _ = peat.bogs(p, lambda age: dried({v: a[:1] if v == "pet" else a for v, a in at(age).items()}, (catch, breathe) if age <= since else (0, 0)), 1, **nation.month(20), washes=3.0)
    return bog[:, 0].T[:, None]


def dried(k, more):
    return k | {"pr": k["pr"] * (1 - more[0]), "pet": k["pet"] * (1 + more[1])}


def main(path, ready):
    z, rng, t = np.load(path), np.random.default_rng(0), time.time()
    x, y, tight = z["at"][:, 1] + 0.5, 1230 - z["at"][:, 0] - 0.5, z["p_tight"][:, 0].astype(bool)
    arran = lambda x, y: (x > 185) & (x < 207) & (y > 619) & (y < 653)  # noqa: E731
    high = fetch((0, 0, 660_000, 1_230_000), "open", Path(path).parents[1] / "gb-68f4a91/natural").fields["elevation"][z["at"][:, 0], z["at"][:, 1]]
    draw = lambda q: np.sort(rng.choice(np.flatnonzero(q & tight), 400, replace=False))  # noqa: E731
    r = np.load(ready)["at"]
    sets = {"Arran, whole squares": (path, np.flatnonzero(arran(x, y) & tight), "whole"), "the north": (path, draw(y > 680), "whole"), "hills to the south": (path, draw((y < 680) & (high > 200) & ~arran(x, y)), "whole"),
            "Arran, in parts": (ready, np.flatnonzero(arran(r[:, 1] + 0.5, 1230 - r[:, 0] - 0.5))[::3], "parts")}  # fmt: skip
    ages = peat.START - 100 * np.arange(1, (peat.START - END) // 100 + 1)
    for name, (file, s, kind) in sets.items():
        f = np.load(file)
        p, at = TAKE(f, s)
        k = at(LATE)
        rain, pet = k["pr"], k["pet"][0]
        own = np.maximum(pet, CATCH * rain).sum(-1) - pet.sum(-1)
        print(f"{name}: {len(s)} squares; at {LATE:,} years ago rain {np.median(rain.sum(-1)):.0f} mm a year, grass takes {np.median(pet.sum(-1)):.0f}, spare {np.median((rain - pet).sum(-1)):.0f}; a wood takes {np.median(own):.0f} more by wold's own rule, {np.median(CATCH * rain.sum(-1)):.0f} on top")
        with ProcessPoolExecutor(2) as pool:
            for arm in ARMS:
                got = np.concatenate(list(pool.map(one, [(file, c, arm, kind) for c in np.array_split(s, 6)])))
                begun = np.maximum.accumulate(got, -1) >= peat.BOG_M
                print(f"  {arm:18s} bog by", {int(a): round(float(begun[..., np.argmin(abs(ages - a))].mean()), 2) for a in TOLD}, flush=True)
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
