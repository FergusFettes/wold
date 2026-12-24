"""Time and error of cheaper water in a peat run, against twenty steps a month everywhere (peat_speed.yaml).

uv run python experiments/peat_speed.py IN.npz SQUARES SHED_REFERENCE.npy|- '{"free_steps": 1}' ..."""

import json
import os
import sys
import time

import numpy as np
from peat_nation import take

from wold.engine.core import STEPS
from wold.history.peat import BOG_M, bogs


def main(source: str, squares: str, kept: str, *settings: str) -> None:
    """`kept` holds the depths of an earlier engine; `-` compares with the first setting instead."""
    z = np.load(source)
    some = np.sort(np.random.default_rng(3).permutation(len(z["at"]))[: int(squares)])
    p, climate = take(z, some)
    truth = np.load(kept) if os.path.exists(kept) else None
    bogs(p, climate, 2, every=5000, years=1)
    for how in settings:
        engine = json.loads(how)
        if "steps" in engine:
            engine["steps"] = STEPS | {"detailed": engine["steps"]}
        at = time.process_time()
        depth = bogs(p, climate, 2, **engine)[0]
        at = time.process_time() - at
        if truth is None:
            truth = depth
            if kept != "-":
                np.save(kept, depth)
        now, was = depth[-1] >= BOG_M, truth[-1] >= BOG_M
        both, first = now & was, [np.argmax(d >= BOG_M, 0) for d in (depth, truth)]
        off = depth[-1][both] / truth[-1][both] - 1
        print(f"{how}: {at:.1f} processor seconds; bogs {np.round(100 * now.mean(1), 2)} % for {np.round(100 * was.mean(1), 2)}, alike {np.mean(now == was):.2%}; "
              f"depth {np.median(off):+.1%} in the middle, nine in ten within {np.quantile(abs(off), 0.9):.1%}, worst {abs(off).max():.1%}; "
              f"start moved in {np.mean((first[0] != first[1])[both]):.1%}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
