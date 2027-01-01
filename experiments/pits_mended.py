"""The wet pits' mean peat, read again with unsampled ground over a first sample of peat counted as peat (walk, pits_share.py). After the look; changes no verdict.

Same paths as pits_scots.py. uv run --with scikit-learn python experiments/pits_mended.py OWN"""

import json
import sys
from pathlib import Path

import numpy as np
import pits_scots as ps
import pits_share as sh

own = Path(sys.argv[1])
p = np.load(own / "pits.npz")
ids, free = p["now"].tolist(), p["free"]
got = ps.pits(json.loads((own / "pits-raw.json").read_text()), ids)
for text, least in (("main", 600), ("from 35 % organic", 350)):
    was = np.array(
        [
            ps.peat(got[j], text if text == "main" else "peat from 35 % organic")[0]
            for j in ids
        ]
    )
    raw = np.array([sh.walk(ps.kinds(got[j], least))[1] for j in ids], float)
    now = np.where(raw < ps.THIN, 0, np.minimum(raw, ps.CUT))
    print(
        f"  {text}: {(now != was).sum()} pits change, {((was == 0) & (now > 0)).sum()} of them called bare before"
    )
    for k, v in (("frozen", was), ("mended after the look", now)):
        e = [
            (
                np.average(x, weights=free),
                *np.quantile(
                    ps.again(x, free, p["at"], np.random.default_rng(2)), (0.05, 0.95)
                ),
            )
            for x in (v, 100.0 * (v >= 10), 100.0 * (v >= 100))
        ]
        print(
            f"    {k}: "
            + "; ".join(
                f"{t} {a:.1f} ({b:.1f} to {c:.1f})"
                for t, (a, b, c) in zip(
                    ("mean, cm", "10 cm or more, %", "a metre, %"), e, strict=True
                )
            )
        )
