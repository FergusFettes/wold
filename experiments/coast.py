"""Land and sea by age, and what was joined to what (coast.yaml).

uv run python experiments/coast.py STORE [OUT.npz]     WOLD_RAW_PATH set"""

import sys

import numpy as np
from scipy.ndimage import label

from wold.history.coast import coast
from wold.sources import Raw
from wold.store import fetch

BRITAIN = [0, 0, 660_000, 1_230_000]
SPOTS = {"Kent": (610, 150), "Norfolk": (610, 330), "Wight": (450, 86), "Anglesey": (240, 380), "Orkney": (335, 1010), "Lewis": (130, 935), "Mull": (155, 730), "Man": (235, 485)}  # km east and north


def main(store: str, out: str | None = None) -> None:
    f = fetch(BRITAIN, "open", store).fields
    c = coast(Raw.default(download=False), f["land_fraction"], f["elevation"])
    now, ages = (~c.sea(0) & c.britain).sum(), np.arange(0, 11_701, 100)
    seas = np.stack([c.sea(a) for a in ages])
    print(f"land today {now:,} km2")
    apart = {}
    for a, sea in zip(ages, seas, strict=True):
        parts, _ = label(~sea)
        main_ = parts[1230 - 300, 450]
        joined = {k for k, (x, y) in SPOTS.items() if parts[1229 - y, x] == main_}
        if ((parts == main_) & ~c.britain)[:, 450:].any():
            joined.add("the Continent")
        if ((parts == main_) & ~c.britain)[:, :200].any():
            joined.add("Ireland")
        for k in joined:
            apart[k] = a if k not in apart else apart[k]
        if a % 1000 == 0:
            print(f"{a:6,} years ago: land {(~sea & c.britain).sum() / now:.3f} of today's; joined to the English midlands: {', '.join(sorted(joined))}")
    print("last joined, years ago:", {k: int(v) for k, v in sorted(apart.items(), key=lambda q: q[1])})
    if out:
        np.savez_compressed(out, age=ages, sea=np.packbits(seas, axis=-1), height=c.height, britain=c.britain)


if __name__ == "__main__":
    main(*sys.argv[1:])
