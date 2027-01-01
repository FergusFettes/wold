"""Bog by soil texture on wet hard-rock squares: the saved draws beside the maps of deep peat (bases_mark.yaml). Grows nothing.

By SCRIPT=bases_clay.py, as bases_mark.py."""

import sys
from pathlib import Path

import numpy as np


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    _, s, g, n, _, _, _ = ws.setting(prepared, rivals, out, store, countries, tenths)
    spare, cut = (g["pr"] - g["sun"])[n].sum(1), np.where(s.scots, 0.5, 0.4)[:, None]
    runs = {}
    for k in ("full-d0031", "full-d0083", "full-d0064"):
        with np.load(Path(last) / f"{k}-0.npz") as z:
            runs[k[5:]] = (z["start"][n] > 0, z["deep"][n] >= cut)
    print("mapped and drawn DEEP peat, and any bog, % of ground; hard rock, squares with a known map")
    for nation, where in (("England", s.england), ("Wales", s.wales), ("Scotland", s.scots)):
        for lo, hi in ((600, 1000), (1000, 1500), (1500, 9000)):
            for name, t in (("clay", ("clay",)), ("loams", ("clay_loam", "loam", "silt_loam")), ("sandy loam", ("sandy_loam",))):
                on = s.known & where & (g["kind"][n] == 5) & (spare >= lo) & (spare < hi) & np.isin(g["texture"][n], t)
                if on.sum() >= 20:
                    told = "; ".join(f"{k} {100 * d[on].mean():.0f} deep, {100 * b[on].mean():.0f} any" for k, (b, d) in runs.items())
                    print(f"  {nation}, {lo} to {hi} mm, {name}: {on.sum()} squares, mapped {100 * s.deep[on].mean():.0f}; {told}")
    near = g["near"][:, 4]
    for name, t in (("clay", ("clay",)), ("all else", ("clay_loam", "loam", "silt_loam", "sandy_loam", "loamy_sand", "sand"))):
        on = (near >= 0) & np.isin(g["texture"][np.maximum(near, 0)], t)
        with np.load(Path(last) / "full-d0031-0.npz") as z, np.load(Path(last) / "full-d0083-0.npz") as y:
            print(f"dated peats on {name}: {on.sum()}, with any bog on their square: d0031 {(z['start'][near[on]] > 0).any(1).mean():.0%}, d0083 {(y['start'][near[on]] > 0).any(1).mean():.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
