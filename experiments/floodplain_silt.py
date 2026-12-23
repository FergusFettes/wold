"""How well the floodplain of two stores fits the river silt of the geology map, by 1 km square (store_recut.yaml).

uv run python experiments/floodplain_silt.py OLD NEW     under a minute"""

import sys

import numpy as np

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL, bgs625k
from wold.store import fetch

BOX = (0, 0, 660_000, 1_230_000)


def main(old: str, new: str) -> None:
    raw, silt, tide = Raw.default(download=False), np.zeros((1230, 660)), np.zeros((1230, 660))
    for top in range(0, 1230, 205):  # 100 m pixels
        s = bgs625k(raw, Grid("EPSG:27700", 100, 0, 1_230_000 - (top + 205) * 1000, 660_000, 1_230_000 - top * 1000))["superficial_class"]
        for out, names in ((silt, ("alluvium",)), (tide, ("tidal", "marine"))):
            on = np.isin(s, [i for i, n in enumerate(SUPERFICIAL) if any(k in n for k in names)])
            out[top : top + 205] = on.reshape(205, 10, 660, 10).mean((1, 3))
    a, b = (np.nan_to_num(fetch(BOX, root=r).fields["site_fraction[class]"].astype(float)) for r in (old, new))
    land = (a.sum(-1) > 0.5) & (a[..., 0] < 0.5)
    places = {"Britain": (0, 0, 660, 1230), "Fens": (510, 270, 580, 350), "Humber and Trent": (440, 370, 540, 470), "Lancashire": (330, 370, 400, 480), "Somerset": (320, 120, 360, 165), "Thames": (400, 160, 600, 220)}
    for name, (x0, y0, x1, y1) in places.items():
        w = np.s_[1230 - y1 : 1230 - y0, x0:x1]
        on, s, t = land[w], silt[w][land[w]], np.clip(silt[w] + tide[w], 0, 1)[land[w]]
        print(f"{name:18s} river silt {s.mean():5.1%}, with tidal {t.mean():5.1%}")
        for k, v in (("old", a), ("new", b)):
            f = v[w][..., 2][on]
            print(f"   {k}  floodplain {f.mean():5.1%}  silt on it {np.minimum(f, s).sum() / s.sum():5.1%}  of it silt {np.minimum(f, s).sum() / f.sum():5.1%}"
                  f"  with tidal {np.minimum(f, t).sum() / t.sum():5.1%} {np.minimum(f, t).sum() / f.sum():5.1%}  correlation {np.corrcoef(f, s)[0, 1]:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
