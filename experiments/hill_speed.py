"""Water over a layer in hill soil at speeds by texture and as measured (hill_speed.yaml).

uv run python experiments/hill_speed.py OUT      OUT: the folder of stores; a minute"""

import math
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from wold.engine import Engine
from wold.engine.core import _look
from wold.engine.site import parted, read_cells
from wold.history.guard import BRITAIN, before
from wold.store import fetch

LEAKS = (0.04, 0.1, 0.3, 0.5, 1.0, 4.0)  # mm a day; the first and last are ends assumed, the rest leak-down-1.md
SQUARES, YEARS, LAYER_M, NEAR_M = 3000, 6, 0.3, 0.1


def svartberget(deep):
    """Mean speed, m a day, through soil `deep` m thick: 8.6 to 0.1 m, then ten times slower each 0.45 m."""
    deep = np.maximum(deep, 0.1)
    return (0.86 + 8.6 * 0.45 / math.log(10) * (1 - 10 ** (-(deep - 0.1) / 0.45))) / deep


SPEED = {"texture": None, "Maesnant": lambda deep: 0.81 + 0 * deep, "Svartberget": svartberget}


def slope() -> None:
    far, tan, rain = 60.0, 8 / 120, 0.325 / 2 / 183
    print(f"Swedish slope, June to November, {1000 * rain:.2f} mm a day; mean depth to water, m, layer at 0.5, 1 and 2 m; measured some 0.70")
    for name, k in (SPEED | {"texture": lambda d: float(_look(np.array([["sandy_loam"]]), (2, 3))[0, 0, 0]) / 1000}).items():
        out = []
        for d in (0.5, 1.0, 2.0):
            out.append(max(d - rain / (float(k(d)) * (math.pi**2 * d / (4 * far**2) + tan / (2 * far))), 0.0))
        print(f"  {name}: " + ", ".join(f"{v:.2f}" for v in out))


def slab(speed):
    def _slab(p, deep):
        k, sy = np.moveaxis(_look(p.texture, (2, 3)), -1, 0)
        k = k / 1000 if speed is None else speed(deep)
        far = np.where(np.asarray(p.to_channel, float) > 0, p.to_channel, 1.0)[..., None]
        return {"held_yield": sy, "seep_days": sy / (k * (math.pi**2 * np.maximum(deep, 1e-6) / (4 * far**2) + p.slope / (2 * far)))}

    return staticmethod(_slab)


def hills(out: str) -> None:
    store = f"{out}/gb-68f4a91/natural"
    f, old, way = fetch(BRITAIN, "open", store).fields, before(store), np.load(f"{out}/burns/ways-29e2a945.npz")["mapped"]
    ok = np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1) & (np.nansum(f["site_fraction[class]"][..., 3:], -1) > 0.5) & (f["elevation"] >= 200) & (np.nan_to_num(old["superficial_class"]) == 0) & (way > 0)
    at = np.argwhere(ok)
    at = at[np.random.default_rng(0).permutation(len(at))[:SQUARES]]
    p, g = read_cells(store, BRITAIN, at[:, 0], at[:, 1])
    deg = f["slope"][at[:, 0], at[:, 1]].astype(float)
    p = replace(p, to_channel=way[at[:, 0], at[:, 1]].astype(float), slope=np.tan(np.radians(deg))[:, None])
    y, n = {k: g[k].astype(float)[None] for k in ("tas", "pr", "pet")}, p.area.shape[1]
    bands = [(a, b, (deg >= a) & (deg < b)) for a, b in ((0, 3), (3, 6), (6, 11), (11, 90))]
    print(f"{len(at)} hill squares, held ground; share wet over the layer, January and July, by slope {[f'{a} to {b}' for a, b, _ in bands]}, {[int(q.sum()) for *_, q in bands]} squares")
    for leak in LEAKS:
        held = parted(p, [(np.full(len(at), 0.5), LAYER_M, leak)])
        for name, speed in SPEED.items():
            with patch.object(Engine, "_slab", slab(speed)):
                e = Engine(held, ["detailed"], ["simple"], ["off"], cover="grass")
                for _ in range(YEARS):
                    got = e.year(y)
            area = held.area[:, n + 3 :]
            wet = got["water_depth"][0, :, n + 3 :] <= LAYER_M
            near = got["water_depth"][0, :, n + 3 :] <= NEAR_M
            roots = np.nansum(area * got["wetness"][0, :, n + 3 :], 1) / np.maximum(area.sum(1), 1e-9)
            share = lambda m, q, v: (area[q] * v[q][..., m]).sum() / area[q].sum()  # noqa: E731
            print(f"  leak {leak} mm a day, {name}: January " + ", ".join(f"{share(0, q, wet):.2f}" for *_, q in bands) + "; July " + ", ".join(f"{share(6, q, wet):.2f}" for *_, q in bands) + f"; within {NEAR_M} m, January " + ", ".join(f"{share(0, q, near):.2f}" for *_, q in bands) + ", April " + ", ".join(f"{share(3, q, near):.2f}" for *_, q in bands) + "; roots under water, growing season " + ", ".join(f"{roots[q].mean():.2f}" for *_, q in bands))


if __name__ == "__main__":
    slope()
    hills(sys.argv[1])
