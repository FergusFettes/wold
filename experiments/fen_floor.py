"""The ground of the Fens before their peat and silt, read off a printed map (fen_floor.yaml).

uv run --with pillow python experiments/fen_floor.py PICTURE STORE OUT.npz     Payne et al. 2025, Antiquity, figure 4, CC BY 4.0; under a minute"""

import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from wold.store import fetch

GROUND = [(-16, -12), (-12, -9), (-9, -7), (-7, -5), (-5, -3), (-3, -2), (-2, -1), (-1, 0), (0, 0), (0, 1), (1, 2), (2, 3), (3, 5), (5, 7), (7, 10), (10, 12),
          (12, 16), (16, 21), (21, 31), (31, 81)]  # fmt: skip
THICK = [(0.1, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 1.5), (1.5, 1.6), (1.6, 1.8), (1.8, 2), (2, 2.2), (2.2, 2.5), (2.5, 2.8), (2.8, 3.2),
         (3.2, 3.6), (3.6, 3.9), (3.9, 4.3), (4.3, 4.8), (4.8, 6), (6, 7.7), (7.7, 15.2)]  # fmt: skip
SMALL = 3162 / 1270  # the picture was measured by eye on a copy 1270 wide
PANEL = {"ground": (30, 25), "thick": (650, 645)}  # the panel's left edge and its legend's, on that copy
WASH = (500_000, 260_000, 580_000, 380_000)


def read(img, left, legend):
    """Class at each pixel of a panel, NaN outside the map."""
    x = round((legend + 12) * SMALL)
    keys = np.array([np.median(img[round((489.5 + k * 15.27) * SMALL) + np.arange(-4, 5)][:, x - 6:x + 7].reshape(-1, 3), 0) for k in range(20)])
    box = img[round(12 * SMALL):round(792 * SMALL), round(left * SMALL):round((left + 585) * SMALL)].astype(float)
    far = np.stack([np.abs(box - k).sum(-1) for k in keys])
    near, best = far.min(0), far.argmin(0)
    middle = best.astype(float)
    middle[near > 30] = np.nan
    yy, xx = np.mgrid[: box.shape[0], : box.shape[1]]
    middle[(yy > 455 * SMALL) & (xx < (95 + legend - left) * SMALL) | (yy < 70 * SMALL) & (xx > 175 * SMALL)] = np.nan  # legend and title
    return middle, keys


def main(picture: str, store: str, out: str) -> None:
    img = np.asarray(Image.open(picture).convert("RGB")).astype(int)
    (a, ka), (b, kb) = (read(img, *PANEL[k]) for k in ("ground", "thick"))
    print("legend steps apart, least:", min(np.abs(ka[i] - ka[j]).sum() for i in range(20) for j in range(i)), min(np.abs(kb[i] - kb[j]).sum() for i in range(20) for j in range(i)))
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields["elevation"]
    e, n = np.meshgrid(np.arange(WASH[0], WASH[2], 1000) + 500, np.arange(WASH[3], WASH[1], -1000) - 500)
    today = f[1229 - n // 1000, e // 1000]
    full = [distance_transform_edt(np.isnan(v), return_distances=True, return_indices=True) for v in (a, b)]

    def on(k, v, p):
        r, c = np.rint((p[2] - n) / p[0]).astype(int), np.rint((e - p[1]) / p[0]).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < v.shape[0]) & (c < v.shape[1])
        r, c = np.clip(r, 0, v.shape[0] - 1), np.clip(c, 0, v.shape[1] - 1)
        gap, (ri, ci) = full[k]
        ok &= gap[r, c] < 6  # over the lines between hexagons, not over the sea
        return np.where(ok, v[ri[r, c], ci[r, c]], np.nan)

    def bounds(p):
        """Lowest and highest old ground by the first panel, and by today's ground less the second."""
        i, j = on(0, a, p), on(1, b, p)
        k = np.isfinite(i + j)
        g, t = np.array(GROUND, float)[np.where(k, i, 0).astype(int)], np.array(THICK)[np.where(k, j, 0).astype(int)]
        return k & np.isfinite(today), g[..., 0], g[..., 1], today - t[..., 1], today - t[..., 0]

    def apart(p):
        """How far the two ranges are from touching, m."""
        k, lo, hi, lo2, hi2 = bounds(p)
        return k, np.maximum(np.maximum(lo - hi2, lo2 - hi), 0)

    def miss(p):
        k, d = apart(p)
        return np.minimum(d[k], 10).mean() if k.sum() > 4000 else 10.0

    tries = sorted((miss((m, x, y)), m, x, y) for m in np.arange(56, 76, 2.0) for x in range(480_000, 505_001, 2500) for y in range(370_000, 395_001, 2500))[:5]
    ends = [minimize(miss, t[1:], method="Nelder-Mead", options=dict(initial_simplex=np.array(t[1:]) + [[0, 0, 0], [1, 0, 0], [0, 1500, 0], [0, 0, 1500]])) for t in tries]
    p = min(ends, key=lambda q: q.fun).x
    print("starts end at", *(f"{q.fun:.2f} m: {q.x[0]:.1f} {q.x[1]:.0f} {q.x[2]:.0f};" for q in ends))
    k, lo, hi, lo2, hi2 = bounds(p)
    d = apart(p)[1]
    for t, s in (("all", k), ("under 5 m today", k & (today < 5))):
        print(f"  {t}: {s.sum()} squares; the two panels and today's ground agree in {(d[s] == 0).mean():.0%}, within 1 m in {(d[s] < 1).mean():.0%}, 2 m in {(d[s] < 2).mean():.0%}")
    for dx, dy in ((5000, 0), (-5000, 0), (0, 5000), (0, -5000)):
        q = apart(p + [0, dx, dy])
        print(f"  moved {dx / 1000:+.0f} km east, {dy / 1000:+.0f} north: agree in {(q[1][q[0] & (today < 5)] == 0).mean():.0%} under 5 m, {(q[1][q[0]] == 0).mean():.0%} in all")
    under, over = np.maximum(lo, lo2), np.minimum(hi, hi2)
    old = np.where(k, np.where(d > 0, np.clip((lo2 + hi2) / 2, lo, hi), (under + over) / 2), np.nan)
    wide = np.where(d > 0, d, (over - under) / 2)
    low = k & (today < 5)
    print(f"  old ground under 5 m today: known to {np.median(wide[low]):.1f} m either side at the middle, {np.percentile(wide[low], 90):.1f} at nine in ten")
    np.savez_compressed(out, east=e[0], north=n[:, 0], ground=old.astype("float32"), known_to=wide.astype("float32"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
