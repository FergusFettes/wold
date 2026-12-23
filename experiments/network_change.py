"""Where two national networks send water to different places (river_arrows.yaml).

uv run python experiments/network_change.py OLD NEW     about half a minute; the largest first"""

import sys

import numpy as np

from wold.rivers import RES, Network

LEAST_KM2, LEAST_SHARE = 20.0, 0.05


def outlets(n) -> np.ndarray:
    """The last pixel each channel pixel drains to; pixels lie upstream first."""
    end = np.arange(n.cell.size)
    for i in range(n.cell.size - 1, -1, -1):
        if n.down[i] >= 0:
            end[i] = end[n.down[i]]
    return end


def main(old: str, new: str) -> None:
    a, b = Network.load(old), Network.load(new)
    x0, _, x1, y1 = a.bounds
    nx = round((x1 - x0) / RES)
    xy = lambda c: (int(x0 + (c % nx + 0.5) * RES), int(y1 - (c // nx + 0.5) * RES))  # noqa: E731
    both, i, j = np.intersect1d(a.cell, b.cell, return_indices=True)
    gain = b.area_km2[j].astype(float) - a.area_km2[i]
    big = (np.abs(gain) >= LEAST_KM2) & (np.abs(gain) >= LEAST_SHARE * np.minimum(a.area_km2[i], b.area_km2[j]))
    print(f"{both.size} pixels in both; {big.sum()} changed by {LEAST_KM2:g} km2 and {LEAST_SHARE:.0%}")
    # A changed pixel starts a run where the pixel above it on neither network changed by nearly as much.
    at = np.full(a.cell.size, 0.0)
    at[i] = gain
    above = np.zeros(a.cell.size)
    d = a.down
    ok = d >= 0
    same = np.where(ok, np.sign(at) == np.sign(at[np.maximum(d, 0)]), False)
    np.maximum.at(above, d[ok & same], np.abs(at[ok & same]))
    head = big & (above[i] < 0.5 * np.abs(gain))
    ea, eb = a.cell[outlets(a)][i], b.cell[outlets(b)][j]
    rows = [(abs(gain[k]), gain[k], a.area_km2[i[k]], both[k], ea[k], eb[k]) for k in np.flatnonzero(head)]
    rows.sort(reverse=True)
    print(f"{len(rows)} places where it begins: change km2, area before, place, mouth before, mouth after")
    for _, g, before, c, p, q in rows:
        print(f"{g:+8.0f} {before:8.0f}  {xy(c)}  {xy(p)}  {xy(q) if q != p else 'same'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
