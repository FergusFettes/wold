"""Whether the dry June of 9,700 years ago is the climate model's or our step's onto today's rain (june_rain.yaml).

uv run python experiments/june_rain.py STORE [raw]     WOLD_RAW_PATH set; half a minute. `raw` adds HadCM3's own months: no licence, so what it prints stays on this machine"""

import sys

import h5py
import numpy as np
from pyproj import Transformer

from wold.history import climate as c
from wold.sources import Raw
from wold.store import fetch

SQUARES = {"chalk": (410_500, 148_500), "midland": (414_500, 272_500)}
MONTHS = {"June": 5, "July": 6, "August": 7}
AGE = 9_700
DATES = (0, 6, 7, 8, 9, 10, 11, 12)


def say(name, v, borrow=False):
    """`v`: (13,) by thousand years, mm. Its own year 0, 9,700 BP and what is between them; `borrow`: with the dates between FINE_KYR on the line."""
    then = c._between(c.fine_dates(v) if borrow else v, AGE)
    print(f"    {name:44s} {v[0]:5.1f} -> {then:5.1f} mm, ratio {then / v[0]:.2f}, difference {then - v[0]:+5.1f}; ratio by thousand years", dict(zip(DATES, (v[list(DATES)] / v[0]).round(2).tolist(), strict=True)))


def main(store, raw_too=False):
    raw = Raw.default(download=False)
    la, lo, v = c._snapshots(raw)
    rain = np.where(np.abs(np.nan_to_num(v["precipitation"], nan=1e20)) < 1e10, v["precipitation"], np.nan)
    ga, go = (a.ravel() for a in np.meshgrid(la, lo, indexing="ij"))
    has = np.isfinite(rain).all((0, 1)).ravel()
    e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(go[has], ga[has])
    with np.load("out/modern-step.npz") as g:
        col, row = g["e"][0], g["n"][:, 0]
        old, new = g["rainfall_1901"], g["rainfall_1981"]
    for name, (x, y) in SQUARES.items():
        px, py = np.array([x], float), np.array([y], float)
        k = np.hypot(e - x, n - y).argmin()
        near = rain.reshape(13, 12, -1)[:, :, has][:, :, k]
        smooth = rain.reshape(13, 12, -1)[:, :, has] @ c._weights(e, n, px, py)[:, 0]
        step = c.modern_step(raw, px, py)[1][:, 0]
        ours = {m: c.changes(px, py, raw, m)[1][:, :, 0] for m in ("hadcm3", "hadcm3_fine")}
        today = fetch((x - 500, y - 500, x + 500, y + 500), "open", store).fields["pr"].reshape(-1, 12).mean(0)
        i, j = np.abs(row - y).argmin(), np.abs(col - x).argmin()
        years = []
        for year in (*range(1901, 1931), *range(1981, 2011)):
            with h5py.File(raw.find(f"ceda/haduk-5km/rainfall/rainfall_hadukgrid_uk_5km_mon_{year}01-{year}12.nc")) as f:
                years.append(f["rainfall"][:, i, j])
        years = np.array(years, float)
        print(f"\n{name}: the release's nearest cell is {ga[has][k]:.2f} N {go[has][k]:.2f} E, {np.hypot(e - x, n - y).min() / 1e3:.0f} km off")
        if raw_too:
            with np.load(raw.find(c.BRIDGE)) as f:
                rx, ry = Transformer.from_crs(4326, 27700, always_xy=True).transform(f["longitude"], f["latitude"])
                r = np.hypot(rx - x, ry - y).argmin()
                print(f"  raw cell {f['latitude'][r]} N {f['longitude'][r]} E, {np.hypot(rx - x, ry - y).min() / 1e3:.0f} km off")
                sets = {s: (f[f"{s}/precipitation"][:, :, r], f[f"{s}/precipitation"] @ c._weights(rx, ry, px, py, c.CELL_M, np.inf)[:, 0]) for s in c.BRIDGE_SETS}
        for month, m in MONTHS.items():
            print(f"  {month}: measured {old[m, i, j]:.1f} mm in 1901-1930, {new[m, i, j]:.1f} in 1981-2010; the store's {today[m]:.1f}; a thirty-year mean is good to {years[:, m].std(ddof=1) / 30**0.5:.1f} mm; the modern step multiplies by {step[m]:.2f}")
            say("release, nearest cell", near[:, m]), say("release, smoothed as we do", smooth[:, m]), say("the same, finer dates", smooth[:, m], True)
            for a, borrow in (("hadcm3", False), ("hadcm3_fine", True)):
                s = c.fine_dates(smooth[:, m]) if borrow else smooth[:, m]
                print(f"      out of our step, {a:12s} {today[m] * c._between(ours[a][:, m], AGE):5.1f} mm; by difference {today[m] * step[m] + c._between(s, AGE) - s[0]:5.1f}; without the modern step {today[m] * c._between(ours[a][:, m], AGE) / step[m]:5.1f}")
            if raw_too:
                for s, (one, spread) in sets.items():
                    say(f"RAW {s}, nearest cell", one[:, m]), say(f"RAW {s}, spread as we do", spread[:, m])


if __name__ == "__main__":
    main(sys.argv[1], "raw" in sys.argv[2:])
