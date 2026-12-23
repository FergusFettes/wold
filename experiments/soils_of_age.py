"""wold's soil chemistry against soils of known age (soils_of_age.yaml).

uv run python experiments/soils_of_age.py     seconds"""

import numpy as np

from wold.engine.chemistry import Chemistry
from wold.engine.core import Places

# pH in CaCl2 by age, upper horizon: Musso et al. 2022, table 1
SEEN = {"Sustenpass": {30: (6.1,), 160: (4.7, 5.5), 3000: (4.6, 5.0), 10_000: (3.4, 3.6)},
        "Klausenpass": {110: (7.7, 7.8), 160: (7.3, 7.5), 4900: (5.8, 4.5), 13_500: (5.9, 6.6)}}
SITES = {  # rock, cover, texture, mean degC, rain m, water leaving m, carbonate share
    "Sustenpass": ("gneiss_migmatite", "till", "loamy_sand", 1.0, 1.85, 1.55, 0.0),
    "Klausenpass": ("limestone", "till", "sandy_loam", 2.0, 2.0, 1.7, 0.55),
    "Glen Feshie": ("metamorphic_psammite_quartzite", "river_terrace", "loamy_sand", 6.0, 0.9, 0.6, 0.0),
    "Glen Feshie, dry": ("metamorphic_psammite_quartzite", "river_terrace", "loamy_sand", 6.0, 0.6, 0.3, 0.0),
    "Glen Feshie, wet": ("metamorphic_psammite_quartzite", "river_terrace", "loamy_sand", 6.0, 1.2, 0.9, 0.0)}


def feshie(t):
    return 3.372 + 22.612 * np.exp(-0.0007365 * np.asarray(t, float))


def soils(sites=SITES, stones=0.0):
    """One chemistry for all sites. `stones`: the share of the ground that holds and gives nothing."""
    n, one = len(sites), np.ones((len(sites), 1))
    rock, cover, tex, tas, rain, out, lime = zip(*sites.values(), strict=True)
    p = Places(list(sites), ["all"], one, 0.5 * one, one, 0 * one, np.array(tex)[:, None])
    c = Chemistry(p, list(rock), list(cover), np.array(tas), np.array([0.08]), np.repeat(np.array(lime)[:, None], 2, 1))
    if stones:
        c.cec *= 1 - stones
        c.weather *= 1 - stones
        for v in c.state.values():
            v *= 1 - stones if v.ndim == 4 else 1
    return c, np.array(rain)[None], np.broadcast_to(np.array(out)[None, :, None, None], (1, n, 1, 2)).copy()


def follow(stones=0.0, years=13_500):
    c, rain, drain = soils(stones=stones)
    ages = sorted({a for s in SEEN.values() for a in s} | {80, 200, 500, 1000, 2000, 5000, 10_000})
    ph, wet, base, lime = {}, {}, {}, np.full(len(SITES), np.nan)
    for y in range(1, years + 1):
        c.year(rain, drain, steps=2 if y < 200 else 1)
        lime[np.isnan(lime) & (c.state["carbonate"][0, :, 0, 0] <= 0)] = y
        if y in ages:
            ph[y], wet[y], base[y] = c.measured("cacl2")[0, :, 0, 0], c.measured()[0, :, 0, 0], 100 * c.base_saturation[0, :, 0, 0]
    return ph, wet, base, lime


if __name__ == "__main__":
    for stones in (0.0, 0.65):
        ph, wet, base, lime = follow(stones)
        print(f"\nstones {stones:.0%}")
        miss = []
        for j, (name, by) in enumerate(SEEN.items()):
            for age, seen in by.items():
                miss += [ph[age][j] - v for v in seen]
                print(f"  {name:12s} {age:6d} years: wold in CaCl2 {ph[age][j]:.1f}, in water {wet[age][j]:.1f}, seen in CaCl2 {seen}")
        print(f"  miss: middle {np.median(np.abs(miss)):.2f}, mean {np.mean(miss):+.2f} | lime gone from Klausenpass's top after {lime[1]:.0f} years")
        for j in (2, 3, 4):
            print(f"  {list(SITES)[j]:17s}", *(f"{a}: {base[a][j]:.0f}/{feshie(a):.0f}" for a in (80, 200, 500, 1000, 2000, 5000, 10_000)), "% wold/curve")
