"""wold's 50-year gust at Quine's five masts, and at the height of the stands whose loss was measured below them.

uv run python experiments/storm_masts.py

Quine 2001 (thesis, Edinburgh): masts in table 4.1, 50-year gust in table 4.11, stands in table 3.2, area windthrown in table 5.9. The masts stand on
'well-exposed' ground; he notes (4.2.5.2) that they are more exposed than the stands. The map allows for height and not for shelter."""

import numpy as np
from storm_loss import chance

from wold.engine import storm

SITES = {  # mast east, north, height; measured 50-year gust; stands' lowest and highest height; share windthrown by about age 46, %
    "Glentrool": (228800, 589500, 411, 47.8, (150, 170), 23.0),
    "Carradale": (173500, 632500, 374, 45.7, (130, 205), 16.5),
    "Kielder": (359000, 587500, 479, 42.0, (245, 300), 8.9),
    "Cwm Berwyn": (277100, 259500, 448, 40.7, (440, 485), 7.3),
    "Rosarie": (333500, 844800, 330, 36.8, (290, 340), 9.5),
}
P = (np.arange(200_000) + 0.5) / 200_000

if __name__ == "__main__":
    print("site        mast, m   measured   map    map/measured   stands, m   map there   measured loss, % a year   rule at a = 0, 0.25, 0.5, 0.75, 1")
    for name, (x, y, z, seen, stands, lost) in SITES.items():
        at = lambda h: float(storm.fifty_year_gust_by_altitude(np.array([x]), np.array([y]), np.array([float(h)]))[0])  # noqa: B023, E731
        line = f"{name:11s} {z:6d} {seen:10.1f} {at(z):7.1f} {at(z) / seen:10.2f}"
        rule = lambda g: "  ".join(f"{100 * chance(storm.gust(g, P), g, a).mean():.2f}" for a in (0, 0.25, 0.5, 0.75, 1))  # noqa: E731
        g = at(np.mean(stands))
        print(line + f" {stands[0]:9d}-{stands[1]} {g:9.1f} {lost / 26:18.2f}              " + rule(g))
        g *= seen / at(z)  # the map's error at the mast, taken off at the stands too
        print(f"{'':52s} corrected {g:6.1f} {'':32s} " + rule(g))
