"""How much more water a closed forest uses than grass, place by place, and how much of that is rain caught on leaves.

uv run python experiments/forest_or_grass.py --stores out/e1-river"""

import argparse
import csv
from pathlib import Path


from wold.engine import Engine
from wold.engine.site import read

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores", type=Path, required=True)
    a = ap.parse_args()
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(__file__).parent / "places.csv"))]
    p, f = read([a.stores / q[0] for q in points], points)
    average = {k: f[k][None] for k in ("tas", "pr", "pet")}
    used = {}
    for cover in ("grass", "forest", "conifer", "broadleaf"):
        e = Engine(p, ["detailed"], ["off"], ["off"], cover=cover)
        for _ in range(20):
            e.year(average)
        before = e.books.copy()
        for _ in range(10):
            e.year(average)
        used[cover] = (e.books - before)[0] / 10  # rain, caught, drawn, to the stream, edited
    print("average year, mm       rain   potential   grass uses   forest uses   of which caught   forest less grass   share of rain   to the stream: grass, forest")
    for j, q in enumerate(points):
        g, t = used["grass"][j], used["forest"][j]
        more = t[1] + t[2] - g[1] - g[2]
        print(f"{q[0]:18s} {f['pr'][j].sum():8.0f} {f['pet'][j].sum():11.0f} {g[1] + g[2]:12.0f} {t[1] + t[2]:13.0f} {t[1]:17.0f} {more:19.0f} {more / f['pr'][j].sum():15.0%} {g[3]:20.0f} {t[3]:8.0f}")
    print("\nby type of tree, mm a year: caught + drawn = used, and more than grass")
    for j, q in enumerate(points):
        print(f"{q[0]:18s} " + "   ".join(f"{c} {used[c][j][1]:4.0f} + {used[c][j][2]:4.0f} = {used[c][j][1:3].sum():4.0f} ({used[c][j][1:3].sum() - used['grass'][j][1:3].sum():+4.0f})" for c in ("forest", "conifer", "broadleaf")))
