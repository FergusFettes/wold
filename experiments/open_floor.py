"""The open floor under floodplains (gravel_floor.yaml, frozen) for any set of places: what the soil lets through and how far under the plain the ground water stands."""

import numpy as np
import stream
from flood_winters import basin

from wold import rivers
from wold.engine.params import TEXTURES
from wold.engine.stream import lag, under_plain
from wold.store import fetch, load_manifest

BANKFULL = 7.7, 3.2  # times the mean flow, in basins without chalk and of chalk (bankfull_ratio.py)
PERMEABLE = {"chalk", "limestone", "sandstone", "conglomerate_breccia", "unconsolidated_tertiary"}, {"glaciofluvial_sand_gravel", "river_terrace"}  # rocks, covers


def permeable(rock: str, cover: str) -> bool:
    return rock in PERMEABLE[0] or cover in PERMEABLE[1]


def open_floor(lines, points, places, rocks, covers, flows) -> tuple[np.ndarray, np.ndarray]:
    """`through` (places, habitats), mm a day, and `head` (recorded years and the average one, places, 12), m, infinite where the floor is shut.
    `flows`: what each place's stream carries, the same shape as `head`. `points`: name, x, y."""
    net, h = rivers.Network.load(lines), places.habitats.index("floodplain")
    row, col = np.divmod(net.cell, net.shape[1])
    side = round(1000 / rivers.RES)
    t = fetch(load_manifest(stream.NATION, "open")["bounds"], "open", stream.NATION).fields
    group = rivers.waiting_rock(t["bedrock_class"], t["superficial_class"])
    through, head = np.zeros(places.area.shape), np.full(flows.shape, np.inf)
    for j, (name, x, y) in enumerate(points):
        if places.area[j, h] <= 0 or not permeable(str(rocks[j]), str(covers[j])):
            continue
        here = np.flatnonzero((row // side == int((net.bounds[3] - y) // 1000)) & (col // side == int((x - net.bounds[0]) // 1000)))
        if not here.size:
            print(f"open floor: no river in the square of {name}, its floor stays shut", flush=True)
            continue
        at = here[net.mean[here].argmax()]
        rows, columns, km2 = basin(net, x, y)
        chalk = float(np.average(group[rows, columns] == 0, weights=km2))
        deep = float(rivers.depth(net.mean[at], net.mean[at], net.slope[at]))
        d = under_plain(flows[:-1, [j]], [deep], lag(500 * places.area[j, h]), BANKFULL[0] + (BANKFULL[1] - BANKFULL[0]) * chalk)
        head[:, j] = np.concatenate([d, d.mean(0, keepdims=True)])[:, 0]
        through[j, h] = TEXTURES[str(places.texture[j, h])][2]
        print(f"open floor: {name}, river {net.mean[at]:.2f} m3/s, basin {chalk:.0%} chalk, ground water {head[-1, j].min():.2f} to {head[-1, j].max():.2f} m under the plain", flush=True)
    return through, head
