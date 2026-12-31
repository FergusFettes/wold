"""The ground a run through history starts from: bare mineral soil in one flat piece a square, by what the guard lets through."""

import numpy as np
from scipy.spatial import cKDTree

from ..engine import Places
from ..engine.params import COVER_TEXTURE, ROCK_TEXTURE
from ..grid import YEAR_DAYS
from ..sources.ground import BEDROCK, SUPERFICIAL, transmissivity
from .guard import before
from .peat import SOIL_M

LINES_ACROSS, LINES_M = 13_200, 50  # the grid of the national river lines


def to_channel(lines, at: np.ndarray) -> np.ndarray:
    """Mean distance, m, from 25 points of each square kilometre (row and column of the national grid) to the nearest channel of the river lines `lines`. Rivers
    are today's, a debt of the runs through history."""
    with np.load(lines) as z:
        r, c = np.divmod(z["cell"], LINES_ACROSS)
    k = np.arange(100, 1000, 200)
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    points = np.stack([(at[:, 1, None] * 1000 + dx).ravel(), (at[:, 0, None] * 1000 + dy).ravel()], 1)
    return cKDTree(np.stack([c * LINES_M + LINES_M / 2, r * LINES_M + LINES_M / 2], 1)).query(points)[0].reshape(len(at), -1).mean(1)


def places(store, r, c, lines, pet=None):
    """Places for the squares at rows `r` and columns `c` of the national `store`, and their climate today. Ground drains too
    slowly for its rain, `tight`, where rock or drift cannot carry the year's spare rain away down its slope: not `engine.held.held_up`, which asks if the subsoil holds it up. `pet`: evaporation, (squares, 12), to reckon that by, if not the store's."""
    f = before(store)
    k = {v: f[v][r, c].astype(float) for v in ("tas", "pr", "pet")}
    bed, sup = (np.nan_to_num(f[v][r, c]).astype(int) for v in ("bedrock_class", "superficial_class"))
    tex = np.array([COVER_TEXTURE.get(SUPERFICIAL[s]) or ROCK_TEXTURE[BEDROCK[b]] for s, b in zip(sup, bed, strict=True)])[:, None]
    far, tan, one = to_channel(lines, np.c_[r, c]), np.tan(np.radians(f["slope"][r, c].astype(float))), np.ones((len(r), 1))
    spare = (k["pr"].sum(-1) - (k["pet"] if pet is None else pet).sum(-1)) / YEAR_DAYS / 1000
    tight = transmissivity({"bedrock_class": bed, "superficial_class": sup}) * tan / (2 * far) < spare
    return Places([f"{a}_{b}" for a, b in zip(r, c, strict=True)], ["lower_slope"], one, one * SOIL_M, one * 5.0, one * 0, tex,
                  bog=np.zeros(len(r), bool), to_channel=far, slope=tan[:, None], tight=tight[:, None]), k
