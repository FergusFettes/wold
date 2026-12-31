"""The layers a run through history may read. Everything it should arrive at by itself is refused: today's peat, soil, silt and floodplain."""

import numpy as np

from ..sources.ground import SUPERFICIAL
from ..store import fetch

BRITAIN = [0, 0, 660_000, 1_230_000]
MAY = {"tas", "pr", "pet", "pet_hargreaves", "pet_sun", "dtr", "rsds", "bedrock_class", "superficial_class", "slope", "aspect", "land_fraction", "hill_lift[class]"}
LAID = ("peat", "alluvium", "marine_estuarine")  # laid since the ice


class Before(dict):
    """A store's fields with what was laid since the ice taken off the map of drift, and an error for any other layer."""

    def __init__(self, fields):
        super().__init__({k: v for k, v in fields.items() if k in MAY})
        if "superficial_class" in self:
            drift = np.nan_to_num(self["superficial_class"]).astype(int)
            self["superficial_class"] = np.where(np.isin(drift, [SUPERFICIAL.index(v) for v in LAID]), 0, drift)

    def __missing__(self, layer):
        raise KeyError(f"a run through history may not read {layer!r}: it is what the run should arrive at, or is cut from it")

    def get(self, layer, default=None):
        return self[layer]


def before(store) -> Before:
    return Before(fetch(BRITAIN, "open", store).fields)
