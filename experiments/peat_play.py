"""The national peat runs as files palimpsest plays, one an evaporation.

uv run python experiments/peat_play.py WOLD.npz HISTORY.py FOLDER [NAME "what sets this run apart"]       HISTORY.py is palimpsest's src/palimpsest/history.py"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

from wold.history.peat import BOG_M

FAULTS = ("Bogs begin too early. {own} The deepest square holds {deepest:.0f} m. Fens are grown only on today's floodplains, which are given. "
          "Their summer water is too deep under dry skies. The land lost to the sea, inland silt, lakes, cutting and draining are not in it, nor is Ireland.")
NAMES = {"warmth": "evaporation by warmth", "sun": "evaporation by sun, damp and wind"}
KINDS = {"labels": ["None", "Fen", "Raised bog", "Blanket bog", "Carr", "Marsh", "Saltmarsh"], "colours": ["#dcd9c4", "#6fa287", "#a35d6a", "#7a4a63", "#3f6f58", "#8fb7c9", "#c9a25a"], "none": 255}
FEN, BLANKET = 1, 3


LEAST_KM2 = 25


def first_bogs(z, a: int) -> list[dict]:
    """The century in which bogs first cover LEAST_KM2 of each 100 km square, at the middle of them."""
    deep = z["bog"][:, a] >= 100 * BOG_M
    north, east = (1229 - z["at"][:, 0]) + 0.5, z["at"][:, 1] + 0.5
    of, rows = (north // 100).astype(int) * 10 + (east // 100).astype(int), []
    for k in np.unique(of):
        here = np.flatnonzero(of == k)
        many = deep[:, here].sum(1)
        if many.max() < LEAST_KM2:
            continue
        t = int((many >= LEAST_KM2).argmax())
        on = here[deep[t, here]]
        near = on[np.argmin(np.hypot(north[on] - np.median(north[on]), east[on] - np.median(east[on])))]
        rows.append({"bp": int(z["age"][t]), "east": float(1000 * east[near]), "north": float(1000 * north[near]), "kind": "first bogs of a 100 km square",
                     "text": f"Bogs reach {int(many[t])} km² here, the first in this 100 km square", "km2": float(many[t])})
    return rows


OWN = {  # by the start of a run's name
    "": "Flat wet ground grows far too much.",
    "litter-": "The fens of the dry east are missing, the Fens themselves bare: litter falls only on the surface, and sedges put most of theirs under ground.",
    "sea-": "Hill bogs are too deep, 1.1 m in the middle for 0.2 to 0.8 at the probes, and the fens behind the sea begin thousands of years late and stay thin.",
    "before-": "The low ground starts below today's by what was laid on it since: read off boreholes in the Fens, their middle depths by height elsewhere, a guess. So where lowland fens lie and how deep is partly given, not found.",
}
CLIMATE = "Climate through time: Beyer, Krapp and Manica 2020, doi 10.5281/zenodo.7062281, CC BY 4.0, laid on Met Office HadUK-Grid averages"
SHORT = {"": "first run", "level-": "corrected", "litter-": "litter mended", "sea-": "sea and roots", "before-": "ground as it was"}


def main(run: str, history: str, folder: str, name: str = "", apart: str = "") -> None:
    spec = importlib.util.spec_from_file_location("history", history)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    z = np.load(run)
    land = np.zeros((1230, 660), bool)
    land[z["at"][:, 0], z["at"][:, 1]] = True
    order = np.lexsort((z["at"][:, 1], z["at"][:, 0]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    depth = {"lo": 0, "step": 0.01, "unit": "m", "max": 4, "ramp": "soil", "digits": 2, "group": "Peat and water"}
    for a, arm in enumerate(z["arms"]):
        bog, fen = (z[k][:, a][:, order] for k in ("bog", "fen"))
        kind = np.where(bog >= 100 * BOG_M, BLANKET, np.where(fen >= 100 * BOG_M, FEN, 0)).astype("u1")
        with h.Writer(Path(folder) / f"wold-peat-{name}{arm}.npz", years_bp=z["age"], land=np.broadcast_to(land, (len(z["age"]), *land.shape)), west=0, north=1_230_000, cell_m=1000,
                      title=f"wold peat, {'by sun' if arm == 'sun' else SHORT.get(name, name)}", credit=f"{NAMES[str(arm)]}{apart and ", " + apart}; wold {commit}, experiments/peat_nation.py; monthly rain swings by numpy default_rng(0), one draw of twelve a sampled year, twenty years a century, the same over all Britain; no recorded years. {CLIMATE}", faults=FAULTS.format(own=OWN.get(name, OWN[""]), deepest=max(bog.max(), fen.max()) / 100)) as w:
            w.layer(np.maximum(bog, fen), key="peat_depth", label="Peat depth", text="The deeper of bog and fen. Fen covers only the floodplain, so the mean is too high.", **depth)
            w.layer(bog, key="peat_bog", label="Bog peat, over the whole square", **depth)
            w.layer(fen, key="peat_fen", label="Fen peat, on the floodplain only", text="Fen covers only the floodplain of a square, so the mean is too high.", **depth)
            w.layer(kind, key="wetland", label="Kind of wetland", group="Peat and water", **KINDS)
            w.events(first_bogs(z, a))
        print(arm, "written")


if __name__ == "__main__":
    main(*sys.argv[1:])
