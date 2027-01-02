"""How finely a national run is worked, by name; and settings on file, enough to run a thing again. What each named value costs and gets wrong is in checks/SCORECARDS.md, 0.7; every
axis may be set by itself."""

import hashlib
import json
import subprocess
from dataclasses import dataclass, fields, is_dataclass, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .engine.core import STEPS
from .engine.held import PERCH_MIDDLE


@dataclass(frozen=True)
class Settings:
    cell_m: int  # side of a square
    water_steps: int  # steps a month for water under trees
    peat_steps: int  # the same for growing peat
    every: int  # years between moves of the slow ground
    years: int  # years of water worked for each move
    block: int  # years between meetings of trees and water

    def water(self) -> dict:
        """`Engine`'s options for present-day ground."""
        return {"steps": STEPS | {"simple": self.water_steps, "detailed": self.water_steps}, "level": "start" if self.water_steps == 1 else "mean"}

    def peat(self) -> dict:
        """And for peat that grows."""
        return {"steps": STEPS | {"simple": self.peat_steps, "detailed": self.peat_steps}, "level": "mean", "free_steps": 1}

    def but(self, **axes) -> "Settings":
        return replace(self, **axes)


NAMED = {
    "quick": Settings(cell_m=1000, water_steps=1, peat_steps=10, every=100, years=10, block=10),
    "standard": Settings(cell_m=1000, water_steps=4, peat_steps=20, every=100, years=20, block=1),
    "full": Settings(cell_m=250, water_steps=20, peat_steps=80, every=10, years=10, block=1),
}


@dataclass(frozen=True)
class Profile:
    """A named bundle of ground rules a run is made with (docs/protocol.md, 2), as plain values for the calls that take them:
    `evaporation` for `exchange.aged` and `history.climate.box`, `peat_rules` a set of `history.peat.RULES`, `perched` the middle leak,
    mm a day, of `engine.site.perched`, or None for no layer in hill soil. `label`: what must be said wherever the run is shown.
    The caller supplies both the five parts (experiments/bog_set.py) and the way to streams (experiments/north_bogs.py), undug for `integration`."""

    evaporation: str
    peat_rules: str
    perched: float | None
    label: str = ""
    double_slope: bool = False
    monthly_rot: bool = False  # pair old-peat exposure with warmth in history.peat.bogs
    awc_structure: str | None = None  # Engine mineral water capacity by texture
    perch_by_ground: bool = False  # pass as by_ground to engine.site.perched


PROFILES = {
    "release": Profile(evaporation="sun", peat_rules="standard", perched=None),
    "integration_perched": Profile(evaporation="sun", peat_rules="standard", perched=PERCH_MIDDLE[1], perch_by_ground=True, label="building: median leak by ground (experiments/perched_ground.yaml)"),
    "integration_storage": Profile(evaporation="sun", peat_rules="standard", perched=None, awc_structure="moderate", label="building: pass awc_structure to Engine for mineral storage by texture"),
    "integration_monthly_rot": Profile(evaporation="sun", peat_rules="standard", perched=None, monthly_rot=True, label="building: monthly old-peat rot with single slope (experiments/rot_relics.yaml)"),
    "integration": Profile(evaporation="sun", double_slope=True, peat_rules="standard", perched=None, label="building: double_slope is experimental (#63). Before doubling, evaporation by the sun with bogs in parts and streams where burns run gives the mapped amount of bog (experiments/north_bogs.yaml), but its place is no better than rain. The layer in hill soil is left out: beside tight rock it did not better the place (experiments/pan_nation.yaml). Not the release rules"),
}


def code() -> dict:
    """Which wold this is: its version, and the commit if it runs from a checkout, with a + if files of the library have changed since."""
    here = Path(__file__).parent
    git = lambda *a: subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    commit = git("rev-parse", "HEAD") if git("ls-files", "settings.py") else ""
    return {"version": version("wold-ground")} | ({"commit": commit + ("+" if git("status", "--porcelain", "--", ".") else "")} if commit else {})


def mark(x) -> str:
    """A short mark of what is in `x`: a file, an array, or a dataclass, dict or list of them. The same content has the same mark wherever it lies."""
    h = hashlib.sha256()

    def add(v):
        if isinstance(v, Path):
            with open(v, "rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
        elif is_dataclass(v):
            for f in fields(v):
                if f.metadata.get("new") and getattr(v, f.name) is None:
                    continue  # so that what was marked before the field was there keeps its mark
                h.update(f.name.encode())
                add(getattr(v, f.name))
        elif isinstance(v, dict):
            add([*v.items()])
        elif isinstance(v, (list, tuple)):
            h.update(f"{len(v)}:".encode())
            for x in v:
                add(x)
        elif isinstance(v, np.ndarray) and v.dtype.kind not in "OUS":
            h.update(f"{v.dtype.str}{v.shape}".encode() + np.ascontiguousarray(v).tobytes())
        else:
            h.update(repr(v.tolist() if isinstance(v, np.ndarray) else v).encode())

    add(x)
    return h.hexdigest()[:16]


def save(path: str | Path, settings: dict) -> None:
    """Write `settings`, as `MapGround.settings` or `Engine.settings` gives them, and which wold it was."""
    Path(path).write_text(json.dumps({"wold": code(), **settings}, indent=1, default=lambda v: v.item()) + "\n")


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
