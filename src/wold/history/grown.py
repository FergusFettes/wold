"""Peat already grown, and the sea behind the rivers, as ground for a run with trees (`wold.exchange.MapGround`). Slow ground keeps its own clock, a century;
the trees do not change it."""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

from ..engine import Places
from .sea import Behind

CENTURY = 100


def some(p: Places, s) -> Places:
    """The places `s` of `p`."""
    parts = {f.name: getattr(p, f.name) for f in fields(p)}
    return replace(p, names=[p.names[i] for i in s], **{k: v[s] for k, v in parts.items() if isinstance(v, np.ndarray)})


@dataclass
class Grown:
    """`bog` over a whole square and `fen` on its floodplain, m of peat at each `age` in years before 1950, oldest first, (ages, squares). Year 0 of the run
    is `start` years before 1950. `open`: each square as one piece of open ground, as the bogs were grown on. `sea`: how far the sea holds each river up,
    and `height` how far the floodplain lies over its river, m."""

    start: int
    age: np.ndarray
    bog: np.ndarray
    fen: np.ndarray
    open: Places
    sea: Behind | None = None
    height: np.ndarray | None = None

    @classmethod
    def read(cls, inputs: Path, run: Path, rows, columns, start: int, arm: int = 0) -> "Grown":
        """From the two files of experiments/peat_nation.py, at squares of the national map."""
        with np.load(inputs) as z, np.load(run) as r:
            of = {(int(a), int(b)): i for i, (a, b) in enumerate(z["at"])}
            s = np.array([of.get((int(a), int(b)), -1) for a, b in zip(rows, columns, strict=True)])
            if not np.array_equal(z["at"], r["at"]):
                raise ValueError(f"{run} was not grown on the squares of {inputs}")
            if (s < 0).any():
                raise ValueError(f"no peat was grown on {(s < 0).sum()} of {len(s)} squares")
            ground = Places([str(i) for i in s], ["lower_slope"], bog=np.zeros((len(s), 1), bool), **{k[2:]: z[k][s] for k in z.files if k.startswith("p_")})
            sea = Behind(*(z[f"s_{k}"][..., s].astype(float) for k in ("z", "sill", "far", "levels"))) if "s_z" in z.files else None
            return cls(start, r["age"], r["bog"][:, arm, s] / 100, r["fen"][:, arm, s] / 100, ground, sea, z["s_height"][s].astype(float) if sea else None)

    def century(self, year: int) -> int:
        """Which century a year lies in, as years before 1950 at its beginning."""
        return -(-(self.start - year) // CENTURY) * CENTURY

    def at(self, age: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Bog and fen peat, m, as a century begins, and how far the floodplain with its peat stands over the river; None without a sea, infinite where it does not reach."""
        k = np.flatnonzero(self.age >= age)
        bog, fen = (v[k[-1]] if len(k) else np.zeros(v.shape[1]) for v in (self.bog, self.fen))
        if self.sea is None:
            return bog, fen, None
        up = self.sea(age)
        return bog, fen, np.where(up > 0, self.height + fen - up, np.inf)
