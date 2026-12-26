"""Peat already grown, and the sea behind the rivers, as ground for a run with trees (`wold.exchange.MapGround`). Slow ground keeps its own clock, a century;
the trees do not change it."""

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from ..engine import Places
from .sea import Behind

CENTURY = 100
ON_SILT = "fen_on_silt"  # the name of the fens' peat in a file grown on lowered ground, so that nothing reads it and misses the silt under it
GONE_M = 0.01  # a part that is bog stays one while more peat than this is left


def lowered(inputs) -> bool:
    """Whether these inputs of `wold peat` have the ground as it lay before peat and silt."""
    return "s_lower" in inputs and bool((inputs["s_lower"] > 0).any())


def lasting(peat, at_first):
    """Where there is bog, ages first and oldest first: from `at_first` m of peat until under GONE_M is left."""
    out = np.zeros(peat.shape, bool)
    for i, now in enumerate(peat):
        out[i] = (now >= at_first) | ((now >= GONE_M) & (out[i - 1] if i else False))
    return out


def some(p: Places, s) -> Places:
    """The places `s` of `p`."""
    parts = {f.name: getattr(p, f.name) for f in fields(p)}
    return replace(p, names=[p.names[i] for i in s], **{k: v[s] for k, v in parts.items() if isinstance(v, np.ndarray)})


@dataclass
class CellBog:
    """Bog peat, m, grown on cells of `res` m of the National Grid, (ages, cells), at `x` and `y`, their middles."""

    res: float
    x: np.ndarray
    y: np.ndarray
    bog: np.ndarray

    @classmethod
    def read(cls, r) -> "CellBog":
        return cls(float(r["cell_m"]), r["cell_x"], r["cell_y"], r["cell_bog"])

    def on(self, x, y) -> np.ndarray:
        """The peat of the cells whose middles are `x` and `y`, (ages, cells); an error if one was not grown."""
        name = lambda a, b: np.floor(np.asarray(b) / self.res).astype(np.int64) * 10_000_000 + np.floor(np.asarray(a) / self.res).astype(np.int64)  # noqa: E731
        mine, want = name(self.x, self.y), name(x, y)
        order = np.argsort(mine)
        i = order[np.minimum(np.searchsorted(mine, want, sorter=order), len(mine) - 1)]
        if (n := int((mine[i] != want).sum())):
            raise ValueError(f"no bog was grown on {n} of {len(want)} cells")
        return self.bog[:, i]


@dataclass
class Grown:
    """`bog` over a whole square and `fen` on its floodplain, m of peat at each `age` in years before 1950, oldest first, (ages, squares). Year 0 of the run
    is `start` years before 1950. `open`: each square as one piece of open ground, as the bogs were grown on. `sea`: how far the sea holds each river up,
    and `height` how far the floodplain lies over its river, m.

    With `way` and `tan`, (squares, parts), m and rise over run, `bog` is (ages, squares, parts): the peat of equal parts of the ground of a square that is neither bank,
    floodplain nor water, slowest to drain first. `label`: what must be said wherever a run on this peat is shown. `evaporation`: which of climate.EVAPORATION it was grown on, None for "warmth"; a run under weather by another refuses it.
    `cells`: the same bog by the cell, where it was grown on cells; a FineGround on cells of that size then takes each cell's own.
    `silt`: m laid on the floodplain under its peat since the start, (ages, squares); None in files that did not keep it, whose floodplains by the sea then lie too low."""

    start: int
    age: np.ndarray
    bog: np.ndarray
    fen: np.ndarray
    open: Places
    sea: Behind | None = None
    height: np.ndarray | None = None
    way: np.ndarray | None = field(default=None, metadata={"new": True})
    tan: np.ndarray | None = field(default=None, metadata={"new": True})
    label: str | None = field(default=None, metadata={"new": True})
    evaporation: str | None = field(default=None, metadata={"new": True})
    silt: np.ndarray | None = field(default=None, metadata={"new": True})
    cells: "CellBog | None" = field(default=None, metadata={"new": True})

    @classmethod
    def read(cls, inputs: Path, run: Path, rows, columns, start: int, arm: int = 0, bare: bool = False) -> "Grown":
        """From the two files of `wold peat` (history.nation), at squares of the national map. `bare`: squares they do not cover have no peat, and no sea behind
        their rivers, in place of an error. A run grown in parts of a square holds `way` and `tan`, and may cover fewer squares than the inputs; its bog is in m,
        (ages, squares, parts), its fen in cm, (ages, squares). It must hold a `label`. A run grown on finer cells holds them beside the parts: `cells`."""
        with np.load(inputs) as z, np.load(run) as r:
            of = {(int(a), int(b)): i for i, (a, b) in enumerate(z["at"])}
            s = np.array([of.get((int(a), int(b)), -1) for a, b in zip(rows, columns, strict=True)])
            label = str(r["label"]).strip() if "label" in r.files else ""
            by = str(r["evaporation"]) if "evaporation" in r.files else str(r["arms"][arm]) if "arms" in r.files else "warmth"
            by = None if by == "warmth" else by
            if "way" in r.files:
                if not label:
                    raise ValueError(f"{run} holds peat in parts and no label to say how far to trust it")
                its = {(int(a), int(b)): i for i, (a, b) in enumerate(r["at"])}
                q = np.array([its.get((int(a), int(b)), -1) for a, b in zip(rows, columns, strict=True)])
                s = np.where(q < 0, -1, s)
            elif not np.array_equal(z["at"], r["at"]):
                raise ValueError(f"{run} was not grown on the squares of {inputs}")
            if lowered(z) != (ON_SILT in r.files):
                raise ValueError(f"of {inputs} and {run} one is on the ground before peat and silt and the other on today's")
            fens = r[ON_SILT if ON_SILT in r.files else "fen"]
            none = s < 0
            if none.any() and not bare:
                raise ValueError(f"no peat was grown on {none.sum()} of {len(s)} squares")
            s = np.maximum(s, 0)
            ground = Places([str(i) for i in s], ["lower_slope"], bog=np.zeros((len(s), 1), bool), **{k[2:]: z[k][s] for k in z.files if k.startswith("p_")})
            sea = Behind(*(z[f"s_{k}"][..., s].astype(float) for k in ("z", "sill", "far", "levels"))) if "s_z" in z.files else None
            if sea:
                sea.sill[none] = np.inf
            if "way" in r.files:
                bog, fen = np.where(none[:, None], 0, r["bog"][:, q]), np.where(none, 0, fens[:, q] / 100)
                silt = np.where(none, 0, r["silt"][:, q] / 100) if "silt" in r.files else None
                return cls(start, r["age"], bog, fen, ground, sea, z["s_height"][s].astype(float) if sea else None, r["way"][q], r["tan"][q], label, by, silt, CellBog.read(r) if "cell_bog" in r.files else None)
            bog, fen = (np.where(none, 0, v[:, arm, s] / 100) for v in (r["bog"], fens))
            silt = np.where(none, 0, r["silt"][:, arm, s] / 100) if "silt" in r.files else None
            return cls(start, r["age"], bog, fen, ground, sea, z["s_height"][s].astype(float) if sea else None, label=label or None, evaporation=by, silt=silt)

    def in_parts(self, many: int = 5) -> "Grown":
        """The same peat as `many` equal parts of each square, each like the whole."""
        if self.way is not None:
            raise ValueError("this peat is in parts already")
        way, tan = (np.repeat(np.reshape(v, (-1, 1)), many, 1) for v in (self.open.to_channel, self.open.slope))
        return replace(self, bog=np.repeat(self.bog[..., None], many, 2), way=way, tan=tan)

    def century(self, year: int) -> int:
        """Which century a year lies in, as years before 1950 at its beginning; today's for any year after."""
        return max(-(-(self.start - year) // CENTURY) * CENTURY, 0)

    def at(self, age: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Bog and fen peat, m, as a century begins, and how far the floodplain with its peat stands over the river; None without a sea, infinite where it does not reach."""
        k = np.flatnonzero(self.age >= age)
        bog, fen = (v[k[-1]] if len(k) else np.zeros(v.shape[1]) for v in (self.bog, self.fen))
        if self.sea is None:
            return bog, fen, None
        up = self.sea(age)
        laid = self.silt[k[-1]] if self.silt is not None and len(k) else 0.0
        return bog, fen, np.where(up > 0, self.height + laid + fen - up, np.inf)
