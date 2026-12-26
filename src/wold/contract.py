"""What a living model and wold's ground say to each other, by the year. Nothing here knows of trees, grass or people: `scripts/toy_grass.py` is a whole model in a few lines."""

import functools
import inspect
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class LivingGround(Protocol):
    """Ground that a living model stands on: `MapGround`, `FineGround`, or your own. Each block of years goes: ask `forcing` for the years, live through them, and hand back with `accept`,
    for each year, what grew. The next block's water is worked under it. What `forcing` gives and `accept` takes is in docs/public.md. `isinstance` looks for the names alone."""

    block: int  # years between meetings, and the most `forcing` may be asked for at once
    classes: tuple  # the kinds of ground in a cell, in the order of their axis: `name`, `wetness`, `treeless`, `flood_days`, `scour`
    grid: Any  # `shape` and `land_mask()`, (rows, columns), row 0 in the north; `cell_m`

    @property
    def yearly(self) -> bool:
        """Whether each year waits for what grew the year before."""
        ...

    def static(self) -> dict[str, np.ndarray]:
        """What never changes: (rows, columns)."""
        ...

    def forcing(self, years: range, part: tuple = (...,), slow: bool = True) -> dict[str, np.ndarray]:
        """The fields of each year, years first. Years follow each other."""
        ...

    def ground(self, year: int, part: tuple = (...,)) -> dict[str, np.ndarray]:
        """The fields that hold for the whole century of `year`, without years."""
        ...

    def accept(self, year: int, fields: dict[str, np.ndarray], part: tuple = (...,)) -> None:
        """What the living hand back at the end of a year: `crown_cover`, 0 to 1, (rows, columns, classes)."""
        ...

    def settings(self) -> dict:
        """How this ground was made, as plain values."""
        ...

    def save(self, path: str | Path, year: int) -> None:
        """Keep what the water remembers at the start of `year`."""
        ...

    def load(self, path: str | Path) -> int:
        """Take it up again; the year to go on from."""
        ...


def by_name[F: Callable](call: F) -> F:
    """Options that must be named may still come by place, as they once did, with a warning."""
    kinds = {k: p.kind for k, p in inspect.signature(call).parameters.items() if p.kind is not p.VAR_KEYWORD}
    names, places = list(kinds), sum(k is inspect.Parameter.POSITIONAL_OR_KEYWORD for k in kinds.values())

    @functools.wraps(call)
    def take(*given, **named):
        late = dict(zip(names[places:], given[places:], strict=False))
        if len(given) > len(names):
            raise TypeError(f"{call.__qualname__} takes {len(names) - 1} arguments, not {len(given) - 1}")
        if twice := late.keys() & named:
            raise TypeError(f"{call.__qualname__} was given {', '.join(sorted(twice))} twice")
        if late:
            warnings.warn(f"{call.__qualname__}: give {', '.join(late)} by name; by place will stop working", DeprecationWarning, stacklevel=2)
        return call(*given[:places], **late, **named)

    return take  # ty: ignore[invalid-return-type]
