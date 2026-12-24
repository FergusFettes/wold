"""What other packages may lean on (docs/public.md)."""

import inspect
import re
from importlib import import_module
from pathlib import Path

import pytest

import wold

PAGE = (Path(__file__).parents[1] / "docs/public.md").read_text()


@pytest.mark.parametrize("name", wold.__all__)
def test_each_name_is_there_described_and_typed(name):
    v = getattr(wold, name)
    assert f"`{name}`" in PAGE
    if not callable(v):
        return
    assert (v.__doc__ or "").strip()
    if inspect.isclass(v) and issubclass(v, Exception):
        return
    signature = inspect.signature(inspect.unwrap(getattr(v, "py_func", v)))
    named = [p for p in signature.parameters.values() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
    assert not [p.name for p in named if p.annotation is p.empty]
    assert inspect.isclass(v) or signature.return_annotation is not signature.empty


def test_the_name_cut_is_the_function():
    import wold.cut

    assert callable(wold.cut)


def test_old_names_work_and_warn():
    from wold.sources import ground

    with pytest.warns(DeprecationWarning, match="wold.os_tile"):
        assert ground._tile20(530_000, 180_000) == wold.os_tile(530_000, 180_000) == "TQ28"


USED = """wold.cut cut ELEVATION climate_fields plan_sources
wold.engine draw DRY_GROUND Engine Record storm
wold.engine.params VALUE
wold.engine.site read_cells
wold.engine.stream limits
wold.exchange Dealt MapGround aged load_manifest
wold.gates gait spread
wold.grid Grid
wold.habitat GAUGED_FLOOD_DAYS runoff
wold.history.grown Grown
wold.rivers BRITAIN Network PARAMS
wold.sources MissingRaw Raw
wold.sources.ground _burn _tile20 _vmd DUG STRAIGHT
wold.sources.records haduk_rain terraclimate
wold.store fetch"""


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("line", USED.splitlines(), ids=lambda v: v.split()[0])
def test_paths_that_weald_palimpsest_and_wights_import_still_work(line):
    """A name may go from here once none of the three imports it."""
    where, *names = line.split()
    for name in names:
        assert getattr(import_module(where), name) is not None


def test_the_page_on_how_wold_is_built_names_every_module():
    root = Path(wold.__file__).parent
    here = {".".join(p.relative_to(root).with_suffix("").parts).removesuffix(".__init__") for p in root.rglob("*.py")} - {"__init__"}
    table = (root.parents[1] / "docs/architecture.md").read_text().split("## The parts")[1].split("\n## ")[0]
    told = [m for row in table.splitlines()[4:] if row.startswith("|") for m in re.findall(r"`([a-z_.]+)`", row.split("|")[2])]
    assert sorted(told) == sorted(here)
