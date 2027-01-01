"""The colour rule of experiments/grey_holes.py on made-up layers."""

import ast
import re
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "experiments/grey_holes.py"


@pytest.fixture(scope="module")
def rule():
    """The rule alone, without leak/3's modules, which live on another branch."""
    tree = ast.parse(SOURCE.read_text())
    keep = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        or (
            isinstance(n, ast.FunctionDef)
            and n.name in ("munsell", "greyish", "pale", "ochreous", "layer", "hole")
        )
    ]
    space = {"re": re}
    exec(compile(ast.Module(keep, []), str(SOURCE), "exec"), space)
    return space


def row(top, foot, colour, spots=None, rust=None, texture="clay loam", stone=None):
    return {
        "UPPER_DEPTH": top,
        "LOWER_DEPTH": foot,
        "MATRIX_COLOUR": colour,
        "MOTTLE_ABUND": spots,
        "MOTTLE_COLOUR": rust,
        "SUB_MOTTLE_ABUND": None,
        "SUB_MOTTLE_COLOUR": None,
        "TEXTURE": texture,
        "STONE_TYPE": stone,
    }


def test_munsell(rule):
    assert rule["munsell"]("10YR4/2") == (20, 4, 2)
    assert rule["munsell"]("75YR5/8") == (17.5, 5, 8)
    assert rule["munsell"]("25Y6/2") == (22.5, 6, 2)
    assert rule["munsell"]("N4/0") == (40, 4, 0)
    assert rule["munsell"](None) is None


@pytest.mark.parametrize(
    ("under", "rock", "kind"),
    [
        ([row(20, 50, "10YR5/6")], None, "brown"),
        ([row(20, 50, "10YR5/1", "common", "75YR5/8")], None, "grey"),
        ([row(20, 50, "10YR5/1", "common", "75YR5/8")], "mudstone", "grey"),
        ([row(20, 50, "10YR5/1")], "mudstone", "doubt"),
        ([row(20, 50, "10YR5/1")], None, "doubt"),
        ([row(20, 30, "10YR6/1"), row(30, 60, "75YR5/8")], None, "grey over bright"),
        ([row(20, 50, "10YR5/6", "common", "25Y6/2")], None, "grey spots in brown"),
        ([row(20, 50, "10YR2/1")], None, "untold"),
        ([], None, "untold"),
    ],
)
def test_bare(rule, under, rock, kind):
    assert rule["hole"]([row(0, 20, "10YR4/2"), *under], {"ROCKTYPE": rock}, 70) == kind


def test_grey_under_peat_needs_no_rust(rule):
    peat = row(0, 45, "10YR2/1", texture="amorphous peat")
    assert rule["hole"]([peat, row(45, 70, "5Y5/1")], {"ROCKTYPE": None}, 40) == "grey"
    assert (
        rule["hole"]([peat, row(45, 70, "5Y5/1")], {"ROCKTYPE": "clay shale"}, 40)
        == "doubt"
    )
