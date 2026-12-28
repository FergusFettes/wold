import pytest
from texture_support import FRACTIONS, complete


def layers(lo, hi):
    return [dict(property=k, upper_depth=str(lo), lower_depth=str(hi), value_avg="0") for k in FRACTIONS]


def test_complete_topsoil():
    assert complete(layers(12, 45) + layers(0, 12))
    assert not complete(layers(0, 30)[:-1])


@pytest.mark.parametrize("start", [9, 11])
def test_gap_or_overlap_in_one_fraction(start):
    rows = layers(0, 10) + layers(10, 30)
    rows[-1]["upper_depth"] = str(start)
    assert not complete(rows)
