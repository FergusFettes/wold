import pytest
from texture_depth import texture, whole_minutes
from texture_support import FRACTIONS, complete, stages_for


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


def test_location_and_margin():
    assert stages_for("unknown", True, 500, 500) == ["classified", "full"]
    assert "clear" not in stages_for("Circa 100 m", True, 1100, 500)
    assert "clear" not in stages_for("Circa 100 m", True, 500, 1900)
    assert "inside" in stages_for("Circa 100 m", True, 1101, 1899)
    assert "inside" not in stages_for("Circa 100 m", False, 500, 500)
    assert whole_minutes(dict(longitude="-1.3333", latitude="52.1667"))
    assert not whole_minutes(dict(longitude="-1.3334", latitude="52.1667"))


def test_cut_inside_second_layer():
    rows = layers(0, 10) + layers(10, 25)
    for row, value in zip(rows, (5, 90, 5, 65, 15, 20), strict=True):
        row.update(profile_id="p", value_avg=str(value))
    assert complete(rows, 20)
    assert not complete(rows)
    assert texture("p", rows, 10) == "coarse"
    assert texture("p", rows, 20) == "fine"
