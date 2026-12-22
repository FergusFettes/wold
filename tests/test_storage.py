import pytest

from wold.engine.params import TEXTURES
from wold.engine.storage import TABLE, available_water


def test_a_metre_of_each_texture_holds_what_the_table_says():
    assert set(TABLE) == set(TEXTURES)
    assert sum(available_water("clay_loam", 1.0)) == pytest.approx(0.3 * 180 + 0.7 * 160)
    assert sum(available_water("loamy_sand", 1.0)) == pytest.approx(0.3 * 130 + 0.7 * 90 * 0.8)
    assert sum(available_water("silt_loam", 1.0, on_chalk=True)) == pytest.approx(0.3 * 230 + 0.7 * 100)


def test_thin_poor_and_stony_soils_hold_less():
    assert available_water("clay", 0.2) == pytest.approx((34.0, 0.0))
    for t in TABLE:
        good, fair, poor = (sum(available_water(t, 1.2, s)) for s in ("good", "moderate", "poor"))
        assert good >= fair >= poor > sum(available_water(t, 1.2, "poor", stones=0.3)) > 0
