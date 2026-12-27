"""Rain that passes a soil not yet full: off by default, by the soil's fullness, and no water made or lost."""

import pytest

from wold.engine.water import detailed, simple

RAIN, CAP = 40.0, 100.0  # no evaporation, but where it is asked for


def one(w, power, pet=0.0):
    return simple(w, 0.0, RAIN, pet, 0.0, 0.0, 0.0, 1.0, CAP, 0.0, 1.0, 0.0, power)


def two(w, power, pet=0.0):
    return detailed(0.3 * w, 0.7 * w, 0.0, RAIN, pet, 0.0, 0.0, 0.0, 1.0, CAP, 0.3 * CAP, 0.5, 0.0, 1.0, power)


@pytest.mark.parametrize("soil", [one, two])
def test_none_passes_until_full_unless_asked(soil):
    assert soil(50.0, 0.0)[7] == 0.0


@pytest.mark.parametrize("soil", [one, two])
@pytest.mark.parametrize("power", [1.0, 2.0, 4.0])
def test_share_is_fullness_to_the_power(soil, power):
    out = soil(50.0, power)
    assert out[7] == pytest.approx(RAIN * 0.5**power)
    assert out[0] + out[1] + out[7] == pytest.approx(50.0 + RAIN)


@pytest.mark.parametrize("soil", [one, two])
def test_a_full_soil_passes_all_either_way(soil):
    assert soil(CAP, 2.0)[7] == pytest.approx(RAIN)
    assert soil(CAP, 0.0)[7] == pytest.approx(RAIN)


@pytest.mark.parametrize("soil", [one, two])
def test_only_rain_that_evaporation_leaves_passes(soil):
    assert soil(50.0, 2.0, pet=30.0)[7] == pytest.approx((RAIN - 30.0) * 0.25)
    assert soil(50.0, 2.0, pet=50.0)[7] == 0.0
