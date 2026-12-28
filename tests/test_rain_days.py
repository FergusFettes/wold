import numpy as np
import pytest
from rain_days import scores, summers, weather

from wold.engine.water import EASY, _through


def test_same_months_and_wet_day_count():
    steady, scattered, clustered = weather(52)
    for pattern in (scattered, clustered):
        np.testing.assert_allclose(pattern.sum(-1), steady.sum(-1))
        assert (np.count_nonzero(pattern, axis=-1) == 6).all()
    assert (np.diff(np.nonzero(clustered)[2].reshape(-1, 6)) == 1).all()
    assert steady[:, 0, 0].std() > 0
    repeated = weather(52, repeated=True)
    assert (repeated == repeated[:, :1]).all()
    np.testing.assert_allclose(
        repeated[:, 0].sum(-1), steady[10:].sum(-1).mean(0)[None].repeat(3, axis=0)
    )


def test_steady_soil_matches_monthly_steps_and_recession_only_changes_flow():
    rain = weather(52)[0] * 3
    daily = summers(rain.reshape(-1, 360), 60.0, 30.0)
    fast = summers(rain.reshape(-1, 360), 60.0, 1.0)
    np.testing.assert_array_equal(fast[:, :2], daily[:, :2])
    assert not np.allclose(fast[:, 2], daily[:, 2])
    soil = 60.0
    for year, months in enumerate(rain.sum(-1)):
        drainage = unmet = 0.0
        for month, p in enumerate(months):
            summer = 5 <= month < 8
            demand = 90 if summer else 30
            soil, drawn, drain = _through(soil, 60.0, (1 - EASY) * 60.0, p, demand)
            if summer:
                drainage += drain
                unmet += demand - drawn
        if year >= 10:
            assert daily[year - 10, :2] == pytest.approx([drainage, unmet], abs=1e-7)


def test_worst_tenth_is_low_water_and_high_shortfall():
    values = np.arange(100.0)
    assert scores(np.column_stack((values, values, values[::-1]))) == pytest.approx(
        [49.5, 49.5, 49.5, 4.5, 94.5, 4.5]
    )
