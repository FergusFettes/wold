"""Two patches on made-up days."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from snow_days import LEAST_MM, SPREAD, lying_by_day
from snow_drifts import patches, weather, wet_days

from wold.engine.water import T_RAIN, T_SNOW


def test_only_the_drift_holds_snow_after_a_partial_thaw():
    temp = np.array([[-2.0], [2.0], [10.0]])
    rain = np.array([[4.0], [0.0], [0.0]])
    cover, liquid, store = patches(
        temp,
        rain,
        np.array([0.5]),
        np.ones(3, int),
        np.zeros_like(temp),
        np.ones_like(temp),
        1.0,
    )
    # 2 mm outside and 10 mm inside the drift. The first thaw leaves 8 mm on a quarter.
    np.testing.assert_array_equal(cover[:, 0], [1, 0, 0])
    np.testing.assert_array_equal(store[:, 0], [4, 2, 0])
    np.testing.assert_array_equal(liquid[:, 0], [0, 2, 2])


def test_no_transfer_matches_the_original_draw_and_every_month_balances():
    days, noise, share = weather([2000], 3)
    t = np.linspace(-3, 8, 24).reshape(12, 2)
    p = np.full_like(t, 100.0)
    control = lying_by_day(
        t, p, noise[None], share[None], days, SPREAD, 3.0, T_SNOW, T_RAIN, LEAST_MM
    )
    for fraction in (0.0, 0.5, 0.8):
        cover, liquid, store = patches(
            t, p, np.full(2, fraction), days, noise, share, 3.0
        )
        if not fraction:
            np.testing.assert_array_equal(cover, control)
        assert (cover <= control).all()
        np.testing.assert_allclose((p - liquid).cumsum(0), store, atol=1e-7, rtol=0)


def test_full_hollow_leaves_the_excess_on_exposed_ground():
    temp = np.array([[-2.0], [3.0]])
    rain = np.array([[4.0], [0.0]])
    cover, liquid, store = patches(
        temp,
        rain,
        np.array([0.8]),
        np.ones(2, int),
        np.zeros_like(temp),
        np.ones_like(temp),
        1.0,
        4.0,
    )
    # One mm moves. 3 and 7 mm remain, of which 3 melt on both patches.
    np.testing.assert_array_equal(cover[:, 0], [1, 0])
    np.testing.assert_array_equal(store[:, 0], [4, 1])
    np.testing.assert_array_equal(liquid[:, 0], [0, 3])


def test_extra_thaw_only_spends_exposed_snow():
    t = np.array([[-2., -2.], [2., 2.], [8., 8.]])
    p = np.array([[4., 4.], [0., 0.], [0., 0.]])
    cover, liquid, store = patches(
        t, p, np.zeros(2), np.ones(3, int), np.zeros_like(t), np.ones_like(t),
        melt=1., relief=120., exposure=np.array([0., 1.]), extra_thaw=1.,
    )
    # At full exposure only a quarter of the cell has two mm left.
    np.testing.assert_array_equal(cover[1], [1, 0])
    np.testing.assert_array_equal(store[1], [2., 0.5])
    np.testing.assert_array_equal(liquid[1], [2., 3.5])
    np.testing.assert_allclose((p - liquid).cumsum(0), store, atol=1e-7, rtol=0)


def test_wet_spells_keep_monthly_totals_and_calendar():
    w = weather([2000, 2001], 2)
    days, noise, rain = wet_days(w, 2, 0.5)
    assert noise is w[1]
    np.testing.assert_allclose(rain.sum(1), 1)
    assert np.all(rain[w[2] == 0] == 0)
    assert np.any(rain[w[2] > 0] == 0)
    np.testing.assert_array_equal(rain, wet_days(w, 2, 0.5)[2])
    np.testing.assert_allclose(w[2].sum(1), 1)


def test_all_dry_draw_falls_back_to_the_months_allocation():
    # Seed 2 draws 0.813 on day one and repeats it, above both wet probabilities.
    noise = np.array([[-1., 1.]])
    rain = np.array([[0.3, 0.7]])
    _, _, share = wet_days((np.array([2]), noise, rain), 2, 1.)
    np.testing.assert_array_equal(share, rain)
