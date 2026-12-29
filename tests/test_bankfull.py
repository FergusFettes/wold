import numpy as np
import pytest

from wold.engine.stream import BARE_CHALK_BANKFULL, bankfull_ratio, under_plain


def test_bankfull_scales_only_the_excess_over_mean_flow():
    chalk = np.array([0, 0.5, 1])
    plain = bankfull_ratio(chalk, (7, 3), 4, 9, (0, 0))
    np.testing.assert_array_equal(plain, [7, 5, 3])
    scaled = bankfull_ratio(chalk, (7, 3), [4, 1, 1], [1, 9, 1], (-0.5, 0.5))
    np.testing.assert_array_equal(scaled, [4, 13, 3])
    flow = np.ones((2, 3, 12))
    change = under_plain(flow, np.ones(3), 0, scaled) - under_plain(flow, np.ones(3), 0, plain)
    np.testing.assert_array_equal(np.sign(change[0, :, 0]), [-1, 1, 0])
    with pytest.raises(ValueError):
        bankfull_ratio(chalk, (7, 3), 0, 1, (-0.5, 0))


def test_bankfull_bare_chalk_defaults_and_geometric_interpolation():
    chalk = np.array([0.0, 0.5, 1.0])
    lin = bankfull_ratio(chalk)
    geo = bankfull_ratio(chalk, geometric=True)
    np.testing.assert_allclose(lin, [BARE_CHALK_BANKFULL[0], np.mean(BARE_CHALK_BANKFULL), BARE_CHALK_BANKFULL[1]])
    np.testing.assert_allclose(geo, [BARE_CHALK_BANKFULL[0], np.sqrt(np.prod(BARE_CHALK_BANKFULL)), BARE_CHALK_BANKFULL[1]])
    assert geo[1] < lin[1]


def test_monthly_head_integrates_delay_but_carries_end_level():
    from wold.engine.params import DAYS

    flow = np.ones((2, 2, 12))
    flow[1, :, 0] = 0
    river = under_plain(flow, [1, 1], 0)
    mean = under_plain(flow, [1, 1], [0, DAYS], monthly_mean=True)
    np.testing.assert_array_equal(mean[:, 0], river[:, 0])
    start, low = river[0, 1, 0], river[1, 1, 0]
    change = (low - start) * (1 - np.exp(-1))
    assert mean[1, 1, 0] == pytest.approx(low - change)
    assert mean[1, 1, 1] == pytest.approx(start + change * (1 - np.exp(-1)))
    with pytest.raises(ValueError, match="lag_days"):
        under_plain(flow, [1, 1], -1, monthly_mean=True)
