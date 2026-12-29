import numpy as np
import pytest

from wold.engine.stream import bankfull_ratio, under_plain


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
