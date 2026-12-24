import numpy as np
import pytest

from wold.history import climate


def test_fine_dates_keep_their_own_and_draw_lines_between():
    v = np.random.default_rng(1).normal(size=(13, 12, 3))
    got = climate.fine_dates(v)
    assert np.allclose(got[climate.FINE_KYR], v[climate.FINE_KYR])
    assert np.allclose(got[7], (v[6] + v[8]) / 2) and np.allclose(got[1], (2 * v[0] + v[3]) / 3)
    assert np.allclose(climate._between(got, 6500), 0.75 * v[6] + 0.25 * v[8])


def test_an_unknown_climate_is_refused():
    with pytest.raises(ValueError, match="no climate named"):
        climate.changes(np.zeros(1), np.zeros(1), raw=object(), model="other")
