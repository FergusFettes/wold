"""Match the observation windows in the building floodplain comparison."""

from pathlib import Path

import numpy as np


def test_floodplain_seasons(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from bare_chalk_floor import CARRI_BOXES, seasons

    years = np.array([2009, 2010, 2012, 2013])
    depth = np.zeros((4, 2, 12))
    depth[:, :, 4] = 5
    depth[:, :, 5:9] = 2
    depth[:, :, 11] = np.array([3, 30, 6, 60])[:, None]
    depth[1, :, :2] = [4, 5]
    depth[3, :, :2] = [6, 9]
    for site in ("hunworth", "boxford", *CARRI_BOXES):
        summer, winter, dec = seasons(depth, years, site)
        np.testing.assert_allclose(summer, 2 if site == "hunworth" else 2.6)
        np.testing.assert_array_equal(dec, [2009, 2012])
        np.testing.assert_allclose(winter, [[4, 4], [7, 7]])
