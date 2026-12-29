"""Litter of moss and of a bog's other plants."""

import numpy as np
import pytest

from wold.history import peat


def test_two_plants_that_rot_alike_are_one(monkeypatch):
    monkeypatch.setattr(peat, "PLANTS", ((0.55, 0.2, 1.0), (0.45, 0.2, 1.0)))
    tas, way, litter = np.tile(peat.MER_BLEUE, (3, 1)), np.array([0.05, 0.2, 0.6]), np.array([0.4, 0.5, 0.7])
    for left in peat._by_plant(tas, litter, way):
        assert left == pytest.approx(np.exp(-0.2 * peat.FRESH / litter * way), rel=1e-6)


def test_litter_rots_at_the_published_rate_where_that_was_set():
    moss, rest = peat._by_plant(peat.MER_BLEUE[None], np.array([0.5]), np.array([0.1]))
    t = [(1 / v - 1) / k for v, (_, k, _) in zip((moss, rest), peat.PLANTS, strict=True)]
    assert t[0] == pytest.approx(t[1])
    assert sum(a * np.log1p(k * t[0]) / k for a, k, _ in peat.PLANTS) == pytest.approx(0.1 * peat.FRESH / 0.5)


def test_moss_outlasts_other_litter_and_warmth_rots_both():
    cold, warm = (peat._by_plant(np.full((1, 12), t), np.array([0.5]), np.array([0.2])) for t in (6.0, 14.0))
    assert cold[0] > cold[1] and warm[0] > warm[1] and cold[0] > warm[0]


def test_empty_bog_exposes_the_column_without_adding_mineral_depth():
    # Two years, the second with half its months dry. Mineral soil keeps the annual rule.
    depths = np.full((2, 1, 4, 12), .1)
    depths[1, 0, :, 6:] = np.array([1., 5., 5., 5.])[:, None]
    path, exposed = peat._exposure(np.array([[.12, .12, .6, 0.]]), depths)
    np.testing.assert_allclose(path[0], .1)
    np.testing.assert_allclose(path[1, 0], [.2, .2, .35, 2.55])
    np.testing.assert_allclose(exposed[0], [.25, .25, .25, .5])
    assert peat.thicken(.12, path[:, 0, 0], 8., 100, exposed=.25) < peat.thicken(.12, path[:, 0, 0], 8., 100, exposed=0.)
