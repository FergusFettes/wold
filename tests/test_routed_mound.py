"""Unit tests for routed Dupuit mound geometry (`habitat.routed_mound` and `habitat.mound_fall`)."""

import numpy as np

from wold.habitat import mound_fall, routed_mound


def test_routed_mound_planar_slope_matches_dupuit():
    """On a planar hillside draining to a stream along col 0 (with a slight trough along row 4
    so D8 ties break cleanly), routed hand and distance match analytical values and `mound_fall`
    equals slope / (L - x / 2), reducing to slope / L at x = 0."""
    res = 50.0
    slope_val = 0.1
    ny, nx = 9, 10
    rows, cols = np.mgrid[0:ny, 0:nx]
    # Tiny cross-slope curvature (1e-4 m) breaks D8 priority-flood ties along the middle row.
    z = cols * res * slope_val + np.abs(rows - 4) * 1e-4
    drain = np.zeros((ny, nx), bool)
    drain[:, 0] = True
    hand, path, chord = routed_mound(z, drain, res)

    x_true = np.arange(nx, dtype=float) * res
    np.testing.assert_allclose(hand[4], x_true * slope_val, atol=1e-6)
    np.testing.assert_allclose(path[4], x_true, atol=1e-10)
    np.testing.assert_allclose(chord[4], x_true, atol=1e-10)
    assert np.all(path >= chord - 1e-12)

    L = 500.0
    fall = mound_fall(hand, path, np.full_like(hand, L), slope=np.full_like(hand, slope_val), on_drain=drain)
    expected = slope_val / (L - 0.5 * x_true)
    np.testing.assert_allclose(fall[4], expected, rtol=1e-6)
    # At the stream pixel (x == 0), limit equals slope / L rather than 0.
    assert np.isclose(fall[4, 0], slope_val / L)


def test_routed_mound_never_crosses_ridge_to_higher_stream():
    """Twin valleys at different heights separated by a ridge: straight-line nearest stream looks
    across the ridge into the higher valley (negative height -> false zero fall), while routed_mound
    follows downhill flow to the lower valley and stays strictly positive."""
    res = 50.0
    ny, nx = 11, 15
    # Low valley at col 0 (z=0), ridge at col 7 (z=160 m), high hanging valley at col 8 (z=150 m).
    # Col 6 sits at z=120 m: 100 m from col 8 (higher by 30 m!) and 300 m from col 0 (lower by 120 m).
    profile = np.array([0, 20, 40, 60, 80, 100, 120, 160, 150, 170, 190, 210, 230, 250, 270], dtype=float)
    rows = np.arange(ny, dtype=float)[:, None]
    z = np.broadcast_to(profile, (ny, nx)) + np.abs(rows - 5) * 1e-4
    drain = np.zeros((ny, nx), bool)
    drain[:, 0] = True
    drain[:, 8] = True

    hand, path, chord = routed_mound(z, drain, res)
    assert np.isclose(hand[5, 6], 120.0, atol=1e-6)
    assert np.isclose(path[5, 6], 300.0, atol=1e-10)
    assert np.isclose(chord[5, 6], 300.0, atol=1e-10)
    assert np.all(hand[np.isfinite(hand)] >= 0.0)


def test_mound_fall_keeps_flat_valley_floor_tight_but_not_stream_pixels():
    """Off-stream flat pixels (x > 0, hand == 0) stay tight (fall == 0), while stream pixels
    (on_drain == True) take the exact x -> 0 slope / L limit."""
    hand = np.array([0.0, 0.0, 10.0])
    dist = np.array([0.0, 50.0, 100.0])
    half = np.array([200.0, 200.0, 200.0])
    slope = np.array([0.2, 0.0, 0.1])
    on_drain = np.array([True, False, False])
    f = mound_fall(hand, dist, half, slope=slope, on_drain=on_drain)
    assert np.isclose(f[0], 0.2 / 200.0)
    assert f[1] == 0.0
    assert np.isclose(f[2], 10.0 / (100.0 * 150.0))


def test_routed_mound_exiting_pixels_are_nan():
    """Pixels draining out of the grid without hitting a drain return NaN rather than 0."""
    res = 50.0
    z = np.broadcast_to(np.arange(5, dtype=float) * 10.0, (5, 5)).copy()
    drain = np.zeros((5, 5), bool)
    hand, path, chord = routed_mound(z, drain, res)
    assert np.isnan(hand).all() and np.isnan(path).all() and np.isnan(chord).all()
