import numpy as np
import pytest

from wold.physics import Hillslope

HILL = Hillslope(50, 5, 2, 0.1)


@pytest.mark.parametrize("centre", [8, 42])
def test_convergence_to_continuum_pulse(centre):
    # Integrate each sine mode over the strip and project the initial raised cosine exactly.
    q = (np.arange(200) + 0.5) * np.pi / 50
    a = q * 8
    amplitude = 0.4 * np.sin(q * centre) * np.sinc(a / np.pi) / ((1 - (a / np.pi) ** 2) * 50 * q)
    exact = np.sum(amplitude * np.exp(-100 * q**2))
    errors = []
    for n in (50, 100, 200, 400):
        edges = np.linspace(0, 50, n + 1)
        initial = HILL.pulse(edges, centre, 8, 0.2)
        result = HILL.drain(edges, initial, [0, 1, 10, 100])
        np.testing.assert_allclose(result.stored + result.drained, 0.2, atol=1e-10, rtol=0)
        assert np.all(np.diff(result.drained) > 0)
        errors.append(abs(result.stored[1] - exact))
    assert errors[-1] < 2e-6
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.02)


def test_slowest_mode():
    edges = np.linspace(0, 50, 201)
    h = np.sin(np.pi * (edges[1:] + edges[:-1]) / 200)
    result = HILL.drain(edges, h, [10, 0])
    np.testing.assert_allclose(result.head_m[0], h * np.exp(-10 * HILL.late_rate), rtol=6e-6)
    np.testing.assert_array_equal(result.head_m[1], h)


def test_asymmetric_two_cell_hill_and_single_cell():
    for centre, litres in [(8, 105.75), (42, 6.89)]:
        edges = [0, 15, 50]
        initial = HILL.pulse(edges, centre, 8, 0.2)
        result = HILL.drain(edges, initial, [1])
        assert result.drained[0] * 1000 == pytest.approx(litres, abs=0.01)
        assert result.stored[0] + result.drained[0] == pytest.approx(0.2)
    assert HILL.drain([0, 50], [1], [1]).stored[0] == pytest.approx(5 * np.exp(-0.08))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Hillslope(50, 1, 1, 0)
    with pytest.raises(ValueError):
        HILL.pulse([0, 50], 1, 8, 1)
    for edges, h, t in [([0, 0, 50], [1, 1], [0]), ([0, 50], [1, 2], [0]), ([0, 50], [np.nan], [1]), ([0, 50], [0], [-1])]:
        with pytest.raises(ValueError):
            HILL.drain(edges, h, t)


def test_early_profile_can_restart_without_negative_water():
    edges = np.linspace(0, 50, 201)
    initial = HILL.pulse(edges, 42, 8, 0.2)
    early = HILL.drain(edges, initial, [0.001, 1])
    assert np.all(early.head_m >= 0) and np.all(early.drained >= 0)
    later = HILL.drain(edges, early.head_m[0], [0.999])
    np.testing.assert_allclose(later.head_m[0], early.head_m[1], atol=1e-14, rtol=0)
    assert later.stored[0] + later.drained[0] + early.drained[0] == pytest.approx(0.2, abs=1e-10)


def test_conductivity_step():
    # Unit flux through two 25 m cells. Resistances to centres are 1.25 and 6.25.
    edges = [0, 25, 50]
    rates, modes, outlet = HILL.spectrum(edges, cell_k=[5, 1])
    operator = (modes * rates) @ modes.T
    np.testing.assert_allclose(operator @ [1.25, 8.75], [0, 1 / 2.5], atol=1e-14)
    assert outlet == pytest.approx(0.8)
    result = HILL.drain(edges, [1, 0], [1, 10], cell_k=[1, 5])
    np.testing.assert_allclose(result.stored + result.drained, 2.5)
    for bad in ([1], [1, 0], [np.nan, 1]):
        with pytest.raises(ValueError):
            HILL.drain(edges, [1, 0], [1], cell_k=bad)


@pytest.mark.parametrize("cells", [2, 8, 32, 64, 128, 512])
def test_reversed_strips_conserve_pulse(cells):
    edges = np.linspace(0, 50, cells + 1)
    for order in ([5, 0.5], [0.5, 5]):
        k = np.repeat(order, cells // 2)
        for centre in (6.25, 43.75):
            head = HILL.pulse(edges, centre, 6.25, 1)
            result = HILL.drain(edges, head, [1, 10, 100], cell_k=k)
            np.testing.assert_allclose(result.stored + result.drained, 1, atol=1e-7, rtol=0)
