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


def test_centuries_and_thousand_years_are_read_at_their_own_dates():
    for n in (13, 121):
        age = np.linspace(0, 12_000, n)
        assert all(np.isclose(climate._between(age, a), a) for a in (0, 50, 6990, 11_950, 12_000))


def test_trace_fills_a_missing_month_from_the_centuries_beside_it(tmp_path, monkeypatch):
    monkeypatch.setattr(climate, "LAST_BP", 300)
    (tmp_path / climate.TRACE).mkdir()
    for k in range(4):
        v = {f"{n}_{m:02d}": np.full((2, 3), a, "u2") for m in range(1, 13) for n, a in (("tasmin", 2800 + 10 * k), ("tasmax", 2900 + 10 * k), ("pr", 0 if m == 1 else 50))}
        if k == 2:
            del v["tasmax_07"]
        np.savez(tmp_path / climate.TRACE / f"{100 * k:05d}.npz", latitude=np.zeros(2), longitude=np.zeros(3), **v)

    class Folder:
        find = staticmethod(lambda rel: p if (p := tmp_path / rel).exists() else None)

    _, _, tas, pr = climate._trace(Folder)
    assert np.allclose(tas[:, 6, 0, 0], np.array([285, 286, 287, 288]) - 273.15) and pr[0, 0, 0, 0] == 0  # a month without rain is a value, not a gap
    monkeypatch.setattr(climate, "LAST_BP", 400)
    with pytest.raises(FileNotFoundError, match="1 of 5"):
        climate._trace(Folder)
