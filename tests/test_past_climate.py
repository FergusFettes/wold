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


def test_trace_ii_takes_centuries_of_cells_that_have_every_variable(tmp_path, monkeypatch):
    monkeypatch.setattr(climate, "LAST_BP", 200)
    t = (np.arange(3000) + 0.5) / 12  # years from 250 BP to 1950 + 50, from January
    rows = np.c_[(t - 250) / 1000, np.tile(np.arange(1, 13), 250), np.zeros(3000)]
    (tmp_path / climate.TRACE_II).mkdir()
    for lon, wind_at in ((0.0, 0.0), (-7.5, -3.75)):
        for name in ("TREFHT", "PRECT", "RELHUM.sfc", "CLDTOT", "WIND", "LANDFRAC"):
            rows[:, 2] = np.where(rows[:, 0] < -0.15, 280, np.where(rows[:, 0] < -0.05, 281, 283)) if name == "TREFHT" else 0.5
            np.savez(tmp_path / climate.TRACE_II / f"{name}_53.81_{lon:.2f}.npz", rows=rows, latitude=53.81, longitude=wind_at if name == "WIND" else lon)

    class Folder:
        find = staticmethod(lambda rel: tmp_path / rel)

    la, lo, land, v = climate._trace_ii(Folder)
    assert lo.tolist() == [0.0] and land.tolist() == [0.5]
    assert v["temperature"].shape == (4, 12, 1) and np.allclose(v["temperature"][:, 0, 0] + 273.15, [283, 281, 280, 283])


def test_raw_months_move_todays_by_the_models_own_change_alone(tmp_path, monkeypatch):
    x, y, months = np.array([600_000.0]), np.array([280_000.0]), np.ones((13, 12, 2))
    cells = {"latitude": np.array([52.5, 52.5]), "longitude": np.array([0.0, -3.75])}
    tas = 10 + np.arange(13)[:, None, None] * months / 10
    (tmp_path / "bridge_hadcm3").mkdir()
    np.savez(tmp_path / climate.BRIDGE, **cells, **{"hadcm3_raw/temperature": tas, "hadcm3_raw/precipitation": 50 + 10 * tas, "hadcm3_raw/relative_humidity": 80 * months, "hadcm3_raw/cloudiness": 60 * months})
    monkeypatch.setattr(climate, "modern_step", lambda raw, x, y: (np.zeros((12, 1)), np.ones((12, 1))))
    held = dict(zip(climate.MODEL, (12.0, 60.0, 82.0, 70.0, 3.0), strict=True))
    monkeypatch.setattr(climate, "_snapshots", lambda raw: (np.array([52.25, 52.75]), np.array([0.25, 0.75]), {k: np.full((13, 12, 2, 2), v) for k, v in held.items()}))

    class Folder:
        find = staticmethod(lambda rel: p if (p := tmp_path / rel).exists() else None)

    warm, rain, pet = climate.changes(x, y, Folder, "hadcm3_raw")
    assert np.allclose(warm[:, 3, 0], np.arange(13) / 10) and np.allclose(rain[12], 162 / 150)
    assert np.allclose(pet[0], 1) and (np.diff(pet[:, 6, 0]) > 0).all()
    (tmp_path / climate.BRIDGE).unlink()
    with pytest.raises(FileNotFoundError, match="bridge_gather"):
        climate.changes(x, y, Folder, "hadcm3_raw")


def test_air_is_carried_from_the_lowland_near_by_and_to_height():
    """A layer that falls with height and rises to the east comes out so where it is hidden, and a place has one number whichever others are asked for."""
    from wold.sources.climate import carried_in

    x, y = (v.ravel().astype(float) for v in np.meshgrid(np.arange(60), np.arange(60)))
    high = 100.0 + 90 * np.sin(x / 5) * np.cos(y / 7)
    layer = np.c_[10 - 0.006 * high, 5 - 0.002 * high]
    seen = x < 40
    at = np.c_[x, y]
    got = carried_in(layer[seen], at[seen], high[seen], at[~seen], high[~seen])
    assert np.allclose(got, layer[~seen], atol=1e-6)
    few = np.flatnonzero(~seen)[::97]
    assert np.array_equal(carried_in(layer[seen], at[seen], high[seen], at[few], high[few]), got[::97])


def test_evaporation_from_the_sun_reaches_drowned_land_only_when_asked(monkeypatch):
    """Without `carry` a place that lacks the grids stays empty; with it the place takes its neighbours' air, and the others keep their numbers to the bit."""
    from affine import Affine

    from wold.grid import Grid
    from wold.sources import climate as air

    level = {"tas": 9.0, "tasmax": 13.0, "tasmin": 5.0, "sun": 120.0, "pv": 9.0, "sfcWind": 5.0}
    warmer = np.tile(np.linspace(0, 1, 50), (50, 1))

    def grids(path, name):
        a = np.full((12, 50, 50), level[name]) + (warmer if name in ("tas", "tasmax", "tasmin") else 0)
        a[:, :, 40:] = np.nan
        return a, Affine(1000, 0, 300_000, 0, -1000, 350_000), 1000.0

    monkeypatch.setattr(air, "_uk", grids)
    raw = type("Raw", (), {"get": staticmethod(lambda source, path: path)})()
    grid, high = Grid("EPSG:27700", 1000.0, 330_000, 310_000, 345_000, 320_000), np.full((1230, 660), 20.0)
    without, carried = (air.sunny(raw, grid, np.full(grid.shape, 20.0), **how) for how in ({}, {"carry": high}))
    assert np.isnan(without[:, 10:]).all() and np.isfinite(carried).all()
    assert np.array_equal(without[:, :10], carried[:, :10])
    want = np.zeros(grid.shape, bool)
    want[2:5, 11:13] = True
    some = air.sunny(raw, grid, np.full(grid.shape, 20.0), carry=high, want=want)  # a square has the same whichever others are asked for
    assert np.array_equal(some[want], carried[want]) and np.isnan(some[:, 10:][~want[:, 10:]]).all()
    assert np.abs(carried[:, 10:].sum(-1) / carried[:, [9]].sum(-1) - 1).max() < 0.02
