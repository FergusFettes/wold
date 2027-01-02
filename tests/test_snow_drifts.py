"""Two patches on made-up days."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from snow_days import LEAST_MM, SPREAD, lying_by_day
from snow_drifts import patches, station_days, weather, wet_days

from wold import rivers
from wold.engine import Engine, Places
from wold.engine.water import T_RAIN, T_SNOW, snow_days_weather, snow_exposure


def test_station_days_count_only_october_through_april():
    monthly = np.eye(12)
    np.testing.assert_array_equal(station_days(monthly), [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1])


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


def test_wet_days_favour_mild_days_and_spells_persist_longer_than_independent():
    w = weather(range(2000, 2030), 0)
    days, noise, _ = w
    valid = np.arange(31)[None, :] < days[:, None]
    _, _, ind = wet_days(w, 0, 0.0)
    _, _, spl = wet_days(w, 0, 0.5)
    for arr in (ind, spl):
        wet = arr > 0
        mild = valid & (noise > 1.0)
        cold = valid & (noise < -1.0)
        assert wet[mild].mean() > wet[cold].mean() + 0.15
    # Conditional probability of a wet day following a wet day is higher with spells.
    p_ind = np.mean((ind[:, 1:] > 0)[(ind[:, :-1] > 0) & valid[:, 1:]])
    p_spl = np.mean((spl[:, 1:] > 0)[(spl[:, :-1] > 0) & valid[:, 1:]])
    assert p_spl > p_ind + 0.10


def _test_places(elevation):
    n = len(elevation)
    one = np.ones((n, 1))
    return Places(
        [f"p{i}" for i in range(n)],
        ["lower_slope"],
        one,
        one * 0.8,
        one * 10.0,
        one * 0.2,
        np.full((n, 1), "silt_loam"),
        elevation=np.asarray(elevation, float),
    )


def _cold_climate(n):
    m = np.arange(12)
    tas = np.broadcast_to(-1.0 + 5.0 * (1 - np.cos(m * np.pi / 6)), (1, n, 12)).copy()
    pr = np.full((1, n, 12), 140.0)
    pet = np.broadcast_to(10.0 + 40.0 * (1 - np.cos(m * np.pi / 6)), (1, n, 12)).copy()
    return {"tas": tas, "pr": pr, "pet": pet}


@pytest.mark.parametrize("rule", ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "drifts_drawn"))
@pytest.mark.parametrize("melt", ("forclim", "unknown"))
def test_daily_snow_requires_degree_days(rule, melt):
    with pytest.raises(ValueError, match="degree_days"):
        Engine(_test_places([300.0]), ["simple"], ["off"], ["off"], snow=rule, melt=melt)


@pytest.mark.parametrize("rule", ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "drifts_drawn"))
@pytest.mark.parametrize("soil", ("simple", "detailed"))
@pytest.mark.parametrize("cover", ("grass", "forest"))
def test_engine_daily_snow_conserves_water_and_matches_month_by_month(rule, soil, cover):
    p = _test_places([100.0, 500.0])
    clim = _cold_climate(2)
    whole = Engine(p, [soil], ["simple"], ["off"], cover=cover, snow=rule, snow_seed=1)
    step = Engine(p, [soil], ["simple"], ["off"], cover=cover, snow=rule, snow_seed=1)
    for _ in range(2):
        out_w = whole.year(clim, keep=False)
        out_s = step.year(clim, keep=True)
    assert np.abs(whole.residual()).max() < 1e-9
    assert np.abs(step.residual()).max() < 1e-9
    for k in ("index", "wetness", "water_depth"):
        np.testing.assert_allclose(out_w[k], out_s[k], atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(whole.state["snow"], step.state["snow"], atol=1e-12)
    np.testing.assert_allclose(whole.snow_days, step.snow_days, atol=1e-12)
    np.testing.assert_allclose(whole.snow_bare, step.snow_bare, atol=1e-12)
    if cover == "forest":
        assert np.all(whole._snow_excess == 0.0)
    else:
        assert whole._snow_excess[0, 0, 0] == 0.0


def test_engine_drifts_cut_high_cover_keep_water_and_round_trip_settings():
    p = _test_places([100.0, 500.0])
    clim = _cold_climate(2)
    e = Engine(p, ["simple"], ["off"], ["off"], cover="grass", snow="drifts", snow_seed=2, snow_relief=240.0)
    again = Engine(p, **json.loads(json.dumps(e.settings())))
    assert again.settings() == e.settings()
    e.year(clim)
    again.year(clim)
    np.testing.assert_array_equal(e.snow_days, again.snow_days)
    np.testing.assert_array_equal(e.state["snow"], again.state["snow"])
    # High exposed cell has fewer covered days than the sheltered low cell with identical climate.
    assert e.snow_days[0, 1, 0].sum() < e.snow_days[0, 0, 0].sum()
    # Edit snow down to zero clamps drift excess and keeps balance exact.
    e.edit("snow", -1e6, "clear")
    assert np.all(e.state["snow"] == 0.0) and np.all(e._snow_excess == 0.0)
    assert np.abs(e.residual()).max() < 1e-9


def test_engine_rejects_unknown_snow_rule_and_weather_splits_identically():
    p = _test_places([300.0])
    with pytest.raises(ValueError, match="snow rule"):
        Engine(p, ["simple"], ["off"], ["off"], snow="unknown")
    w_all, ar_all = snow_days_weather(12, seed=3, persistence=0.5)
    ar = 0.0
    days, noise, rain = [], [], []
    for m in range(12):
        w_m, ar = snow_days_weather(1, seed=3, start_month=m, ar_prev=ar, persistence=0.5)
        days.append(w_m.days)
        noise.append(w_m.noise)
        rain.append(w_m.rain)
    assert ar == ar_all
    np.testing.assert_array_equal(w_all.days, np.concatenate(days))
    np.testing.assert_array_equal(w_all.noise, np.concatenate(noise))
    np.testing.assert_array_equal(w_all.rain, np.concatenate(rain))


def test_rivers_monthly_runoff_accepts_daily_drift_snow():
    clim = _cold_climate(2)
    q = rivers.monthly_runoff(
        clim["tas"][0], clim["pr"][0], clim["pet"][0],
        elevation=np.array([100.0, 500.0]), hill_lift=np.array([-0.05, 0.05]), snow="drifts", snow_seed=0, settle=1,
    )
    assert q.shape == (2, 12) and np.isfinite(q).all() and (q >= 0).all()


@pytest.mark.parametrize("rule", ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "drifts_drawn"))
@pytest.mark.parametrize("height", [None, np.array([np.nan]), np.array([np.inf]), np.array([])])
def test_daily_snow_requires_one_finite_height_per_place(rule, height):
    p = _test_places([500.0])
    p.elevation = height
    with pytest.raises(ValueError, match="elevation"):
        Engine(p, ["simple"], ["off"], ["off"], snow=rule)


def test_snow_exposure_matches_elevation_on_flat_ground_and_shelters_valleys():
    z = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    flat = np.clip((z - 200.0) / 200.0, 0.0, 1.0)
    np.testing.assert_allclose(snow_exposure(z, None), flat, atol=1e-12)
    np.testing.assert_allclose(snow_exposure(z, np.zeros_like(z)), flat, atol=1e-12)
    # Sheltered valley at 300 m has lower exposure than flat ground; exposed ridge has higher.
    valley = snow_exposure(np.array([300.0]), np.array([-0.05]))[0]
    ridge = snow_exposure(np.array([300.0]), np.array([0.05]))[0]
    assert valley < 0.5 < ridge <= 1.0
    # 2D per-habitat hill_lift broadcasts against 1D elevation.
    two = snow_exposure(np.array([300.0]), np.array([[-0.05, 0.05]]))
    assert two.shape == (1, 2) and two[0, 0] == valley and two[0, 1] == ridge


@pytest.mark.parametrize("rule", ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "drifts_drawn"))
def test_engine_hill_lift_shelters_valleys_and_validates_active_ground(rule):
    # Two habitats at identical elevation (340 m): sheltered valley vs exposed ridge.
    area = np.array([[0.5, 0.5]])
    p = Places(
        ["glen"],
        ["valley_floor", "upper_slope"],
        area,
        np.ones_like(area) * 0.8,
        np.ones_like(area) * 10.0,
        np.ones_like(area) * 0.2,
        np.full_like(area, "silt_loam", dtype=object),
        elevation=np.array([340.0]),
        hill_lift=np.array([[-0.07, 0.05]]),
    )
    clim = _cold_climate(1)
    e = Engine(p, ["simple"], ["off"], ["off"], cover="grass", snow=rule, snow_seed=0)
    e.year(clim)
    assert np.abs(e.residual()).max() < 1e-9
    # Sheltered habitat keeps more snow-covered days than exposed ridge at the same elevation.
    assert e.snow_days[0, 0, 0].sum() > e.snow_days[0, 0, 1].sum()

    # NaN on zero-area habitat is allowed; NaN on active habitat or wrong shape raises.
    p_absent = Places(
        ["glen"], ["valley_floor", "upper_slope"], np.array([[1.0, 0.0]]),
        np.ones_like(area) * 0.8, np.ones_like(area) * 10.0, np.ones_like(area) * 0.2,
        np.full_like(area, "silt_loam", dtype=object),
        elevation=np.array([340.0]), hill_lift=np.array([[-0.05, np.nan]]),
    )
    Engine(p_absent, ["simple"], ["off"], ["off"], snow=rule).year(clim)

    for bad in (np.array([[np.nan, 0.0]]), np.array([np.inf]), np.array([0.0, 0.0])):
        p_bad = Places(
            ["glen"], ["valley_floor", "upper_slope"], area,
            np.ones_like(area) * 0.8, np.ones_like(area) * 10.0, np.ones_like(area) * 0.2,
            np.full_like(area, "silt_loam", dtype=object),
            elevation=np.array([340.0]), hill_lift=bad,
        )
        with pytest.raises(ValueError, match="hill_lift"):
            Engine(p_bad, ["simple"], ["off"], ["off"], snow=rule)


def test_bursts_preserve_months_and_resume_with_the_same_cold_spells():
    wet, _ = snow_days_weather(24, seed=33, persistence=0.5)
    burst, end = snow_days_weather(24, seed=33, bursts=True)
    np.testing.assert_array_equal(burst.noise, wet.noise)
    np.testing.assert_allclose(burst.noise.sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(burst.rain.sum(1), 1, atol=1e-12)
    assert (burst.rain >= 0).all()
    assert not np.array_equal(burst.rain, wet.rain)
    for k, n in enumerate(burst.days):
        assert not burst.rain[k, n:].any()
    _, state = snow_days_weather(7, seed=33, bursts=True)
    rest, resumed = snow_days_weather(17, seed=33, start_month=7, ar_prev=state, bursts=True)
    assert end == resumed
    np.testing.assert_array_equal(rest.rain, burst.rain[7:])
    np.testing.assert_array_equal(rest.noise, burst.noise[7:])


@pytest.mark.parametrize("fraction", [-0.01, 1.01, np.nan])
def test_snow_transfer_is_a_fraction(fraction):
    with pytest.raises(ValueError, match="snow_transfer"):
        Engine(_test_places([500.0]), ["simple"], ["off"], ["off"], snow="drifts_wet", snow_transfer=fraction)


@pytest.mark.parametrize("rule", ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "drifts_drawn"))
def test_snow_transfer_moves_only_exposed_snow(rule):
    p = _test_places([100.0, 500.0])
    clim = _cold_climate(2)
    runs = []
    for fraction in (0.0, 0.7):
        e = Engine(p, ["simple"], ["off"], ["off"], cover="grass", snow=rule, snow_transfer=fraction)
        assert e.settings()["snow_transfer"] == fraction
        e.year(clim)
        assert np.abs(e.residual()).max() < 1e-7
        runs.append(e.snow_days[0, :, 0].sum(1))
    assert runs[0][0] == runs[0][1] == runs[1][0]
    assert runs[1][1] < runs[0][1]


@pytest.mark.parametrize("taper", [False, True])
@pytest.mark.parametrize("snow", ["drifts_wet", "drifts_spells", "drifts_joined"])
def test_grid_snow_cover_matches_engine_with_fitted_transfer(taper, snow):
    from wold.engine import water
    from wold.engine.params import VALUE

    heights = np.array([100., 300., 500.])
    clim = _cold_climate(3)
    engine = Engine(_test_places(heights), ["fine"], ["off"], ["off"], cover="grass", snow=snow, snow_transfer=0.7, snow_seed=2, snow_taper=taper)
    assert engine.settings()["snow_taper"] is taper
    engine.year(clim)
    exposure = snow_exposure(heights)
    draws, _ = snow_days_weather(12, seed=2, persistence=water.SNOW_WET_PERSIST, bursts=snow != "drifts_wet", shape=1.0, joined=snow == "drifts_joined")
    rule = water.PatchRule(VALUE["melt_open"], water.SNOW_RELIEF_MM, 0., water.DAY_SPREAD, water.SNOW_LEAST_MM)
    cover, _, _ = water.snow_patches(clim["tas"][0].T, clim["pr"][0].T, 0.7 * exposure, exposure, draws, rule, taper)
    np.testing.assert_array_equal(engine.snow_days[0, :, 0], cover.T)


def test_taper_keeps_half_the_moveable_snow_at_half_the_rain_threshold():
    from wold.engine import water

    # One day without thaw. Halfway to rain, half the usual transfer stays put.
    t = np.array([[[0.], [T_RAIN / 2], [T_RAIN]]])
    unit = np.ones((1, 3, 1))
    weather = water.SnowDays(np.array([1]), np.zeros((1, 1)), np.ones((1, 1)))
    bare, drift = unit * 0, unit * 0
    _, liquid, _ = water.snow_step(
        t, unit[..., None] * 40, unit * 0, unit * 0.8, 240., bare, drift,
        np.array([True]), weather, True,
    )
    # 30, 15 and 0 mm fall as snow. Move 80%, 40% and nothing.
    np.testing.assert_allclose(bare.ravel(), [6., 9., 0.])
    np.testing.assert_allclose(liquid[..., 0] + bare * 0.75 + drift * 0.25, 40., atol=1e-7, rtol=0)


def test_meltwater_follows_each_patch_until_it_disappears():
    from wold.engine import water

    one = np.ones((1, 1, 1))
    weather = water.SnowDays(np.array([1]), np.zeros((1, 1)), np.ones((1, 1)))
    bare, drift = one * 11, one * 21
    held = np.zeros((2, 1, 1, 1))

    def thaw(degrees):
        _, liquid, depth = water.snow_step(
            one * degrees, one[..., None] * 0, one, one * 0, 240., bare, drift,
            np.array([True]), weather, retention=0.05, held=held,
        )
        return liquid.item(), depth.item()

    assert thaw(1) == (0.375, 10)
    np.testing.assert_array_equal(held.ravel(), [0.5, 1])
    assert thaw(10) == (10.5, 0)
    np.testing.assert_array_equal(held.ravel(), [0, 0.5])
    assert thaw(10) == (2.625, 0)
    assert not held.any()


@pytest.mark.parametrize("rule, fraction", [("month_mean", 0.05), ("drifts", -1), ("drifts", np.nan), ("drifts", 1.1)])
def test_invalid_meltwater_rule(rule, fraction):
    with pytest.raises(ValueError, match="snow_retention"):
        Engine(_test_places([500.]), ["simple"], ["off"], ["off"], snow=rule, snow_retention=fraction)


def test_retention_changes_total_water_but_keeps_solid_depth_and_days():
    p = _test_places([100., 500.])
    clim = _cold_climate(2)
    dry, wet = [
        Engine(p, ["simple"], ["off"], ["off"], cover="grass", snow="drifts_wet",
               snow_transfer=0.7, snow_retention=capacity)
        for capacity in (0., 0.05)
    ]
    assert wet.settings()["snow_retention"] == 0.05
    for _ in range(2):
        dry.year(clim)
        wet.year(clim, keep=True)
        np.testing.assert_array_equal(wet.snow_days, dry.snow_days)
        np.testing.assert_allclose(wet.snow_bare, dry.snow_bare, atol=1e-10)
        bare, drift = wet._snow_liquid
        np.testing.assert_allclose(wet.state["snow"] - dry.state["snow"], 0.75 * bare + 0.25 * drift, atol=1e-10)
    assert wet._snow_liquid.max() > 0
    before = wet._snow_liquid.copy()
    wet.edit("snow", -0.5 * wet.state["snow"], "halve")
    np.testing.assert_allclose(wet._snow_liquid, before / 2)
    wet.edit("snow", -1e6, "clear")
    assert not wet._snow_liquid.any()
    assert np.abs(wet.residual()).max() < 1e-9


@pytest.mark.parametrize("rule, multiplier", [("month_mean", 2), ("drifts", 0.9), ("drifts", np.nan), ("drifts", np.inf)])
def test_invalid_drift_melt(rule, multiplier):
    with pytest.raises(ValueError, match="snow_drift_melt"):
        Engine(_test_places([500.]), ["simple"], ["off"], ["off"], snow=rule, snow_drift_melt=multiplier)


def test_faster_melt_stops_when_the_hollow_is_level():
    from wold.engine import water

    t = np.array([[-2.], [1.], [3.], [8.]])
    p = np.array([[12.], [0.], [0.], [0.]])
    weather = water.SnowDays(np.ones(4, int), np.zeros_like(t), np.ones_like(t))
    rule = water.PatchRule(1., 240., 0., 0., 1.)
    cover, liquid, store = water.snow_patches(
        t, p, np.array([1 / 16]), np.ones(1), weather, rule, drift_melt=2.,
    )
    # Start at 11.25 and 14.25 mm. The second thaw closes the remaining
    # 2 mm gap, so the hollow melts 5 mm rather than 6.
    np.testing.assert_array_equal(liquid.ravel(), [0., 1.25, 3.5, 7.25])
    np.testing.assert_array_equal(store, (p - liquid).cumsum(0))
    one = np.ones((1, 1, 1))
    bare, drift = one * 0, one * 0
    days, runoff, _ = water.snow_step(
        t.reshape(1, 1, 4), p.reshape(1, 1, 1, 4), one, one / 16, 240.,
        bare, drift, np.array([True]), weather, drift_melt=2.,
    )
    np.testing.assert_array_equal(days.ravel(), cover.ravel())
    np.testing.assert_array_equal(runoff.ravel(), liquid.ravel())
    assert bare.item() == drift.item() == 0.


@pytest.mark.parametrize("rain_heat", [False, True])
def test_drift_melt_with_retention_conserves_across_years(rain_heat):
    engine = Engine(_test_places([100., 500.]), ["simple"], ["off"], ["off"],
                    cover="grass", snow="drifts_wet", snow_transfer=0.7,
                    snow_drift_melt=2., snow_retention=0.05, snow_rain_heat=rain_heat)
    assert engine.settings()["snow_drift_melt"] == 2.
    for _ in range(3):
        engine.year(_cold_climate(2))
        assert np.abs(engine.residual()).max() < 1e-7


def test_spare_thaw_waits_for_clear_ground_and_respects_area():
    from wold.engine import water

    t = np.array([[-2.], [1.], [2.25], [1.], [8.]])
    p = np.array([[6.], [0.], [0.], [0.], [0.]])
    weather = water.SnowDays(np.ones(5, int), np.zeros_like(t), np.ones_like(t))
    rule = water.PatchRule(1., 240., 0., 0., 1.)
    cover, liquid, store = water.snow_patches(
        t, p, np.array([0.5]), np.ones(1), weather, rule, spare_thaw=True,
    )
    # 3 and 15 mm. After 1 mm thaw, clearing 2 mm leaves 0.25 mm
    # spare, worth 0.75 mm in the hollow. Next day hits the rate cap.
    np.testing.assert_array_equal(liquid.ravel(), [0., 1., 2.25, 0.5, 2.25])
    np.testing.assert_array_equal(store, (p - liquid).cumsum(0))
    one = np.ones((1, 1, 1))
    days, runoff, _ = water.snow_step(
        t.reshape(1, 1, 5), p.reshape(1, 1, 1, 5), one, one / 2, 240.,
        one * 0, one * 0, np.array([True]), weather, spare_thaw=True,
    )
    np.testing.assert_array_equal(days.ravel(), cover.ravel())
    np.testing.assert_array_equal(runoff.ravel(), liquid.ravel())


@pytest.mark.parametrize("rule,multiplier", [("month_mean", 1.), ("drifts_wet", 2.)])
def test_spare_thaw_requires_ordinary_daily_melt(rule, multiplier):
    with pytest.raises(ValueError, match="snow_spare_thaw"):
        Engine(_test_places([500.]), ["simple"], ["off"], ["off"],
               snow=rule, snow_spare_thaw=True, snow_drift_melt=multiplier)


def test_spare_thaw_with_liquid_carryover():
    engine = Engine(_test_places([100., 500.]), ["simple"], ["off"], ["off"],
                    cover="grass", snow="drifts_wet", snow_transfer=0.7,
                    snow_spare_thaw=True, snow_retention=0.05)
    assert engine.settings()["snow_spare_thaw"] is True
    for _ in range(3):
        engine.year(_cold_climate(2))
        assert np.abs(engine.residual()).max() < 1e-7


@pytest.mark.parametrize("rule, latitude", [
    ("month_mean", [55.]), ("drifts", None), ("drifts", [np.nan]),
    ("drifts", [91.]), ("drifts", [55., 56.]),
])
def test_daylight_needs_daily_snow_and_valid_latitudes(rule, latitude):
    p = _test_places([500.])
    p.latitude = None if latitude is None else np.array(latitude)
    with pytest.raises(ValueError, match="snow_daylight"):
        Engine(p, ["simple"], ["off"], ["off"], snow=rule, snow_daylight=True)


def test_daylight_follows_month_and_latitude_in_both_kernels():
    from wold.engine import water
    from wold.sources.climate import day_length

    p = _test_places([500., 500.])
    p.latitude = np.array([0., 58.])
    whole = Engine(p, ["simple"], ["off"], ["off"], cover="grass",
                   snow="drifts_wet", snow_daylight=True)
    step = Engine(p, **whole.settings())
    assert step.snow_daylight
    climate = _cold_climate(2)
    for _ in range(2):
        whole.year(climate)
        step.year(climate, keep=True)
        np.testing.assert_allclose(whole.snow_bare, step.snow_bare, rtol=0, atol=1e-12)
        assert np.abs(whole.residual()).max() < 1e-7
    assert whole.snow_bare[0, 1, 0, 0] > whole.snow_bare[0, 0, 0, 0]

    # A snowfall followed by one degree-day while both patches are covered.
    t = np.array([[-2., -2.], [1., 1.]])
    rain = np.array([[20., 20.], [0., 0.]])
    weather = water.SnowDays(np.ones(2, int), np.zeros_like(t), np.ones_like(t))
    scale = day_length(p.latitude) / 12
    unit = np.ones((1, 2, 1))
    _, liquid, _ = water.snow_step(
        t.T[None], rain.T[None, :, None], unit, unit / 2, 240.,
        unit * 0, unit * 0, np.array([True]), weather, thaw_scale=scale,
    )
    _, grid, _ = water.snow_patches(
        t, rain, np.full(2, 0.5), np.ones(2), weather,
        water.PatchRule(1., 240., 0., 0., 1.), thaw_scale=scale,
    )
    np.testing.assert_allclose(grid[1], scale[:, 1])
    np.testing.assert_array_equal(grid.T, liquid[0, :, 0])


def test_rain_heat_only_from_liquid_part_and_limited_by_snow():
    from wold.engine import water

    # First lay 20 mm of snow. At 1 C half the precipitation is liquid.
    t = np.array([[-2.], [1.], [4.], [5.]])
    p = np.array([[20.], [10.], [0.], [100.]])
    weather = water.SnowDays(np.ones(4, int), np.zeros_like(t), np.ones_like(t))
    unit = np.ones((1, 1, 1))
    _, liquid, _ = water.snow_step(
        t.T[None], p.T[None, :, None], unit, unit / 2, 240.,
        unit * 0, unit * 0, np.array([True]), weather, rain_heat=True,
    )
    _, grid, store = water.snow_patches(
        t, p, np.array([0.5]), np.ones(1), weather,
        water.PatchRule(1., 240., 0., 0., 1.), rain_heat=True,
    )
    np.testing.assert_allclose(grid.ravel()[:3], [0., 6. + 5 * 4.18 / 334, 4.])
    np.testing.assert_array_equal(grid.T, liquid[0, :, 0])
    np.testing.assert_allclose((p - grid).cumsum(), store.ravel(), atol=1e-7)
    assert 100 < grid[-1, 0] < 100 + 5 + 500 * 4.18 / 334


def test_rain_heat_setting_requires_daily_snow_and_moves_engine():
    p = _test_places([500.])
    with pytest.raises(ValueError, match="snow_rain_heat"):
        Engine(p, ["simple"], ["off"], ["off"], snow_rain_heat=True)
    ordinary = Engine(p, ["simple"], ["off"], ["off"], snow="drifts_wet")
    warm = Engine(p, **dict(ordinary.settings(), snow_rain_heat=True))
    assert warm.settings()["snow_rain_heat"]
    for engine in (ordinary, warm):
        engine.year(_cold_climate(1))
        assert np.abs(engine.residual()).max() < 1e-7
    assert np.any(warm.snow_bare < ordinary.snow_bare)

@pytest.mark.parametrize("persistence", [0.5, 1.0])
def test_joined_wetness_replays_across_year_and_whole_repeated_months(persistence):
    args = dict(seed=0, persistence=persistence, bursts=True, shape=1.)
    reset, end = snow_days_weather(24, **args)
    whole, joined_end = snow_days_weather(24, joined=True, **args)
    assert joined_end == end
    np.testing.assert_array_equal(whole.noise, reset.noise)
    np.testing.assert_array_equal(whole.rain[0], reset.rain[0])
    assert np.any(whole.rain != reset.rain)
    np.testing.assert_allclose(whole.rain.sum(1), 1., atol=1e-14, rtol=0)
    state = 0.
    for i in range(24):
        part, state = snow_days_weather(1, start_month=i, ar_prev=state, joined=True, **args)
        np.testing.assert_array_equal(part.rain[0], whole.rain[i])
    assert state == end


def test_excess_wind_keeps_drift_threshold_and_changes_transport():
    heights = np.array([150., 200., 300., 500.])
    lift = np.broadcast_to([-.05, 0., .05], (4, 3))
    exposure = snow_exposure(heights, lift, excess_wind=True)
    np.testing.assert_array_equal(exposure[:2], 0.)
    np.testing.assert_allclose(exposure[:, 1], snow_exposure(heights))
    assert 0 < exposure[2, 0] < .5 < exposure[2, 2] < 1
    assert exposure[3, 2] == 1
    p = _test_places([300.])
    with pytest.raises(ValueError, match="hill_lift"):
        Engine(p, ["simple"], ["off"], ["off"], snow="drifts_spells", snow_excess_wind=True)
    p.hill_lift = np.array([-.05])
    with pytest.raises(ValueError, match="daily snow"):
        Engine(p, ["simple"], ["off"], ["off"], snow_excess_wind=True)
    ordinary = Engine(p, ["simple"], ["off"], ["off"], snow="drifts_spells", cover="grass")
    trial = Engine(p, **dict(ordinary.settings(), snow_excess_wind=True))
    assert trial.settings()["snow_excess_wind"]
    for engine in (ordinary, trial):
        engine.year(_cold_climate(1))
        assert np.abs(engine.residual()).max() < 1e-7
    assert np.any(trial.snow_bare < ordinary.snow_bare)


def test_snow_terrain_lookup_uses_north_up_cells_and_rejects_wraparound():
    from snow_build import lift_at

    terrain = np.arange(6).reshape(2, 3)
    assert lift_at(terrain, 2500., 500.) == 5
    np.testing.assert_array_equal(lift_at(terrain, [500., 1000.], [1000., 999.]), [0, 4])
    with pytest.raises(ValueError):
        lift_at(terrain, -1., 500.)
