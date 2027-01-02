"""Days drawn within known months (engine/days.py), on made-up weather."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

import wold
from wold.engine import Engine, Places, water
from wold.engine.days import shares, wet_level


def test_every_month_keeps_its_rain_and_its_warmth():
    rng = np.random.default_rng(0)
    tas, pr = rng.normal(8, 6, (4, 36)), rng.gamma(2, 50, (4, 36))
    pr[0, :3] = 0, 0.01, 2000
    got = wold.drawn_days(tas, pr, seed=3)
    assert got.pr.shape == (4, 36, 31)
    np.testing.assert_allclose(np.nansum(got.pr, -1), pr, rtol=1e-12)
    np.testing.assert_allclose(np.nanmean(got.tas, -1), tas, atol=1e-12)
    assert np.nanmin(got.pr) >= 0
    assert (np.isfinite(got.pr).sum(-1) == got.days).all() and (np.isfinite(got.tas).sum(-1) == got.days).all()
    assert list(got.days[:12]) == [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def test_wetter_months_have_more_wet_days_and_shorter_dry_spells():
    pr = np.array([15.0, 60.0, 120.0, 300.0])[:, None] * np.ones(240)
    wet = np.nan_to_num(wold.drawn_days(np.zeros(240), pr).pr) >= 1
    share = wet.sum((1, 2)) / (365.25 * 20)
    assert (np.diff(share) > 0.1).all()
    # Half a mm a day is wet about one day in seven, ten mm three in four, as gauges have it.
    assert 0.08 < share[0] < 0.22 and 0.65 < share[3] < 0.82


def test_days_go_on_from_where_they_stopped():
    tas, pr = np.zeros((2, 30)), np.array([[30.0], [150.0]]) * np.ones(30)
    whole, carry = wold.drawn_days(tas, pr, seed=5), 0.0
    for k in range(30):
        part = wold.drawn_days(tas[:, k:k + 1], pr[:, k:k + 1], 5, k, carry)
        carry = part.carry
        np.testing.assert_array_equal(part.pr[:, 0], whole.pr[:, k])
        np.testing.assert_array_equal(part.tas[:, 0], whole.tas[:, k])
    assert carry == whole.carry


def test_wet_days_are_mild_in_winter_and_cool_in_summer():
    d = wold.drawn_days(np.zeros(2400), np.full(2400, 80.0))
    tied = [np.corrcoef(*(np.concatenate([x[m::12][:, :28].ravel() for m in months]) for x in (d.tas, d.pr)))[0, 1] for months in ((11, 0), (5, 6))]
    assert tied[0] > 0.15 and tied[1] < -0.08


@pytest.mark.parametrize("bad", [-1.0, np.nan])
def test_rain_must_be_known(bad):
    with pytest.raises(ValueError, match="rain"):
        wold.drawn_days(np.zeros(2), np.array([1.0, bad]))


def test_the_hidden_rule_is_not_taken_for_shares():
    with pytest.raises(ValueError, match="drawn_days"):
        water.drift_weather("drifts_drawn", 12, 0)


def test_snow_in_the_engine_falls_on_the_same_days_as_the_public_function_draws():
    area = np.ones((2, 1))
    p = Places(["dry", "wet"], ["lower_slope"], area, area * 0.8, area * 10.0, area * 0.2, np.full_like(area, "silt_loam", dtype=object), elevation=np.array([100.0, 100.0]))
    t = np.array([-3, -2, 2, 6, 10, 13, 15, 14, 11, 7, 2, -1.0])
    clim = {"tas": np.broadcast_to(t, (1, 2, 12)), "pr": np.array([20.0, 200.0])[None, :, None] * np.ones(12), "pet": np.full((1, 2, 12), 20.0)}
    e = Engine(p, ["simple"], ["off"], ["off"], cover="grass", snow="drifts_drawn", snow_seed=4)
    e.year(clim)
    assert np.abs(e.residual()).max() < 1e-9
    d = wold.drawn_days(clim["tas"][0], clim["pr"][0], seed=4)
    ordinary = water.SnowDays(d.days, np.nan_to_num((d.tas[0] - t[:, None]) / water.DAY_SPREAD), np.nan_to_num(d.pr[1] / 200.0))
    rule = water.PatchRule(wold.VALUE["melt_open"], water.SNOW_RELIEF_MM, 0.0, water.DAY_SPREAD, water.SNOW_LEAST_MM)
    cover, _, _ = water.snow_patches(t[:, None], np.full((12, 1), 200.0), np.zeros(1), np.zeros(1), ordinary, rule)
    np.testing.assert_array_equal(e.snow_days[0, 1, 0], cover[:, 0])
    assert cover.sum() > 0


def test_no_rain_is_no_wet_day():
    assert wet_level(np.array([0.0]), np.array([31]))[0] == -np.inf


def test_a_month_with_no_day_over_the_level_rains_on_its_wettest():
    out = np.zeros(4)
    shares(np.array([-1.0, 0.5, 0.2, 9.0]), -2.0, 3, out)
    assert out.tolist() == [0, 1, 0, 0]


def test_a_month_without_rain_is_scored_and_lends_nothing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "experiments"))
    import drawn_days as script

    days = [date(1971, 1, 1) + timedelta(i) for i in range(90)]  # January to March
    fell = {d: 0.0 if d.month == 2 else 2.0 for d in days}
    months = script.whole_months(fell, {}, 3)
    assert list(months) == [0, 1, 2] and months[1][0].sum() == 0
    assert script.longest(np.r_[months[0][0], months[1][0]] < 1) == 28
    lend = script.borrowed({"a": (0, months), "b": (0, {k + 12: v for k, v in months.items()})}, 0)
    np.testing.assert_allclose(lend("a", 0, months[0][0]).sum(), 62)


def test_snow_is_scored_only_where_the_days_are_whole_since_october(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "experiments"))
    import drawn_days as script

    whole = np.ones(36, bool)
    whole[[7, 23]] = False  # August 1971 does not count, December 1972 does
    kept = script.since_october(whole)
    assert np.flatnonzero(kept).tolist() == [9, 10, 11, 12, 13, 14, 15, 21, 22, 33, 34, 35]
