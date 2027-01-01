"""Made-up hourly reports and October years for the MIDAS comparison."""

import gzip

import midas_gusts as gusts
import numpy as np
import pytest


def test_report_counts_are_separate(tmp_path):
    with gzip.open(tmp_path / "reports.csv.gz", "wt") as f:
        f.write("data\nob_end_time,ob_hour_count,max_gust_speed,mean_wind_speed\n"
                "1995-10-01 01:00,1,35,NA\n"
                "1995-10-01 02:00,1,35,0\n"
                "1996-04-01 01:00,1,NA,20\n")
    _, years = gusts.station(tmp_path)
    d = years["1995"]
    assert (d["w_n"], d["w_mean_n"], d["s_n"], d["s_mean_n"]) == (2, 1, 0, 1)


@pytest.mark.parametrize("winter,summer", [(1, 0), (3513, 4392), (4392, 3513)])
def test_sparse_means_exclude_both_maxima(winter, summer, capsys):
    full = dict(w_n=4368, s_n=4392, w_mean_n=3514, s_mean_n=3514, gust=30, mean=20, gf=1.5)
    years = {str(y): full for y in range(1983, 2008) if y != 1995}
    # October 1995 includes a leap February. A thirteenth year would move both averages.
    years["1995"] = dict(full, w_mean_n=winter, s_mean_n=summer, gust=60, mean=40)
    gusts.eras({"a": years}, {"a": {}})
    output = capsys.readouterr().out
    for key in ("gust", "mean"):
        assert f"{key}: median +0.000, mean +0.000, 1 stations" in output


def test_inclusive_band_and_worst_ten_year_miss():
    p50 = np.array([44., 36., 40., 44.01])
    p10 = gusts.storm.gust(p50, 0.9)
    o10 = p10.copy()
    o10[2] /= 1.2
    e = gusts.errors(p50, np.full(4, 40.), o10)
    assert e.both == 2
    assert e.worst50 == pytest.approx(0.10025)
    assert e.worst10 == pytest.approx(0.2)
    assert not gusts.errors(p50[:2], np.full(2, 40.), o10[:2]).all_below


@pytest.mark.parametrize("n, least, passed", [(9, 20, True), (10, 25, False)])
def test_climate_fallback_and_separate_station_mark(n, least, passed, capsys):
    site = dict(x=300000, y=300000, lift=0.)
    p = float(gusts.storm.fifty_year_gust(**site, **gusts.CANDIDATE))
    good = dict(site, g50=p, g10=float(gusts.storm.gust(p, .9)), sp=.075)
    # The ten-year miss leaves the aggregate mark intact on the fallback panel.
    miss = dict(good, g10=good["g10"] / 1.2)
    long_records = [dict(good, sp=.09)] * n
    short = long_records + [good] * 10 + [miss]
    gusts.forecast(long_records, short, short)
    output = capsys.readouterr().out
    assert f"at least {least} years" in output
    assert "climate gust marks met True, median spread" in output
    assert f"in band {passed}" in output
    assert f"climate: forecast marks met {passed}" in output
    assert "whole record: forecast marks met True" in output
    assert "candidate 20.0%, station mean" in output
    assert "candidate below 10% everywhere False" in output


def test_minimax_balances_a_ten_year_miss_against_a_fifty_year_miss():
    p50 = np.array([40., 40.])
    o50 = np.array([50., 40.])
    o10 = gusts.storm.gust(p50, 0.9) / [1., 1.3]
    rise, floor = gusts.minimax(p50, o50, o10)
    assert rise == pytest.approx(2 / (0.8 + 1.3))
    assert floor == pytest.approx(1 - 0.8 * rise)
    assert floor == pytest.approx(1.3 * rise - 1)


def test_skyline_uses_highest_upwind_slope_and_ignores_downhill():
    m = int(gusts.HILL_REACH_M / gusts.LIFT_M)
    z = np.zeros((2 * m + 1, 2 * m + 1))
    z[m, m] = 20
    z[m, m + 3] = 500  # east, outside the storm bearings
    assert gusts.horizon(z, m, m) == 0
    z[m, m - 3] = 80
    z[m, m - 6] = 100  # taller but a smaller angle
    assert gusts.horizon(z, m, m) == pytest.approx(60 / (3 * gusts.LIFT_M) / 6)


def test_skyline_replaces_hollow_loss_and_keeps_cap():
    x = y = 300000
    lifts = np.array([.02, -.04, -.04])
    actual = gusts.skyline_gust(x, y, lifts, np.array([0., .01, .5]))
    expected = gusts.storm.fifty_year_gust(x, y, [.02, -.01, -.075], **gusts.CANDIDATE)
    np.testing.assert_allclose(actual, expected)


def test_period_levels_exclude_entire_band_and_fill_missing_years():
    x = y = 300000
    unit = gusts.storm.fifty_year_gust(x, y, 0., rise=1.)
    expected = gusts.storm.gust(unit, np.exp(-np.exp(-np.euler_gamma)))
    site = dict(x=x, y=y, lift=0., years=[1990, 1991])
    donors = [dict(site, reg=1, arr=expected * np.array([.8, 1.2])),
              dict(site, reg=2, arr=expected * np.array([3., 4.]))]
    targets = [dict(reg=2, years=[1991, 1992]), dict(reg=1, years=[1990])]
    pooled, matched, missing = gusts.period_rises(targets, donors)
    np.testing.assert_allclose(pooled, [1., 3.5])
    np.testing.assert_allclose(matched, [(1.2 + gusts.CANDIDATE["rise"]) / 2, 3.])
    assert missing == [1, 0]
    with pytest.raises(ValueError, match="outside"):
        gusts.period_rises(targets, donors[1:])


def test_tail_fit_recovers_station_return_level_in_target_years():
    site = dict(x=300000, y=300000, lift=0., reg=1, years=[1990, 1991, 1992, 1993])
    unit = gusts.storm.fifty_year_gust(site["x"], site["y"], 0., rise=1.)
    peaks = np.array([28., 35., 30., 80.])
    donors = [dict(site, arr=peaks), dict(site, reg=2, arr=peaks * 2)]
    targets = [dict(reg=2, years=site["years"][:3])]
    _, matched, missing = gusts.period_rises(targets, donors, fit_tail=True)
    # The station scorer rounds Euler's constant and the Gumbel quantile.
    assert matched[0] * unit == pytest.approx(gusts.fifty(peaks[:3])[0], abs=.001)
    assert missing == [0]


def test_distance_weights_favour_nearer_station_outside_band():
    target = dict(x=300000, y=190000, reg=0, years=[1990, 1991])
    donors = []
    for y, factor in [(189000, 10.), (210000, 1.), (230000, 2.)]:
        unit = gusts.storm.fifty_year_gust(target["x"], y, 0., rise=1.)
        donors.append(dict(target, y=y, reg=y // 200000, lift=0., arr=unit * factor * np.array([.7, .8])))
    _, matched, _ = gusts.period_rises([target], donors, fit_tail=True, power=1)
    expected = gusts.storm.rise_from_peaks([[.7], [.8]], [1.], fit_tail=True)
    assert matched[0] == pytest.approx(expected * 4 / 3)
    with pytest.raises(ValueError, match="no repeat reference"):
        gusts.period_rises([dict(target, years=[1990])], donors, fit_tail=True)
