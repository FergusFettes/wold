"""Made-up hourly reports and October years for the MIDAS comparison."""

import gzip

import midas_gusts as gusts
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
