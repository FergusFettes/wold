"""Synthetic ISD reports and downloads for the lowland gust comparison."""

import gzip
import io
from urllib.error import HTTPError

import low_gusts as gusts
import pytest


def report(groups, header="AAXX 01004 ", wind="81220"):
    prefix = "000012345099999200101010000".ljust(41) + "FM-12"
    syn = f"{header}12345 12345 {wind} 333 {groups}="
    return f"{prefix}REMSYN{len(syn):03d}{syn}"


@pytest.mark.parametrize("iw, unit", [("0", 1), ("1", 1), ("3", gusts.KNOT), ("4", gusts.KNOT)])
def test_hourly_units(iw, unit):
    line = report("91050 90710 91130", f"AAXX  0100{iw} ")
    assert gusts.hourly_gust(line, 15) == (30 * unit, iw)


@pytest.mark.parametrize("groups", ["91150", "90730 91150", "90710 91030 91150", "555 90710 91150", "90710 911500"])
def test_other_period_or_section(groups):
    assert gusts.hourly_gust(report(groups), 15) is None


def test_extended_gust_and_missing_units():
    assert gusts.hourly_gust(report("90710 91199 00102"), 30) == (102 * gusts.KNOT, "4")
    assert gusts.hourly_gust(report("90710 91130", "AAXX 0100/ "), 15) is None
    bare = report("90710 91130", "")
    assert gusts.hourly_gust(bare, 15) is None
    assert gusts.hourly_gust(bare, 10.3) == (30 * gusts.KNOT, "matched")
    assert gusts.hourly_gust(bare, 20) == (30, "matched")
    assert gusts.hourly_gust(report("90710 91130", "", "81200"), 0) is None


def test_retry_timeout_and_corruption(monkeypatch):
    raw = report("90710 91130")
    replies = iter([None, b"corrupt", gzip.compress(raw.encode())])

    def fetch(url, timeout):
        data = next(replies)
        if data is None:
            raise TimeoutError
        return io.BytesIO(data)

    monkeypatch.setattr(gusts.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(gusts.time, "sleep", lambda _: None)
    assert gusts.read_year("123450-99999", 2001) == raw


def test_gaps_are_reported_and_failed_fetch_never_cached(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gusts, "select_build_stations", lambda: [{"src_id": "one", "isd_id": "123450-99999"}])
    path = tmp_path / "cache.json"

    def missing(station, year):
        raise HTTPError("url", 404, "missing", {}, None)

    monkeypatch.setattr(gusts, "read_year", missing)
    gusts.fetch_isd(path)
    assert "123450-99999/2001" in capsys.readouterr().err
    gusts.load_cache(path)
    assert "123450-99999/2001" in capsys.readouterr().err

    def failed(station, year):
        raise TimeoutError("unreachable")

    monkeypatch.setattr(gusts, "read_year", failed)
    path.write_text("[]")
    with pytest.raises(RuntimeError, match="123450-99999/2001"):
        gusts.fetch_isd(path)
    with pytest.raises(ValueError, match="--fetch"):
        gusts.load_cache(path)


def test_winter_peaks_keep_inferred_units_separate(monkeypatch):
    def line(groups, header):
        row = report(groups, header)
        return row[:46].ljust(65) + "01031" + row[46:]

    raw = "\n".join([
        line("90710 91130", "AAXX 01004 "),
        line("90730 91160", "AAXX 01004 "),
        line("90710 91140", ""),
    ])
    monkeypatch.setattr(gusts, "read_year", lambda station, year: raw)
    _, winters = gusts._parse_isd_year(("one", "123450-99999", 2001))
    winter = winters[2000]
    assert winter["n_measured"] == winter["n_explicit"] == winter["n_matched"] == 1
    assert winter["explicit"][0][0] == 15.43
    assert winter["matched"][0][0] == 20.58


def test_coast_uses_first_crossing_on_each_storm_bearing():
    # Site 4 km from the south coast and 12 km from the west coast.
    # A second island lies beyond the channel to the west.
    land = gusts.sh.union_all([
        gusts.sh.box(-12000, -4000, 200000, 200000),
        gusts.sh.box(-25000, -4000, -15000, 200000),
    ])
    nearest, distances = gusts.coast_distances(land, 0, 0)
    assert nearest == 4
    assert distances == pytest.approx([4, 8 / 3**0.5, 8, 12, 24 / 3**0.5, 24])
    assert gusts.coast_distances(land, 110000, 110000)[1] == [100] * 6


def test_coast_handles_small_outline_errors_only():
    land = gusts.sh.box(0, 0, 10000, 10000)
    assert gusts.coast_distances(land, -500, 5000) == (0, None)
    with pytest.raises(ValueError, match="outside mapped land"):
        gusts.coast_distances(land, -3000, 5000)


def test_storm_coast_averages_gusts_before_combining_bearings():
    point = (400000, 300000, 0.03)
    exposed = gusts.storm.fifty_year_gust(*point, coast_km=2)
    inland = gusts.storm.fifty_year_gust(*point, coast_km=100)
    assert gusts.storm_coast(*point, [1, 1, 1, 100, 100, 100]) == pytest.approx((exposed + inland) / 2)
    assert gusts.storm_coast(*point, None) == exposed
    with pytest.raises(ValueError, match="bearing"):
        gusts.storm_coast(*point, [1])


def test_shared_winter_pairs_keep_identical_predictions_together():
    peaks = gusts.np.array([[24, 32, 35, 40], [31, 39, 41, 42]])
    default = gusts.np.array([39, 44])
    assert not gusts.winter_pairs(peaks, default, default, 42).any()


def test_short_download_cannot_stand_in_for_full_panel(monkeypatch, tmp_path):
    monkeypatch.setattr(gusts, "select_build_stations", lambda: [{"src_id": "one", "isd_id": "123450-99999"}])
    years = set()

    def parse(task):
        years.add(task[2])
        return task[0], {}

    monkeypatch.setattr(gusts, "_parse_isd_year", parse)
    cache = tmp_path / "short.json"
    gusts.fetch_isd(cache, common=True)
    assert years == set(range(1999, 2014))
    with pytest.raises(ValueError, match="short ISD cache"):
        gusts.load_cache(cache)


def test_october_year_keeps_summer_peak_and_checks_both_halves(monkeypatch):
    winter = report("90710 91130")
    summer = report("90710 91150").replace("20010101", "20010930")
    autumn = report("90710 91160").replace("20010101", "20011001")
    monkeypatch.setattr(gusts, "read_year", lambda *_: "\n".join([winter, summer, autumn]))
    _, halves = gusts._parse_isd_year(("one", "123450-99999", 2001))
    records = {str(k): dict(v, n_hrs=3500, n_measured=150) for k, v in halves.items()}
    args = records, 2000, ("measured",)
    assert gusts.period_peak(*args, annual=False) == 15.43
    assert gusts.period_peak(*args, annual=True) == 25.72
    records["summer2000"]["n_hrs"] -= 1
    assert gusts.np.isnan(gusts.period_peak(*args, annual=True))
    assert gusts.np.isnan(gusts.period_peak(records, 2001, ("measured",), annual=True))
