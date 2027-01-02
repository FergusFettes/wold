"""The mark for bog dates, on made-up runs whose answer is known."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
bog_mark = pytest.importorskip("bog_mark")
C = len(bog_mark.MIDDLE)


def grown(ages):
    """Peat that starts in the century of each age, or never."""
    peat = np.zeros((C, len(ages)))
    for i, a in enumerate(ages):
        if a > 0:
            peat[np.argmin(np.abs(bog_mark.MIDDLE - a)) :, i] = 1.0
    return peat


def test_peat_starts_after_the_last_century_with_none():
    peat = np.zeros((C, 4))
    peat[3:, 0], peat[3:, 1], peat[3:, 2] = 0.5, 0.5, 0.5
    peat[50, 0] = 0.0  # gone and come back
    peat[50, 1] = 0.02  # thin, not gone
    peat[-1, 2] = 0.05  # not there today
    s = bog_mark.start(peat)
    assert s[0] == bog_mark.MIDDLE[51] and s[1] == bog_mark.MIDDLE[3] and np.isnan(s[2:]).all()


def test_the_rain_rule_gives_the_background_the_runs_own_count():
    rain = np.array([5.0, 9, 9, 9, 2, 7])
    for k in range(7):
        assert bog_mark.rain_rule(rain, k)(rain).sum() == pytest.approx(k)
    assert bog_mark.rain_rule(rain, 4)(np.array([8.5, 7.5]))[0] == 1 and bog_mark.rain_rule(rain, 0)(np.array([9.5, 9.0])).tolist() == [1, 0]


def bases(rng):
    age = rng.uniform(4000, 11_000, 14)
    return age, {"square": np.arange(14 * 9), "base": np.arange(14 * 9).reshape(14, 9), "base_age": age, "base_place": np.arange(14.0)}


@pytest.mark.parametrize(("shift", "word"), [(0, "PASS"), (2500, "FAIL"), (-2500, "FAIL")])
def test_time_passes_a_run_that_is_right_and_not_one_too_early_or_late(capsys, shift, word):
    age, z = bases(np.random.default_rng(3))
    bog_mark.time(z, bog_mark.start(grown(np.repeat(np.clip(age + shift, 60, 11_640), 9))), np.random.default_rng(1))
    assert f"TIME {word}" in capsys.readouterr().out


@pytest.mark.parametrize("age", [11_640, 0, 7000])
def test_time_fails_peat_everywhere_nowhere_and_all_at_once(capsys, age):
    _, z = bases(np.random.default_rng(3))
    bog_mark.time(z, bog_mark.start(grown(np.full(14 * 9, age))), np.random.default_rng(1))
    assert "TIME FAIL" in capsys.readouterr().out


@pytest.mark.parametrize(("kind", "word"), [("right", "PASS"), ("rain", "not shown to beat rain"), ("everywhere", "not shown better than chance"), ("nowhere", "not shown better than chance")])
def test_place_passes_what_rain_cannot_do(capsys, kind, word):
    rng, n = np.random.default_rng(2), 60
    s = np.arange(n * 59)
    near, points = s[: n * 9].reshape(n, 9), s[n * 9 :].reshape(n, 50)
    rain = rng.uniform(800, 2500, len(s))
    has = {"right": np.isin(s, near) | (rng.random(len(s)) < 0.2), "rain": rain > 1800, "everywhere": np.ones(len(s), bool), "nowhere": np.zeros(len(s), bool)}[kind]
    z = {"square": s, "near": near, "points": points, "rain": rain, "date": np.full(n, 5000), "place": np.arange(n), "x": rng.uniform(1e5, 6e5, n), "y": rng.uniform(1e5, 9e5, n)}
    bog_mark.where(z, grown(np.where(has, 9000, 0)), np.random.default_rng(1))
    out = capsys.readouterr().out
    assert word in out


def test_a_run_whose_peat_comes_late_loses_by_it_and_no_record_is_left_out(capsys):
    rng, n = np.random.default_rng(2), 40
    s = np.arange(n * 59)
    z = {"square": s, "near": s[: n * 9].reshape(n, 9), "points": s[n * 9 :].reshape(n, 50), "rain": rng.uniform(800, 2500, len(s)), "date": np.r_[np.full(20, 11_000), np.full(19, 3000), 11_800],
         "place": np.arange(n), "x": rng.uniform(1e5, 6e5, n), "y": rng.uniform(1e5, 9e5, n)}
    bog_mark.where(z, grown(np.where(np.isin(s, z["near"]), 5000, 0)), np.random.default_rng(1))
    out = capsys.readouterr().out
    assert "39 records, 39 places" in out and "1 records from before" in out  # 11,800 alone is older than any run
    assert "hits 0.487" in out  # 19 of 39: the twenty old records count as misses


def test_binned_distance_counts_whole_places():
    import bog_starts

    # Four begun by 8k, five by 7k, six by 6k, nine by 5k, eleven by 4k,
    # thirteen by 3k and all fourteen by 2k.
    ages = np.array([8] * 4 + [7, 6, 5, 5, 5, 4, 4, 3, 3, 2]) * 1000
    assert bog_starts._distance(ages)[1:] == (0, 0)
    ages[0] -= 1
    assert bog_starts._distance(ages)[1:] == pytest.approx((1 / 14, 1000 / 14))


def test_bog_archive_replays_the_capped_runs(capsys):
    import bog_starts

    bog_starts.replay()
    rows = capsys.readouterr().out.splitlines()
    assert [int(row.split()[-1]) for row in rows if row.startswith("asymp:once:all:cap/")] == [857, 1071, 1286]


def test_bog_mark_rejects_incomplete_predictions(tmp_path):
    import bog_starts

    path = tmp_path / "starts.csv"
    path.write_text("row,col,arm/0\n1,2,350\n")
    with pytest.raises(ValueError, match="build squares"):
        bog_starts._archive(path)


def test_bog_start_band_needs_one_summer_limit():
    import bog_starts

    for extra in ("band1:band2", "band4:unlimited"):
        with pytest.raises(ValueError, match="start band"):
            bog_starts._parse("asymp:timed:all:" + extra)


def test_wet_route_needs_one_factor_and_spread():
    import bog_starts

    for arm in ("asymp:timed:all:wet2:wet4", "asymp:off:all:wet2"):
        with pytest.raises(ValueError, match="wetness factor"):
            bog_starts._parse(arm)


def test_retreat_and_byplant_arm_validation():
    import bog_starts

    for arm in ("asymp:off:all:retreat0.5", "asymp:on:all:retreat1", "asymp:timed:all:retreat0.5:retreat1", "asymp:timed:all:retreat0.5:mretreat0.5"):
        with pytest.raises(ValueError, match="retreat"):
            bog_starts._parse(arm)
    with pytest.raises(ValueError, match="byplant"):
        bog_starts._parse("asymp:timed:all:byplant:raw37")
    assert bog_starts._parse("asymp:timed:till6nc:byplant")[2] == "till6nc"


def test_till6nc_disables_the_ratio_only_when_all_parts_are_unclogged():
    import bog_starts

    clog, _, clay, *_ = bog_starts._parse("asymp:timed:till6nc:byplant")
    times, ratio = bog_starts._clogging(clog, clay, np.array([True, True]), 2)
    np.testing.assert_array_equal(times, [0, 0, 0, 0])
    assert ratio == 0

    times, ratio = bog_starts._clogging(clog, clay, np.array([True, False]), 2)
    years = bog_starts.peat.CLOG_ASYMP_YR
    np.testing.assert_array_equal(times, [0, 0, years, years])
    assert ratio == bog_starts.peat.CLOG_RATIO
