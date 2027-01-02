import numpy as np
import pytest

from wold.engine import storm

# Forestry Commission Bulletin 114 fig. 2.12 (read by eye) and its text, p. 14: years between passings of a gust, m/s
STATIONS = {
    "Larkhill": ((413500, 144800, 122), [(35, 8.6), (40.2, 49), (42.1, 90)]),
    "Eskdalemuir": ((323500, 602600, 259), [(35, 4), (40, 14.5), (45, 58)]),
    "Tiree": ((99900, 744600, 13), [(40, 3), (45, 11), (49, 31)]),
}


@pytest.mark.parametrize("name", STATIONS)
def test_gusts_are_near_three_stations(name):
    place, points = STATIONS[name]
    for speed, years in points:
        assert storm.gust(storm.fifty_year_gust_by_altitude(*place), 1 - 1 / years) == pytest.approx(speed, rel=0.15)


def test_the_50_year_gust_is_passed_once_in_50_years():
    fifty = storm.fifty_year_gust(450_000, 200_000, 0.05)
    g = storm.gust(fifty, storm.rarity(1, 200_000))
    assert (g > fifty).mean() == pytest.approx(1 / 50, rel=0.05)
    assert (g > 0).all()


def test_map_grows_north_and_west_and_stops_at_its_edge():
    assert storm.region(500_000, 200_000) == 21.5  # a corner is the table's own value
    assert storm.region(450_000, 180_000) < storm.region(250_000, 660_000) < storm.region(440_000, 1_140_000)
    assert storm.region(600_000, 1_200_000) == 30.5
    with pytest.raises(ValueError, match="National Grid"):
        storm.region(-1, 200_000)


def test_one_storm_strikes_the_whole_map_and_hills_get_more():
    fifty = storm.fifty_year_gust(np.array([315_000, 316_000]), 612_000, np.array([-0.1, 0.2]))
    g = storm.gust(fifty[:, None], storm.rarity(3, 500))
    assert (np.argsort(g[0]) == np.argsort(g[1])).all() and (g[1] > g[0]).all()
    assert (storm.rarity(3, 500) == storm.rarity(3, 500)).all() and (storm.rarity(3, 500) != storm.rarity(4, 500)).any()
    assert (storm.rarity(3, 100) == storm.rarity(3, 500)[:100]).all()


def test_habitat_heights_keep_the_cells_mean():
    area = np.array([[0.25, 0.75, 0.0]])
    h = storm.heights([300.0], np.array([[4.0, 100.0, np.nan]]), area)
    assert (h * area).sum() == pytest.approx(300) and h[0, 1] - h[0, 0] == 96 and h[0, 2] == 300


def test_a_hill_gains_what_was_measured_over_hills():
    x = (np.arange(501) - 250) * 100.0
    ridge, round_hill = (storm.lift(100 / (1 + d2 / 1000**2), 100)[250, 250] / 0.1 for d2 in (np.tile(x**2, (501, 1)), x**2 + x[:, None] ** 2))
    west = np.mean(np.sin(np.radians(storm.STORM_WINDS)) ** 2)
    assert ridge == pytest.approx(west, abs=0.01) and round_hill == pytest.approx(0.785, abs=0.01)
    assert storm.on_hill([-0.3, 0.0, 9.0]) == pytest.approx([1, 1, 1 + 1.2 / 1.566], abs=1e-3)
    with pytest.raises(ValueError, match="25 km"):
        storm.lift(np.zeros((100, 100)), 100)


def test_height_alone_adds_no_wind_and_the_old_rule_keeps_its_name():
    flat = storm.fifty_year_gust(450_000, 200_000, 0.0)
    assert flat == pytest.approx(1.52 * 1.04 * storm.region(450_000, 200_000)) and storm.fifty_year_gust(450_000, 200_000, -0.3) == flat
    assert storm.fifty_year_gust_by_altitude(450_000, 200_000, 500) == pytest.approx(1.52 * 1.5 * storm.region(450_000, 200_000))
    assert storm.fifty_year_gust(450_000, 200_000, 0.0, rise=1.04 * 1.1) == pytest.approx(1.1 * flat)


def test_opt_in_coastal_exposure_matches_bs6399_knots_and_keeps_default_unchanged():
    assert storm.near_sea([0.0, 2.0, 10.0, 100.0, 250.0]) == pytest.approx([1.78 / 1.62, 1.78 / 1.62, 1.73 / 1.62, 1.0, 1.0])
    inland = storm.fifty_year_gust(450_000, 200_000, 0.0, coast_km=120.0)
    coast = storm.fifty_year_gust(450_000, 200_000, 0.0, coast_km=1.0)
    assert inland == pytest.approx(1.52 * storm.region(450_000, 200_000))
    assert coast == pytest.approx(inland * (1.78 / 1.62))
    assert storm.fifty_year_gust(450_000, 200_000, 0.0, rise=1.02, coast_km=10.0) == pytest.approx(1.02 * inland * (1.73 / 1.62))
    with pytest.raises(ValueError, match="non-negative"):
        storm.near_sea(-1.0)


@pytest.mark.parametrize("coast", [None, 2.0, 100.0])
def test_shelter_limits_mean_wind_loss_only(coast):
    lift = np.array([-1, -0.025, 0, 0.1])
    base = storm.fifty_year_gust(400000, 300000, lift, coast_km=coast)
    sheltered = storm.fifty_year_gust(400000, 300000, lift, coast_km=coast, shelter=0.15)
    assert base[0] == base[1] == base[2]
    assert np.array_equal(base[2:], sheltered[2:])
    assert sheltered[:2] / base[:2] == pytest.approx(1 - np.array([0.15, 0.05]) / (1 + storm.VALUE["gust_shake"]))


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan])
def test_invalid_shelter(bad):
    with pytest.raises(ValueError, match="shelter"):
        storm.fifty_year_gust(400000, 300000, 0, shelter=bad)


def test_rise_from_peaks_weights_years_equally():
    unit = np.array([30., 40.])
    expected = unit * (1 + .075 * (np.euler_gamma + np.log(-np.log(.98))))
    peaks = [[expected[0], 1.2 * expected[1]], [.9 * expected[0], np.nan]]
    assert storm.rise_from_peaks(peaks, unit) == pytest.approx(1.)
    assert storm.rise_from_peaks(np.array(peaks) * 1.1, unit) == pytest.approx(1.1)


@pytest.mark.parametrize("peaks, unit", [
    ([], []), ([[12]], [1, 2]), ([[12], [np.nan]], [1]), ([[0]], [1]),
    ([[np.inf]], [1]), ([[10]], [np.nan]), ([[10]], [0]),
])
def test_rise_refuses_empty_years_and_bad_gusts(peaks, unit):
    with pytest.raises(ValueError):
        storm.rise_from_peaks(peaks, unit)


def test_tail_fit_uses_common_stations_then_equal_year_pairs():
    # Pair differences are (.2 + .4)/2, .6 and .4. The last site
    # contributes to the annual mean only, as it reports just once.
    peaks = [[10, 20, 60], [12, 28, np.nan], [16, np.nan, np.nan]]
    mean = np.mean([4 / 3, 1.3, 1.6])
    scale = np.mean([.3, .6, .4]) / (2 * np.log(2))
    expected = mean + scale * (-np.log(-np.log(.98)) - np.euler_gamma)
    assert storm.rise_from_peaks(peaks, [10, 20, 30], fit_tail=True) == pytest.approx(expected)
    with pytest.raises(ValueError, match="two years"):
        storm.rise_from_peaks([[10, np.nan], [np.nan, 20]], [10, 20], fit_tail=True)


@pytest.mark.parametrize("fit_tail", [False, True])
def test_station_weights_match_repeating_a_reference(fit_tail):
    # Different sets of stations report in each year and each pair.
    peaks = np.array([[20., 30., np.nan], [26., 28., 35.], [22., np.nan, 40.]])
    unit = np.array([30., 35., 45.])
    copies = [1, 3, 2]
    expected = storm.rise_from_peaks(peaks.repeat(copies, axis=1), unit.repeat(copies), fit_tail=fit_tail)
    assert storm.rise_from_peaks(peaks, unit, fit_tail=fit_tail, weights=copies) == pytest.approx(expected)


@pytest.mark.parametrize("weights", [[1], [1, -1], [0, 1], [np.nan, 1], [1, np.inf]])
def test_rise_refuses_bad_station_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        storm.rise_from_peaks([[10, 20]], [15, 25], weights=weights)


def test_even_shake_adds_the_same_turbulence_in_every_region():
    x, y, shake = np.array([450_000, 290_000, 445_000]), np.array([200_000, 805_000, 1_140_000]), storm.VALUE["gust_shake"]
    wind = storm.region(x, y)
    lift = np.array([0.1, -0.2, 0.0])
    gust = storm.fifty_year_gust(x, y, lift, rise=1.0, shelter=0.15, shake_wind=24.0)
    mean = wind * (1 + np.array([0.2, -0.15, 0.0]))
    assert gust == pytest.approx(1.52 / (1 + shake) * (mean + shake * 24.0))
    # With shake_wind set, coastal exposure scales only the mean-wind part, leaving fixed turbulence unchanged.
    near = storm.fifty_year_gust(x, y, lift, rise=1.0, shelter=0.15, coast_km=1.0, shake_wind=24.0)
    assert near == pytest.approx(1.52 / (1 + shake) * (mean * (1.78 / 1.62) + shake * 24.0))
    # Inland (>=100 km) adds no coastal exposure, so both match.
    assert storm.fifty_year_gust(x, y, lift, rise=1.0, shelter=0.15, coast_km=120.0, shake_wind=24.0) == pytest.approx(gust)
    # Where the map has that very wind (without coast) the two rules are one.
    assert storm.fifty_year_gust(x[0], y[0], 0.1, shake_wind=wind[0]) == pytest.approx(storm.fifty_year_gust(x[0], y[0], 0.1))


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan])
def test_invalid_shelter_with_shake_wind(bad):
    with pytest.raises(ValueError, match="shelter"):
        storm.fifty_year_gust(400000, 300000, 0, shelter=bad, shake_wind=24.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_invalid_shake_wind(bad):
    with pytest.raises(ValueError, match="shake_wind"):
        storm.fifty_year_gust(400000, 300000, 0, shake_wind=bad)
