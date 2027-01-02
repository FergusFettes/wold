"""Rivers on made-up ground."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from wold import habitat, rivers


def valley(n=120):
    """A valley falling south, with a side stream from the east half way down."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    z = 200 - 0.5 * y + 0.4 * np.abs(x - 40)
    return z + 0.05 * np.random.default_rng(0).random(z.shape)


@pytest.fixture(scope="module")
def net():
    z = valley()
    runoff = np.ones((12, 6, 6)) * (50 + 40 * np.cos(np.arange(12) / 6 * np.pi))[:, None, None]
    return z, runoff, rivers.network(z, rivers.directions(z, np.zeros(z.shape, bool)), runoff, (0, 0, 6000, 6000), 20)


def test_network_matches_full_grid_sums():
    """Fingerprints from ae09d11, with mixed chalk, a hole and different runoff in every block."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 200, (240, 240)).astype("float32")
    z[:30, :30] = np.nan
    d8 = rng.choice(np.array([2, 4, 8], np.uint8), z.shape)
    runoff = rng.uniform(1, 150, (12, 12, 12))
    chalk = rng.random((12, 12)) < 0.2
    n = rivers.network(z, d8, runoff, (0, 0, 12000, 12000), 20, chalk=chalk)
    assert {k: hashlib.sha256(v.tobytes()).hexdigest()[:16] for k, v in vars(n).items() if isinstance(v, np.ndarray)} == {
        "cell": "29c82af4a9e242d1",
        "down": "af39dceddf63b289",
        "area_km2": "855c0617b4436b0b",
        "z": "98fe28396b4e5263",
        "floor": "813afaa2ad704f2b",
        "slope": "abf81087d49e7368",
        "reach": "02bbb3c91a492781",
        "flow": "43e89c1a670af7e4",
    }


def test_loop_above_channel_heads_is_rejected():
    with pytest.raises(ValueError, match="loop"):
        rivers.network(np.zeros((1, 2)), np.array([[1, 16]], np.uint8), np.ones((12, 1, 2)), (0, 0, 100, 50), 1)


def test_all_rain_that_runs_off_arrives(net):
    _, runoff, n = net
    out = n.flow[n.down < 0].sum(0)
    ground = n.area_km2[n.down < 0].sum()
    np.testing.assert_allclose(out, runoff[:, 0, 0] / 1e3 * ground * 1e6 / (rivers.YEAR_S / 12), rtol=1e-5)
    assert ground > 0.8 * 36


def test_same_as_the_routing_of_habitats(net):
    z, runoff, n = net
    flw = habitat._flow(z, rivers.RES)
    np.testing.assert_allclose(n.area_km2, flw.upstream_area("km2").ravel()[n.cell], rtol=1e-5)
    np.testing.assert_allclose(n.mean * rivers.YEAR_S / 1e3, runoff[:, 0, 0].sum() * n.area_km2, rtol=1e-4)


def test_rivers_run_down_and_grow(net):
    _, _, n = net
    on = n.down >= 0
    assert (n.down[on] > np.flatnonzero(on)).all()
    assert (n.z[n.down[on]] <= n.z[on]).all() and (n.area_km2[n.down[on]] > n.area_km2[on]).all()
    joins = np.bincount(n.down[on], minlength=n.cell.size) > 1
    assert (n.reach[n.down[on]] == n.reach[on])[~joins[n.down[on]]].all()


def test_a_pit_on_a_small_tributary_leaves_the_mainstem_alone():
    # A quarry pit at -20 m on a 1 km2 feeder (0) joins a 100 km2 river (1 to 5) at 3.
    down = np.array([3, 2, 3, 4, 5, -1], np.int32)
    z = np.array([-20.0, 15.0, 12.0, 10.0, 9.0, 8.0])
    area = np.array([1.0, 90.0, 95.0, 100.0, 101.0, 102.0])
    bed = rivers.carve(down, z, area)
    np.testing.assert_allclose(bed[1:], z[1:])  # the mainstem keeps its own terrain profile
    assert bed[0] == bed[3]  # the feeder's mouth is lifted to the mainstem, not the other way round


def test_a_pit_on_one_stem_does_not_drag_its_whole_river_down():
    # One stem with a pit in it, then ordinary falling ground.
    down = np.array([1, 2, 3, -1], np.int32)
    z = np.array([10.0, -20.0, 9.0, 8.0])
    bed = rivers.carve(down, z, np.array([1.0, 2.0, 3.0, 4.0]))
    assert (z - bed <= rivers.P["carve_max_m"]).all()  # never cut far below the terrain on the line
    assert (bed[2:] > -20).all()  # in particular the pit does not set the bed below it


def test_an_ordinary_sill_is_still_cut_through():
    down = np.array([1, 2, 3, -1], np.int32)
    bed = rivers.carve(down, np.array([10.0, 9.0, 12.0, 8.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(bed, [10.0, 9.0, 9.0, 8.0])


def test_width_depth_and_speed_carry_the_flow(net):
    n = net[2]
    np.testing.assert_allclose(n.width() * n.depth() * n.speed(), n.flow, rtol=1e-4)
    flood = 20 * n.mean
    assert (n.depth(flood) > n.depth().max(1)).all() and (n.speed(flood) > n.speed().max(1)).all()
    assert n.depth(0 * n.mean).max() == 0


def test_saved_and_loaded(net, tmp_path):
    n = net[2]
    n.save(tmp_path / "a.npz")
    m = rivers.Network.load(tmp_path / "a.npz")
    assert m.bounds == n.bounds and all(np.array_equal(getattr(m, k), getattr(n, k)) for k in ("cell", "down", "flow", "z", "reach"))


def test_months_add_up_to_the_year():
    m = np.arange(12)
    tas = 9 - 6 * np.cos((m + 0.5) / 6 * np.pi)
    pr, pet = np.array([np.full(12, 100.0), np.full(12, 50.0)]), np.array([np.maximum(6 * tas, 2)] * 2)
    q = rivers.monthly_runoff(np.array([tas, tas]), pr, pet)
    np.testing.assert_allclose(q.sum(1), habitat.runoff(pr, pet))
    assert (q[:, [0, 1, 11]].mean(1) > q[:, 5:8].mean(1)).all()


def test_waiting_keeps_the_year_and_flattens_the_season():
    q = 50 + 40 * np.cos(np.arange(12) / 6 * np.pi)
    late = rivers.wait(q, 60)
    assert late.sum() == pytest.approx(q.sum()) and np.ptp(late) < 0.8 * np.ptp(q) and late.argmax() > q.argmax()
    np.testing.assert_allclose(rivers.wait(q, 0.1), q)


def test_water_waits_once():
    """The engine's own water table would make it wait again, and the year run late."""
    m = np.arange(12)
    tas = 9 - 6 * np.cos((m + 0.5) / 6 * np.pi)[None]
    pr, pet = np.full((1, 12), 120.0), np.maximum(6 * tas, 2)
    q, late = rivers.monthly_runoff(tas, pr, pet), rivers.monthly_runoff(tas, pr, pet, table="simple")
    angle = lambda v: np.angle((v * np.exp(2j * np.pi * m / 12)).sum()) * 6 / np.pi  # noqa: E731
    assert 0.5 < angle(late) - angle(q) < 2
    with pytest.raises(ValueError, match="recorded, once, not"):
        rivers.cut(None, waits="twice")
    with pytest.raises(ValueError, match="coast is one of flat, carried"):
        rivers.cut(None, coast="next")
    with pytest.raises(ValueError, match="beds is one of stem, lowest"):
        rivers.cut(None, beds="even")


def test_the_command_says_which_evaporation_the_lines_are_cut_on(monkeypatch, tmp_path):
    """`recorded` has evaporation by the sun, `once` by warmth."""
    told = []
    monkeypatch.setattr(rivers, "cut", lambda raw, box, kept=None, waits=None, coast=None, beds=None: told.append((box, waits, coast, beds)) or type("N", (), {"save": lambda self, p: None})())
    monkeypatch.setattr("wold.sources.Raw.default", lambda download: None)
    out = str(tmp_path / "a.npz")
    rivers.main([out])
    rivers.main([out, "0", "0", "1000", "1000", "--waits", "once", "--coast", "carried", "--beds", "lowest"])
    assert told == [(rivers.BRITAIN, "recorded", "flat", "stem"), ((0, 0, 1000, 1000), "once", "carried", "lowest")]
    for bad in ([out, "0", "0"], [out, "--waits", "sun"]):
        with pytest.raises(SystemExit):
            rivers.main(bad)


def test_recorded_years_give_the_average_year_when_none_differs():
    """Wet and dry years by turns let more water go than an average year: a dry soil cannot give what it lacks."""
    m = np.arange(12)
    tas = np.repeat(9 - 6 * np.cos((m + 0.5) / 6 * np.pi)[None], 3, 0)
    pr, pet = np.full((3, 12), 60.0), np.maximum(7 * tas, 2)
    at, same = np.array([0, 1, 1]), {"tas": np.zeros((4, 2, 12)), "pr": np.ones((4, 2, 12)), "pet": np.ones((4, 2, 12))}
    np.testing.assert_allclose(rivers.soil_runoff(tas, pr, pet, years=(at, same)), rivers.soil_runoff(tas, pr, pet), rtol=1e-3)
    swing = same | {"pr": np.ones((4, 2, 12))}
    swing["pr"][:, 0] = np.array([0.5, 1.5, 0.5, 1.5])[:, None]
    q = rivers.soil_runoff(tas, pr, pet, years=(at, swing)).sum(1)
    assert q[0] > q[1] + 5 and q[1] == pytest.approx(q[2])


def test_rivers_end_at_the_coast_but_not_in_the_fens(net):
    z = valley()
    z -= z[100].min()  # the south end lies under sea level
    d8 = rivers.directions(z, np.zeros(z.shape, bool))
    n = rivers.network(z, d8, net[1], (0, 0, 6000, 6000), 20)
    none = rivers.ashore(n, np.zeros(z.shape, bool))
    assert none.cell.size < n.cell.size and none.floor[none.down < 0].min() > 0 and (none.down[none.down >= 0] > np.flatnonzero(none.down >= 0)).all()
    mapped = np.zeros(z.shape, bool)
    mapped.flat[n.cell] = True
    assert np.array_equal(rivers.ashore(n, mapped).down, n.down)


def test_channels_start_lower_down_on_bare_chalk():
    z = np.add.outer(np.arange(400, 0, -1.0), np.abs(np.arange(60) - 30.0)).astype("float32")  # one straight valley, 50 m pixels
    d8 = rivers.directions(z, np.zeros(z.shape, bool))
    runoff = np.full((12, 20, 3), 50.0)
    first = lambda chalk: rivers.network(z, d8, runoff, (0, 0, 3000, 20_000), 20, chalk=np.full((20, 3), chalk)).area_km2.min()  # noqa: E731
    assert first(False) == pytest.approx(habitat.P["channel_min_km2"], abs=0.2)
    assert first(True) == pytest.approx(habitat.P["channel_chalk_km2"], abs=0.5)


def test_rivers_rise_from_the_sea_along_the_arrows():
    from wold.sources.ground import AGAINST_M, climb

    a, b = np.array([0, 1, 1, 3, 5, 2]), np.array([1, 2, 3, 2, 6, 7])  # 1 parts and joins again at 2; 6 ends inland
    level = climb(a, b, np.array([1.0, 5.0, 1.0, 1.0, 2.0, 1.0]), {7: 0.0, 6: 40.0})
    np.testing.assert_allclose(level[[0, 1, 2, 3, 5, 6, 7]], [4, 3, 1, 2, 42, 40, 0])
    assert np.isinf(level[4])
    wrong = climb(np.array([0, 2]), np.array([1, 1]), np.array([1.0, 1.0]), {2: 0.0})  # both arrows point at 1, and the sea is at 2
    np.testing.assert_allclose(wrong, [2 + AGAINST_M, 1 + AGAINST_M, 0])


def ways(levels, to=None):
    from wold.sources.ground import Ways

    return Ways(levels, np.full(levels.shape, 255, "uint8") if to is None else to)


def test_levels_turn_a_river_that_flat_ground_would_not():
    z = np.ones((7, 40))
    z[:, 0] = 0.0  # the sea lies west, and lower ground opens to the east
    z[:, 39] = -1.0
    levels = np.full(z.shape, np.nan, "float32")
    levels[3, 1:39] = 0.001 * np.arange(1, 39)
    levels[z <= 0] = 0
    west, east = 16, 1
    assert (rivers.directions(z, ways(levels))[3, 2:38] == west).all()
    assert (rivers.directions(z, levels > 0)[3, 2:38] == east).all()


def test_a_network_is_named_by_what_it_holds(net):
    n = net[2]
    assert n.name() == replace(n).name() != replace(n, z=n.z + 1).name()


def test_a_firth_leads_to_the_sea():
    from wold.sources.ground import tideways

    low, sea = np.zeros((5, 12), bool), np.zeros((5, 12), bool)
    sea[:, :2] = low[:, :2] = low[2, 2:9] = low[4, 11] = True
    way, pool, land = tideways(low, sea, np.array([2 * 12 + 8, 4 * 12 + 11, 0 * 12 + 6]))
    assert way.tolist() == [2 * 12 + c for c in range(8, 0, -1)] and not len(pool) and not len(land)


def test_water_stops_at_the_open_sea():
    z = np.ones((9, 40))
    z[:, :5] = 0.0
    levels = np.full(z.shape, np.nan, "float32")
    levels[2, 5:] = levels[6, 5:] = 0.001 * np.arange(1, 36)
    levels[z <= 0] = 0
    d8 = rivers.directions(z, ways(levels))
    assert (d8[:, :5] == 0).all() and (d8[2, 6:] == 16).all() and (d8[6, 6:] == 16).all()


def test_a_river_keeps_its_bed_beside_a_lower_ditch():
    z = np.ones((9, 40))
    z[:, 0] = 0.0
    levels, to = np.full(z.shape, np.nan, "float32"), np.full(z.shape, 255, "uint8")
    levels[3, 1:] = 0.01 + 0.001 * np.arange(39)
    levels[4, 1:20] = 0.001 * np.arange(1, 20)
    levels[:, 0] = 0
    assert rivers.directions(z, ways(levels))[3, 20] != 16  # by level alone it slips into the ditch
    to[3, 1:] = to[4, 1:20] = 16
    d8 = rivers.directions(z, ways(levels, to))
    assert (d8[3, 1:] == 16).all() and (d8[4, 1:20] == 16).all()


def test_directions_hold_no_circle():
    d8 = np.array([[1, 4], [64, 16]], "uint8")
    habitat.steer(d8, np.ones((2, 2)), ways(np.full((2, 2), np.nan, "float32")))
    assert (d8 == 0).sum() == 1


def test_a_river_grows_all_the_way_down():
    from wold.sources.ground import climb, larger

    a, b, km = np.array([0, 1, 1, 3, 5]), np.array([1, 2, 3, 2, 6]), np.array([1.0, 5.0, 1.0, 1.0, 2.0])  # 1 parts and joins again at 2; 6 goes on to the way from 3 to 2
    level = climb(a, b, km, {2: 0.0, 6: 1.5, 4: 0.0})
    ahead, size, carried = larger(a, b, km, km, km + 2, level, {6: 3})
    assert ahead.all() and size.tolist() == [1, 5, 2, 5, 2] and carried[2] == 10


def test_a_slanting_river_steps_from_corner_to_corner():
    from wold.sources.ground import straight

    r, c = np.array([0, 0, 1, 1, 2, 2, 2, 2]), np.array([0, 1, 1, 2, 2, 3, 4, 5])
    keep = straight(np.zeros(8, int), r, c)
    assert list(zip(r[keep], c[keep], strict=True)) == [(0, 0), (1, 1), (2, 2), (2, 3), (2, 4), (2, 5)]
    assert straight(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2])).all()  # two lines


def test_bankfull_width_widens_small_streams_over_hey(net):
    n = net[2]
    bf = n.bankfull_width()
    np.testing.assert_allclose(bf, rivers.bankfull_width(n.mean))
    assert rivers.bankfull_width(0.0) == 0.0
    small = np.array([0.05, 0.2, 1.0, 20.0])
    w_rhs = rivers.bankfull_width(small)
    w_hey = habitat.channel_width(small * rivers.YEAR_S / 1e3)
    np.testing.assert_allclose(w_rhs, habitat.channel_width(small * rivers.YEAR_S / 1e3, rule="rhs"))
    assert np.all(np.diff(w_rhs) > 0)
    assert (w_rhs[:2] > 1.4 * w_hey[:2]).all()  # small/upland streams are much wider than Hey & Thorne


def test_bankfull_width_preserves_nan():
    assert np.isnan(rivers.bankfull_width(np.nan))
    assert np.isnan(habitat.channel_width(np.nan, rule="rhs"))
    vals = rivers.bankfull_width(np.array([-1.0, 0.0, np.nan, 1.0]))
    assert vals[0] == 0.0 and vals[1] == 0.0 and np.isnan(vals[2]) and vals[3] == pytest.approx(rivers.P["bankfull_at_mean"])
    ch = habitat.channel_width(np.array([0.0, np.nan, rivers.YEAR_S / 1e3]), rule="rhs")
    assert ch[0] == 0.0 and np.isnan(ch[1]) and ch[2] == pytest.approx(rivers.P["bankfull_at_mean"])


def test_flood_days_physical_ordering_and_bounds():
    # Pure bare chalk floods far longer than non-chalk; drier lowlands longer than wet uplands; floodplain caps at 0.25.
    chalk = rivers.flood_days(0.9, 300.0, 0.10)
    clay = rivers.flood_days(0.0, 300.0, 0.10)
    upland = rivers.flood_days(0.0, 1200.0, 0.02)
    fen = rivers.flood_days(0.0, 200.0, 1.0)
    fen_cap = rivers.flood_days(0.0, 200.0, 0.25)
    assert chalk["days"] > 10 * clay["days"]
    assert clay["days"] > upland["days"] > 0.5
    assert fen["days"] == pytest.approx(fen_cap["days"]) and fen["days"] < 15.0
    assert chalk["longest"] == pytest.approx(rivers.P["flood_longest_share"] * chalk["days"])
    assert chalk["wet_year"] == pytest.approx(rivers.P["flood_wet_year_mult"] * chalk["days"])
    assert chalk["winter"] == pytest.approx(rivers.P["flood_winter_share"])
    # Default floodplain share works on vector inputs
    vec = rivers.flood_days(np.array([0.0, 0.5, 1.0]), np.array([500.0, 350.0, 300.0]))
    assert vec["days"].shape == (3,) and vec["winter"].shape == (3,)
    assert np.all(np.diff(vec["days"]) > 0)
    with pytest.raises(ValueError, match="bare_chalk"):
        rivers.flood_days(1.2, 300.0)
    with pytest.raises(ValueError, match="runoff_mm"):
        rivers.flood_days(0.0, 0.0)
    with pytest.raises(ValueError, match="floodplain"):
        rivers.flood_days(0.0, 300.0, -0.1)


def test_survey_width_uses_specific_flow_and_preserves_missing(net):
    _, _, n = net
    flow = np.ones_like(n.flow)
    flow[0] = 0
    flow[1] = np.nan
    sample = replace(n, flow=flow, area_km2=np.full_like(n.area_km2, 100))
    widths = sample.survey_width()
    assert widths.shape == n.cell.shape
    assert widths[0] == 0 and np.isnan(widths[1])
    assert widths[2] == pytest.approx(np.exp(2.251752) * 0.01**0.092735)
    assert replace(sample, area_km2=sample.area_km2 / 2).survey_width()[2] > widths[2]


def test_hey_preserves_original_order():
    flow = np.geomspace(1, 1e7, 200)
    expected = habitat.P["width_coef"] * np.sqrt(habitat.P["bankfull_x_mean"] * flow * 1e3 / rivers.YEAR_S)
    np.testing.assert_array_equal(habitat.channel_width(flow), expected)


def test_mapped_survey_width_falls_back_only_at_unmatched_sites():
    made = rivers.survey_width([1, 1, 1], 100, [10, np.nan, 20])
    assert made[0] == pytest.approx(np.exp(1.722311) * 0.01**0.083784 * 10**0.252319)
    assert made[1] == rivers.survey_width(1, 100)
    assert made[2] / made[0] == pytest.approx(2**0.252319)
    for args in ((1, 0, 5), (-1, 1, 5), (1, 1, 0), (1, 1, np.inf)):
        with pytest.raises(ValueError):
            rivers.survey_width(*args)


def test_section_survey_width(net):
    net = net[-1]
    made = rivers.survey_width([1, 1, 1], 100, section_m=[10, np.nan, 20])
    assert made[0] == pytest.approx(np.exp(1.630606) * 0.01**0.086836 * 10**0.294807)
    assert made[1] == rivers.survey_width(1, 100)
    assert made[2] / made[0] == pytest.approx(2**0.294807)
    np.testing.assert_array_equal(net.survey_width(section_m=10), rivers.survey_width(net.mean, net.area_km2, section_m=10))
    for value in (0, -1, np.inf):
        with pytest.raises(ValueError):
            rivers.survey_width(1, 100, section_m=value)
    with pytest.raises(ValueError):
        rivers.survey_width(1, 100, 10, section_m=10)


def test_line_fit_only_replaces_missing_sections(net):
    net = net[-1]
    section = rivers.survey_width(1, 100, section_m=8)
    plain = rivers.survey_width(1, 100)
    line = rivers.survey_width(1, 100, line_match=True)
    assert 0 < line < plain
    widths = rivers.survey_width(1, 100, section_m=[8, np.nan, np.nan], line_match=[True, True, False])
    np.testing.assert_allclose(widths, [section, line, plain])
    np.testing.assert_array_equal(net.survey_width(line_match=True), rivers.survey_width(net.mean, net.area_km2, line_match=True))
    with pytest.raises(ValueError, match="boolean"):
        rivers.survey_width(1, 100, line_match=np.nan)
    with pytest.raises(ValueError, match="cross-section"):
        rivers.survey_width(1, 100, mapped_m=8, line_match=True)


def test_summer_sections(net):
    n = net[2]
    for flow in (None, n.mean, 0 * n.mean):
        run = n.depth(flow, summer=True)
        riffle = n.depth(flow, "riffle", summer=True)
        assert (riffle <= run).all()
        for at, depth in (("run", run), ("riffle", riffle)):
            carried = n.width(flow) * depth * n.speed(flow, at, summer=True)
            np.testing.assert_allclose(carried, n.flow if flow is None else flow, rtol=1e-5)
    assert not np.allclose(n.depth(), n.depth(summer=True))
    slope = np.array([0.001, 0.1])
    run = rivers.depth(1, 1, slope, summer=True)
    shallow = rivers.depth(1, 1, slope, "riffle", summer=True)
    assert shallow[0] < run[0] and shallow[1] == run[1]
    np.testing.assert_allclose(rivers.depth(2, 1, slope, summer=True), run * 2**0.4)
    with pytest.raises(KeyError):
        rivers.depth(1, 1, 0.001, "pool", summer=True)


def test_mapped_summer_riffle(net):
    n = net[2]
    options = dict(at="riffle", summer=True)
    widths = np.linspace(2, 20, len(n.mean))
    widths[0] = np.nan
    for flow in (None, n.mean):
        d = n.depth(flow, **options, section_m=widths)
        np.testing.assert_array_equal(d[0], n.depth(flow, **options)[0])
        assert (d <= n.depth(flow, summer=True)).all()
        speed = n.speed(flow, **options, section_m=widths)
        np.testing.assert_allclose(d * speed * n.width(flow), n.flow if flow is None else flow, rtol=1e-5)
    shallow = rivers.depth(1, 1, 0.001, **options, section_m=[5, 10])
    assert shallow[1] < shallow[0]
    for bad in (0, -1, np.inf):
        with pytest.raises(ValueError, match="section width"):
            rivers.depth(1, 1, 0.001, **options, section_m=bad)
    with pytest.raises(ValueError, match="summer riffle"):
        rivers.depth(1, 1, 0.001, section_m=5)


def test_a_squares_flood_days_come_from_the_whole_basin_of_its_largest_river():
    """A river falls south through three squares, 12, 24 and 36 km2, chalk in the first alone. A brook of 4 km2 has a square of its own."""
    from wold.rivernet import square_floods

    def pixel(square):
        return (20 * square + 5) * 13_200 + 5

    lines = {"cell": np.array([pixel(0), pixel(5), pixel(1), pixel(2)]), "down": np.array([2, -1, 3, -1]), "area_km2": np.array([12.0, 4.0, 24.0, 36.0], "f4")}
    lines["flow"] = np.repeat(lines["area_km2"][:, None] * 0.01, 12, 1)
    bare, plain = np.zeros((1230, 660)), np.full((1230, 660), 0.1)
    bare[0, 0] = 1
    at = np.array([0, 1, 2, 5, 9]), np.zeros(5, int)
    mm = 0.01 * rivers.YEAR_S / 1000
    want = rivers.flood_days(np.array([1, 1 / 2, 1 / 3]), np.full(3, mm), np.full(3, 0.1))["days"]
    got = square_floods(lines, *at, bare, plain)
    np.testing.assert_allclose(got[:3], want)
    assert np.isnan(got[3:]).all()  # too small a basin, and no river
    bare[0, 0] = np.nan  # a third of the last basin off the map: none of the three is told
    assert np.isnan(square_floods(lines, *at, bare, plain)).all()
    with pytest.raises(ValueError, match="out of order"):
        square_floods(lines | {"down": np.array([-1, 0, 3, -1])}, *at, bare, plain)
