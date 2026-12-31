import sys

import numpy as np
import pyflwdir
import pytest
from conftest import BOX

import wold
from wold import habitat
from wold.cut import cut
from wold.grid import Grid

F = Grid("EPSG:27700", 10, 0, 0, 3000, 3000)


def valley(res=10.0, n=300, fall=0.01, side=0.1):
    y, x = np.mgrid[0:n, 0:n] * res
    return 50 + fall * (n * res - y) + side * np.abs(x - (n // 2) * res)


@pytest.mark.parametrize("kind", ["canal", "chalk", "river"])
def test_path_floodplain_needs_a_natural_channel(kind):
    # Each row drains to its centre and then south, 0.75 km² at a time.
    # The mapped canal runs along a ridge above the adjoining land.
    z = np.arange(115.0, 99.0, -1)[:, None] + [1, 0, 1]
    dug = np.zeros(z.shape, bool)
    if kind == "canal":
        z[:, 1] += 50
        dug[:, 1] = True
    ways = np.tile(np.array([1, 4, 16], dtype="uint8"), (len(z), 1))
    ways[-1, 1] = 0
    flw = pyflwdir.from_array(ways, ftype="d8")
    share = habitat.channel_share(np.full(z.shape, kind == "chalk"))
    rt = habitat.route(flw, z, 500, np.zeros_like(dug), share, 300, dug, flood_rule="path")
    assert rt.count[-1, 1] * 0.25 == 12
    if kind == "river":
        assert rt.channel[-1].tolist() == [False, True, False]
        assert rt.flood[-1].all()  # neighbouring land can flood too
        assert not rt.flood[0].any()
    else:
        assert not rt.flood.any()


def test_strip_is_shared_between_pixels_exactly():
    d = np.arange(0, 100, 10.0)
    for lo, hi in ((0, 1.3), (1.3, 7.7), (2, 30)):
        share = habitat._overlap(d, 5.0, lo, hi)
        assert (share * np.r_[5, np.full(9, 10)]).sum() == pytest.approx(hi - lo)


def test_riverbank_area_matches_its_rule():
    river = habitat.Rivers([(np.full(301, 1505.0), np.linspace(3005, -5, 301), np.full(301, 400.0), np.full(301, 400 * 300.0), np.arange(300, -1, -1) * 10.0)])
    px = habitat.classify(valley(), F, np.zeros(F.shape, bool), 300.0, river)
    w = habitat.channel_width(400 * 300.0)
    rows = slice(50, 250)
    on = px.water[rows, 140:161].sum(1) * 10
    bank = px.bank[rows, 140:161].sum(1) * 10
    np.testing.assert_allclose(on, w, rtol=0.05)
    np.testing.assert_allclose(bank, 2 * np.clip(w, 5, 30), rtol=0.05)


@pytest.mark.parametrize("res", [50.0, 25.0, 12.5])
@pytest.mark.parametrize("width", [6.0, 20.0])
@pytest.mark.parametrize("angle", [0, 20, 45])
def test_oriented_river_keeps_true_water_and_bank_area(res, width, angle):
    from wold.grid import YEAR_S

    span = 8000.0
    n = round(span / res)
    th = np.radians(angle)
    y, x = np.mgrid[0:n, 0:n] * res
    dx, dy = x - span / 2, y - span / 2
    along = dx * np.cos(th) + dy * np.sin(th)
    across = -dx * np.sin(th) + dy * np.cos(th)
    z = 100.0 - 0.01 * along + 0.1 * np.abs(across)
    grid = Grid("EPSG:27700", res, 0, 0, span, span)
    flow = (width / habitat.P["width_coef"]) ** 2 / habitat.P["bankfull_x_mean"] * YEAR_S / 1e3
    s = np.linspace(-span, span, 400)
    rx = span / 2 + s * np.cos(th)
    ry = span - (span / 2 + s * np.sin(th))
    river = habitat.Rivers([(rx, ry, np.full_like(s, 100.0), np.full_like(s, flow), s[-1] - s)])
    px = habitat.classify(z, grid, np.zeros((n, n), bool), 1e-6, river)
    length = 4000.0
    window = (along > -length / 2) & (along <= length / 2) & (np.abs(across) < 500.0)
    water_per_m = px.water[window].sum() * res**2 / length
    bank_per_m = px.bank[window].sum() * res**2 / length
    want_bank = 2 * np.clip(width, habitat.P["bank_min_m"], habitat.P["bank_max_m"])
    assert water_per_m == pytest.approx(width, rel=0.03)
    assert bank_per_m == pytest.approx(want_bank, rel=0.03)
    assert (px.water >= 0).all() and (px.bank >= 0).all() and (px.water + px.bank <= 1 + 1e-12).all()


def test_line_shares_handles_heads_bends_and_isolated_pixels():
    from scipy import ndimage

    def run(line, res=50.0, width=6.0):
        d, idx = ndimage.distance_transform_edt(~line, return_indices=True)
        return habitat._line_shares(line, np.full(line.shape, width), idx[0], idx[1], d, res, 1.0, 5.0, 30.0)

    # Finite horizontal line: no leakage behind head, exact total area
    head = np.zeros((100, 140), bool)
    head[50, 30:110] = True
    for res, width in [(50.0, 6.0), (12.5, 20.0)]:
        w, b = run(head, res, width)
        for share in (w, b):
            assert not share[:, :30].any()
            assert not share[:, 110:].any()
        assert w.sum() * res / 80 == pytest.approx(width)
        assert b.sum() * res / 80 == pytest.approx(2 * width)

    # Diagonal ends cut through pixels. Each of the 80 steps spans a pixel diagonal.
    diagonal = np.eye(140, dtype=bool)
    diagonal[:30] = diagonal[110:] = False
    w, b = run(diagonal, 12.5, 20.0)
    assert w[29, 30] + b[29, 30] == pytest.approx(0.5)
    assert w.sum() * 12.5 / (80 * np.sqrt(2)) == pytest.approx(20.0)
    assert b.sum() * 12.5 / (80 * np.sqrt(2)) == pytest.approx(40.0)

    # Isolated single pixel: falls back cleanly without NaN
    one = np.zeros((11, 11), bool)
    one[5, 5] = True
    w, b = run(one)
    assert w[5, 5] == pytest.approx(6.0 / 50.0) and b[5, 5] == pytest.approx(12.0 / 50.0)
    assert np.isfinite(w).all() and np.isfinite(b).all()

    # 90-degree bend keeps area within 3 %
    bend = np.zeros((120, 120), bool)
    bend[30, 30:81] = True
    bend[30:81, 80] = True
    w, b = run(bend)
    assert w.sum() * 2500 / (100 * 50.0) == pytest.approx(6.0, rel=0.03)
    assert b.sum() * 2500 / (100 * 50.0) == pytest.approx(12.0, rel=0.03)


def test_context_rivers_bring_water_in():
    river = habitat.Rivers([(np.full(301, 1505.0), np.linspace(3005, -5, 301), np.linspace(400, 409, 301), np.linspace(400, 409, 301) * 300, np.arange(300, -1, -1) * 10.0)])
    dry = habitat.classify(valley(), F, np.zeros(F.shape, bool), 300.0)
    wet = habitat.classify(valley(), F, np.zeros(F.shape, bool), 300.0, river)
    assert dry.area_km2.max() < 10
    assert 400 < wet.area_km2.max() < 410
    assert (wet.kind == habitat.FLOODPLAIN).any() and not (dry.kind == habitat.FLOODPLAIN).any()


def test_bands_rise_from_the_stream_and_cliffs_are_steep():
    z = valley(side=0.05)
    z[:, 280:] += 200
    px = habitat.classify(z, F, np.zeros(F.shape, bool), 300.0)
    row = px.kind[250]
    assert row[153] == habitat.FLOOR and row[200] in (habitat.LOWER, habitat.MID)
    assert (px.kind[50:250, 279:281] == habitat.STEEP).any()
    assert (px.hand[250, 151:270] >= px.hand[250, 150]).all()


def test_even_bed_cancels_a_bump_under_the_channel():
    z = np.full((12, 3), 10.0)
    ways = np.tile(np.array([1, 4, 16], dtype="uint8"), (len(z), 1))
    ways[-1, 1] = 0
    flw = pyflwdir.from_array(ways, ftype="d8")
    dry = np.zeros(z.shape, bool)

    def neighbour():
        rt = habitat.route(flw, z, 500, dry, np.ones_like(z), 300)
        assert rt.channel[6, 1] and not rt.channel[6, 0]
        assert np.all(rt.hand >= 0)
        return habitat.pixel_shares(z, 500, dry, rt, dry, np.zeros_like(z)).height[6, 0]

    flat = neighbour()
    assert flat > 0
    z[6, 1] += 5
    assert neighbour() == pytest.approx(flat, abs=1e-5)


def test_heights_count_from_the_water_or_the_ground():
    n = np.zeros(F.shape, bool)
    old, new = (habitat.classify(valley(), F, n, 300.0, heights=k) for k in ("ground", "water"))
    np.testing.assert_array_equal(old.kind, new.kind)
    np.testing.assert_array_equal(old.height, old.hand)
    gap = (new.height - old.height)[100:290, 130:170]
    wide = habitat.channel_width(3.0 * 1.5 * 300)  # the valley drains 1.5 km by 3
    assert 0 < gap.min() and gap.max() <= habitat.bank_top(wide)
    on = new.bank > 0
    assert np.all((new.bank_height[on] > 0.45) & (new.bank_height[on] < 1))
    lake = n.copy()
    lake[:, 140:161] = True  # mapped water is already at its own height
    a, b = (habitat.classify(valley(), F, lake, 300.0, heights=k) for k in ("ground", "water"))
    np.testing.assert_array_equal(a.height[100:200, 100:139], b.height[100:200, 100:139])


def test_a_bank_is_as_high_over_the_water_as_banks_of_its_width():
    seen = {2: 0.53, 4.5: 1.00, 8.5: 1.27, 17: 1.75, 34: 2.45, 80: 3.25}  # River Habitat Survey medians, sites not fitted to
    for width, height in seen.items():
        assert 0.5 < habitat.bank_top(width) / height < 2


def test_only_the_riverbank_takes_other_values():
    old = habitat.classes(scour=0.03, flood_days=40.0)
    assert old[habitat.BANK]["scour"] == 0.03 and habitat.CLASSES[habitat.BANK]["scour"] == 0.003
    assert old[habitat.BANK]["flood_days"] == 40 and habitat.CLASSES[habitat.BANK]["flood_days"] == 2
    assert [c for k, c in enumerate(old) if k != habitat.BANK] == [c for k, c in enumerate(habitat.CLASSES) if k != habitat.BANK]
    with pytest.raises(ValueError, match="wetness"):
        habitat.classes(wetness=1)


def test_the_floodplain_takes_other_flood_days():
    old = habitat.classes(floodplain_flood_days=10.0)
    assert old[habitat.FLOODPLAIN]["flood_days"] == 10 and habitat.CLASSES[habitat.FLOODPLAIN]["flood_days"] == 2.2
    assert [c for k, c in enumerate(old) if k != habitat.FLOODPLAIN] == [c for k, c in enumerate(habitat.CLASSES) if k != habitat.FLOODPLAIN]


def test_wide_water_gets_no_riverbank():
    z = valley()
    lake = np.zeros(F.shape, bool)
    lake[100:180, 110:190] = True  # 800 m across
    px = habitat.classify(z, F, lake, 300.0)
    assert px.water[lake].min() == 1
    assert px.bank[120:160, 95:109].sum() == 0


def test_fractions_and_area(store, raw, tmp_path):
    root, m, _ = store
    mosaic = wold.fetch(BOX.bounds, "open", root).fields["site_fraction[class]"].astype(float)
    np.testing.assert_allclose(mosaic.sum(-1), 1, atol=1e-6)
    cut(BOX, "open", tmp_path, raw, habitat_preset="tile")
    tile = wold.fetch(BOX.bounds, "open", tmp_path).fields["site_fraction[class]"].astype(float)
    assert set(np.unique(tile)) == {0.0, 1.0} and (tile.sum(-1) == 1).all()
    assert mosaic.sum() == pytest.approx(tile.sum(), rel=1e-6)
    np.testing.assert_array_equal(mosaic.argmax(-1), tile.argmax(-1))
    assert m["habitat"]["environments"]["classes"] >= 5
    assert (mosaic[-1, :, habitat.WATER] == 1).all()  # tidal


def test_conditions_are_finite_where_a_class_has_area(store):
    root, *_ = store
    f = wold.fetch(BOX.bounds, "open", root).fields
    on = f["site_fraction[class]"] > 0
    assert np.isfinite(f["soil_depth[class]"][on]).all()
    assert np.isfinite(f["base_status[class]"][on]).all()
    assert (f["soil_depth[class]"][..., habitat.STEEP][on[..., habitat.STEEP]] < 0.6).any()


def test_a_bump_on_the_river_is_evened_and_a_steep_bed_is_not():
    z = 100 - 5.0 * np.arange(20)
    down, on = np.r_[np.arange(1, 20), 19], np.ones(20, bool)
    even = lambda ground: habitat._even(down, on, np.arange(1.0, 21), ground, 5)  # noqa: E731
    np.testing.assert_array_equal(even(z), z)
    bump = z.copy()
    bump[10] += 12
    assert abs(even(bump) - z).max() <= 5


def test_fifths_are_equal_areas_of_the_free_ground():
    n, f, res = 60, 20, 50.0
    x = np.mgrid[0:n, 0:n][1] * res
    z, free, channel = 5 + 0.02 * x, np.ones((n, n)), np.zeros((n, n), bool)
    channel[:, 0] = True
    p = habitat.fifths(z, free, channel, res, f)
    assert p["part_to_hollow"].shape == (3, 3, 5) and np.allclose(p["part_slope"], 0.02)
    assert (np.diff(p["part_drain"], axis=-1) >= 0).all() and (np.diff(p["part_to_hollow"], axis=-1) <= 0).all()
    assert np.allclose(p["part_to_hollow"][1, 1], x[0, 20:40].reshape(5, 4).mean(1)[::-1])
    far = np.where(x < x[0, 30], 0.0, 1.0)
    q = habitat.fifths(z, far, channel, res, f)["part_to_hollow"]
    assert np.isnan(q[:, 0]).all() and np.allclose(q[1, 1], x[0, 30:40].reshape(5, 2).mean(1)[::-1])
    half = habitat.fifths(z, np.where(x == x[0, 20], 0.5, 1.0), channel, res, f)["part_to_hollow"][1, 1]
    assert half.mean() == pytest.approx((x[0, 20:40].sum() - 0.5 * x[0, 20]) / 19.5)


def test_a_hollow_is_where_enough_steep_ground_drains():
    z = np.add.outer(np.zeros(5), np.arange(5) * 5.0)
    area, none = np.full((5, 5), 0.1), np.zeros((5, 5), bool)
    assert not habitat.hollows(z, none, none, area, 50.0).any()
    area[2, 2], z[0, 0] = 0.3, np.nan
    got = habitat.hollows(z, none, none, area, 50.0)
    assert got[2, 2] and got[0, 0] and not got[4, 4]


def test_free_ground_leaves_out_water_bank_and_floodplain():
    px = habitat.classify(valley(), F, np.zeros(F.shape, bool), 300.0)
    free = habitat.free_share(px)
    assert (free[px.kind == habitat.FLOODPLAIN] == 0).all() and np.allclose((free + px.water + px.bank)[px.kind != habitat.FLOODPLAIN], 1) and (free >= 0).all()


@pytest.mark.parametrize("extra", [(), ("convergent",), ("valleys",)])
def test_parts_come_out_the_same_whole_and_by_basin(tmp_path, raw, extra):
    kw = dict(habitat_preset="mosaic", water="natural", terrain="os_terrain50", more=("units", "parts", *extra), raw=raw)
    a = cut(BOX, "open", tmp_path / "a", **kw)
    cut(BOX, "open", tmp_path / "b", scratch=tmp_path, **kw)
    plain = cut(BOX, "open", tmp_path / "c", **(kw | {"more": ()}))
    one, two, old = (wold.fetch(BOX.bounds, root=tmp_path / k) for k in "abc")
    assert set(one.fields) - set(old.fields) == {"rock_unit", "drift_unit", "part_to_hollow", "part_drain", "part_slope"} and plain["call"]["more"] == []
    for k in old.fields:
        assert np.array_equal(one.fields[k], old.fields[k], equal_nan=True), k
    for k in ("part_to_hollow", "part_drain", "part_slope"):
        assert one.fields[k].shape == (*BOX.shape, 5) and np.array_equal(one.fields[k], two.fields[k], equal_nan=True), k
    assert a["fields"]["rock_unit"]["enum"][-1] == "soft_clay"
    assert "till is clayey where the first named topsoil is finer than sandy loam" in a["fields"]["drift_unit"]["note"]
    assert ("valley_search_m" in (tmp_path / "a/open/CARD.md").read_text()) == ("valleys" in extra)


def test_a_cell_names_the_stream_it_drains_to():
    """A channel down the third column of cells, all ground falling to it; the last row of pixels meets nothing."""
    f, n = 2, 8
    row, col = np.mgrid[0:n, 0:n]
    meets = row * n + 5
    meets[6:] = -1
    flow = np.where(col == 5, 1.0 + row, 0.1)
    here = row * n + col
    down = np.where(col == 5, here + n, here)
    down[-1, 5] = -1
    got = habitat.cell_streams(meets, flow, down, f)
    assert (got["next_south"][:2, 2] == 1).all() and (got["next_east"][:2, 2] == 0).all()
    assert np.isnan(got["next_south"][2, 2]) and np.isnan(got["next_south"][:, [0, 1, 3]]).all()
    assert (got["stream_east"][:3] == np.array([2, 1, 0, -1])).all() and (got["stream_south"][:3] == 0).all()
    assert (got["stream_flow"][:3] == np.array([[2.0], [4.0], [6.0]])).all()
    assert np.isnan(got["stream_flow"][3]).all()


def test_streams_are_the_same_wherever_the_box_lies(raw, tmp_path, monkeypatch):
    """On nearly flat ground, where a stream can come in by many ways."""
    from conftest import X0, Y0

    c = sys.modules["wold.cut"]
    from wold.store import fetch

    def plain(_, grid):
        x, y = np.meshgrid(grid.xmin + (np.arange(grid.shape[1]) + 0.5) * grid.res - X0, grid.ymax - (np.arange(grid.shape[0]) + 0.5) * grid.res - Y0)
        return 5 + y / 4000 + 0.8 * np.sin(x / 310 + y / 900) + 0.6 * np.sin(y / 270 - x / 700)

    for k in ("os_terrain50", "os_terrain50_smooth"):
        monkeypatch.setitem(c.ELEVATION, k, plain)
    both = (X0 + 8500, Y0 + 8500, X0 + 11_000, Y0 + 11_000)
    one, two = (X0 + 8000, Y0 + 8000, X0 + 11_000, Y0 + 11_000), (X0 + 8500, Y0 + 8500, X0 + 11_500, Y0 + 11_500)
    how = dict(habitat_preset="mosaic", terrain="os_terrain50_smooth", more=("streams",), context=Grid("EPSG:27700", 50, X0, Y0, X0 + 20_000, Y0 + 20_000))
    with pytest.raises(ValueError, match="margin"):
        c.cut(Grid("EPSG:27700", 100, *one), "open", tmp_path / "x", raw, **how)
    a, b = (c.cut(Grid("EPSG:27700", 100, *v), "open", tmp_path / k, raw, margin=5000, **how) and fetch(both, "open", tmp_path / k).fields for k, v in (("a", one), ("b", two)))
    assert np.isfinite(a["stream_flow"]).mean() > 0.9
    for k in c.STREAMS:
        assert np.isclose(a[k], b[k], rtol=0.05, equal_nan=True).mean() > 0.99, k


@pytest.mark.parametrize("slope", [0.2, 0.35, 0.4, 0.5, 0.6, 0.7])
def test_open_spurs_drain_to_the_valley_at_each_pixel_size(slope):
    # Three smooth spurs, 600 m apart, falling along the valley at 8%.
    means = []
    for res in (50, 25, 12.5):
        y, x = np.mgrid[:3000:res, :1800:res]
        z = slope * 600 / (2 * np.pi) * np.cos(x * 2 * np.pi / 600) - 0.08 * y
        area = habitat.drained_km2(z, res)
        none = np.zeros_like(z, bool)
        channel = habitat.hollows(z, none, none, area, res, convergent=True)
        parts = habitat.fifths(z, np.ones_like(z), channel, res, int(600 / res))
        means.append(parts["part_to_hollow"][2:4, 1].mean())
    assert max(means) < 1.1 * min(means)
    assert np.allclose(means, 150, rtol=0.1)  # mean of 0 to 300 m


def test_convergent_hollows_keep_water_and_courses_on_a_plane():
    z = np.add.outer(np.arange(7) * 25.0, np.zeros(7))
    area = np.full(z.shape, 0.02)
    water, course = np.zeros_like(z, bool), np.zeros_like(z, bool)
    water[1, 1] = course[4, 3] = True
    z[0, 0] = np.nan
    assert habitat.hollows(z, water, course, area, 50)[3, 3]
    got = habitat.hollows(z, water, course, area, 50, convergent=True)
    assert np.array_equal(got, water | course | np.isnan(z))
    assert np.array_equal(got, habitat.hollows(z, water, course, area, 50, valleys=True))


@pytest.mark.parametrize("angle,shift", [(0, 25), (15, 0), (45, 12.5)])
@pytest.mark.parametrize("slope", [0.2, 0.35, 0.4, 0.5, 0.6, 0.7])
def test_valley_bottoms_agree_across_pixel_sizes(angle, shift, slope):
    means = []
    t = np.radians(angle)
    for res in (50, 25, 12.5):
        y, x = np.mgrid[-2400:2400:res, -2400:2400:res]
        across = x * np.cos(t) + y * np.sin(t) + shift
        along = y * np.cos(t) - x * np.sin(t)
        z = slope * 600 / (2 * np.pi) * np.cos(across * 2 * np.pi / 600) - 0.08 * along
        area = habitat.drained_km2(z, res)
        none = np.zeros_like(z, bool)
        channel = habitat.hollows(z, none, none, area, res, valleys=True)
        parts = habitat.fifths(z, np.ones_like(z), channel, res, int(600 / res))
        means.append(parts["part_to_hollow"][3:5, 3:5].mean())
        centre = (x >= -600) & (x < 600) & (y >= -600) & (y < 600)
        exact = np.abs(across[centre] % 600 - 300).mean()
        assert means[-1] == pytest.approx(exact, rel=0.1)
    assert max(means) <= 1.1 * min(means)


@pytest.mark.parametrize("res", [50, 25, 12.5])
def test_valley_needs_a_routed_peak_within_50_metres(res):
    y, x = np.mgrid[-10:11, -10:11] * res
    z = x**2 / 200 - 0.08 * y
    none = np.zeros_like(z, bool)
    for offset in (50, 50 + res):
        area = (x == offset).astype(float)
        channel = habitat.hollows(z, none, none, area, res, valleys=True)
        assert np.array_equal(channel, (x == 0) & (offset == 50))


def test_rhs_width_rule_raises_small_stream_banks_and_rejects_unknown():
    y, x = np.mgrid[0:60, 0:60].astype(float)
    z = 200 - 0.5 * y + 0.4 * np.abs(x - 30)
    grid = Grid("EPSG:27700", 50.0, 0.0, 0.0, 3000.0, 3000.0)
    water = np.zeros(z.shape, bool)
    hey = habitat.classify(z, grid, water, 1000.0)
    rhs = habitat.classify(z, grid, water, 1000.0, width_rule="rhs")
    assert rhs.bank_height[rhs.bank > 0].mean() > hey.bank_height[hey.bank > 0].mean() + 0.1
    assert np.array_equal(hey.kind, rhs.kind)
    with pytest.raises(ValueError, match="width rule"):
        habitat.channel_width(100.0, rule="unknown")
