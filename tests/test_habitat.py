import numpy as np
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


def test_a_great_rivers_flood_backs_up_a_stream_beside_it():
    """A stream of 12 km2 (1) joins a river of 10,000 km2 (0) and runs across its plain; 2 and 3 are ground beside the stream, 4 beyond the river's flood."""
    from pyflwdir import dem

    down, z = np.array([0, 0, 1, 2, 3]), np.array([0.0, 1.0, 4.5, 14.0, 17.0])
    area, up = np.array([1e4, 12.0, 0.01, 0.005, 0.0025]), np.arange(5)
    river, stream = 1e4**0.3, 1 + 12**0.3
    assert stream < z[2] < z[3] < river < z[4]
    assert habitat._backed(down, up, z, area, 10.0, 0.3).tolist() == [True, True, True, True, False]
    assert dem.floodplains(down, up, z.astype("float32"), area, 10.0, 0.3).tolist() == [1, 1, 0, 0, 0]


def test_backwater_only_adds_and_adds_nothing_in_steep_land():
    rng = np.random.default_rng(3)
    from pyflwdir import dem

    n = 400
    down = np.r_[0, [rng.integers(max(i - 6, 0), i) for i in range(1, n)]]
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = z[down[i]] + rng.random() * 3
    area = np.zeros(n)
    for i in range(n - 1, -1, -1):
        area[i] += 1
        if i:
            area[down[i]] += area[i]
    was, now = dem.floodplains(down, np.arange(n), z.astype("float32"), area, 10.0, 0.3) == 1, habitat._backed(down, np.arange(n), z, area, 10.0, 0.3)
    assert not (was & ~now).any()  # it only adds
    steep = z * 100
    assert (habitat._backed(down, np.arange(n), steep, area, 10.0, 0.3) == (dem.floodplains(down, np.arange(n), steep.astype("float32"), area, 10.0, 0.3) == 1)).all()
