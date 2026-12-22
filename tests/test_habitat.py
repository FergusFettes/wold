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


def test_open_sea_is_what_the_long_way_gives():
    z = np.full((120, 120), np.nan)
    p = habitat.classify(np.where(np.arange(120) < 60, 5.0, z), Grid("EPSG:27700", 50, 0, 0, 6000, 6000), np.zeros(z.shape, bool), 300, cell=20)
    far = habitat.summarise(habitat.Pixels(**{k: v[:, 100:] for k, v in vars(p).items()}), 20, z[:, 100:], keep_empty=True)
    sea = habitat.open_sea(6, 1)
    assert far.keys() == sea.keys()
    for k in sea:
        np.testing.assert_array_equal(far[k], sea[k], err_msg=k)
