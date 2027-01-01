"""Today's mapped bog keeps the water of open bog under trees, and what bogs shed goes to their stream."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from test_exchange import _gone_on, ground, parted  # noqa: F401  (`ground` is a fixture)

from wold import exchange
from wold.rivernet import Net, lots

DOWN = np.array([1, 2, -1, 4, -1])
ENTERS = np.arange(60.0).reshape(5, 12)


@pytest.fixture
def rivers(monkeypatch, tmp_path):
    """A river through the first three squares and one through the last two; 400 m to a stream on all."""
    monkeypatch.setattr(exchange, "net", lambda *a: Net(DOWN, *lots(DOWN), ENTERS, np.zeros(5, bool)))
    monkeypatch.setattr(exchange, "to_channel", lambda lines, at: np.full(len(at), 400.0))
    np.savez(tmp_path / "lines.npz", cell=[0], down=[0], area_km2=[0], flow=[0])
    return tmp_path / "lines.npz"


@pytest.fixture
def mapped(monkeypatch, ground):  # noqa: F811
    """The same ground with bog on the first and the fourth square."""
    read = exchange.read_cells
    monkeypatch.setattr(exchange, "read_cells", lambda *a: (lambda p, f: (dataclasses.replace(p, bog=np.isin(np.arange(5), (0, 3)), fen=np.zeros(5, bool)), f))(*read(*a)))
    return ground


def run(g, years, cover=0.8):
    for y in range(years):
        f = g.forcing(range(y, y + 1))
        g.accept(y, {"crown_cover": np.full((*g.grid.shape, len(g.classes)), cover)})
    return {k: v[0][g.at] for k, v in f.items() if v.ndim > 3}


def test_mapped_bog_is_wet_under_trees_and_no_other_square_changes(mapped, rivers):
    off, on = mapped(1, rivers=rivers, shore=False, bog_water=False), mapped(1, rivers=rivers, shore=False)
    a, b = run(off, 15), run(on, 15)
    bog, slope = np.array([0, 3]), 2
    assert (a["water_depth"][bog, slope] > 2).all() and (b["water_depth"][bog, slope] < 0.5).all()
    for k in a:
        np.testing.assert_array_equal(a[k][[1, 2, 4]], b[k][[1, 2, 4]])
    np.testing.assert_allclose(run(mapped(1, rivers=rivers, shore=False, bog_water=True), 15, cover=0.0)["water_depth"][bog, slope], b["water_depth"][bog, slope])  # whatever stands on it
    assert "bog_water" not in off._how and on._how["bog_water"] is True


@pytest.mark.parametrize("peat", [False, True])
def test_every_drop_is_booked_once(mapped, ground, rivers, peat):  # noqa: F811
    """Rain on all the land leaves by leaf, air or stream, or is still there: the two engines, each on its own land."""
    bog = np.zeros((2, 5, 5))
    bog[:, 0, :2], bog[:, 3] = 0.6, 1.2
    g = ground(1, rivers=rivers, shore=False, bog_water=True, grown=parted(bog)) if peat else mapped(1, rivers=rivers, shore=False, bog_water=True)
    run(g, 5)
    was = [(e.books[0].copy(), e.stored()[0].copy()) for _, e in g._engines()]
    g.forcing(range(5, 6))
    of_bog = g.bog_part * g.beside  # share of the square's land
    land = [np.where((g.engine.ground.area.sum(-1) > 0).ravel(), 1 - of_bog, 0), of_bog[g.bogs]]
    at = [np.arange(5), g.bogs]
    rain, left = np.zeros(5), np.zeros(5)
    for (books, stored), (_, e), part, i in zip(was, g._engines(), land, at, strict=True):
        got = e.books[0] - books
        rain[i] += part * got[:, 0]
        left[i] += part * (got[:, 1:4].sum(-1) + e.stored()[0] - stored)
        assert np.abs(e.residual()).max() < 1e-7
    np.testing.assert_allclose(rain, g.weather(5, *g.squares)["pr"].sum(-1), atol=1e-9)
    np.testing.assert_allclose(left, rain, atol=1e-7)
    # what comes to a stream, in m3 a month: from upstream of the window and off its own bog
    comes = g._stream()["flow"][0] * g.engine.net_land[:, None]
    shed = np.zeros((5, 12))
    here = g.wet[g.bogs]
    shed[g.bogs[here]] = g.mire.sent[0][here]
    np.testing.assert_allclose(comes, ENTERS + shed * (of_bog * g.dry_land)[:, None], atol=1e-9)
    assert of_bog[0] > 0 and of_bog[1] == 0


def test_the_plain_beside_a_bog_keeps_its_ground(mapped, rivers):
    """The bank and the plain are as wide and as deep as before, though the slopes are worked elsewhere."""
    off, on = (mapped(1, rivers=rivers, shore=False, bog_water=v) for v in (False, True))
    for k in ("_yield", "_top", "_seep", "_base", "_mound", "cap"):
        np.testing.assert_array_equal(getattr(off.engine, k), getattr(on.engine, k))
    assert on.engine.ground.area[0].tolist() == pytest.approx([0, 1, 0]) and on.engine.ground.area[1].tolist() == off.engine.ground.area[1].tolist()


def test_a_square_that_is_all_bog_has_a_stream_still(mapped, rivers, monkeypatch):
    read = exchange.read_cells
    monkeypatch.setattr(exchange, "read_cells", lambda *a: (lambda p, f: (dataclasses.replace(p, area=np.where(np.arange(5)[:, None] == 0, [0.0, 0, 1], p.area)), f))(*read(*a)))
    g = mapped(1, rivers=rivers, shore=False, bog_water=True)
    f = run(g, 3)
    assert g.beside[0] == 1 and g.bog_part[0] == 1 and (g._stream()["flow"][0, 0] > 0).any()
    assert np.isfinite(f["wetness"]).all() and np.abs(g.engine.residual()).max() < 1e-7


def test_a_run_kept_from_before_it_was_the_default_comes_back_without_it(mapped, rivers, monkeypatch):
    monkeypatch.setattr(exchange, "mark", lambda x: "one")
    new, old = (mapped(1, rivers=rivers, shore=False, **how) for how in ({}, {"bog_water": False}))
    weather, new, old = new.weather, new.settings(), old.settings()
    assert "bog_water" not in old["how"]
    assert not exchange.MapGround.again(old, weather=weather).bog_water and exchange.MapGround.again(new, weather=weather).bog_water


def test_without_rivers_it_is_off(mapped):
    assert not mapped(1).bog_water


def test_mapped_bog_needs_rivers_and_ground_without_bog_needs_none(mapped, monkeypatch):
    with pytest.raises(ValueError, match="needs `rivers`"):
        mapped(1, bog_water=True)
    read = exchange.read_cells
    monkeypatch.setattr(exchange, "read_cells", lambda *a: (lambda p, f: (dataclasses.replace(p, bog=np.zeros(5, bool)), f))(*read(*a)))
    a, b = run(mapped(1), 3), run(mapped(1, bog_water=True), 3)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


@pytest.mark.parametrize("peat", ["mapped", "whole", "parts"])
def test_it_goes_on_to_the_bit_midway(mapped, ground, rivers, tmp_path, monkeypatch, peat):  # noqa: F811
    (tmp_path / "store/open").mkdir(parents=True)
    (tmp_path / "store/open/manifest.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(exchange, "mark", (lambda was: lambda x: "lines" if isinstance(x, Path) and x.name == "lines.npz" else was(x))(exchange.mark))
    bog = np.zeros((10, 5, 5))
    bog[1:, 0, :2], bog[5:, 2] = 0.6, 1.2
    history = {"mapped": None, "parts": parted(bog), "whole": dataclasses.replace(parted(bog), bog=bog[..., 0], way=None, tan=None)}[peat]
    make = lambda: (mapped if peat == "mapped" else ground)(1, rivers=rivers, shore=False, bog_water=True, **({} if history is None else {"grown": history}))  # noqa: E731
    one = make()
    wet, classes = one.weather, len(one.classes)
    longer = lambda y, r, c: wet(y % 120, r, c)  # noqa: E731

    def long():
        g = make()
        g.weather = longer
        return g

    done, _ = _gone_on(long, 90, 130, 1, tmp_path / "water", lambda y: np.random.default_rng(y).random((2, 3, classes)))
    assert all(np.abs(e.residual()).max() < 1e-6 for _, e in done._engines())
    if peat != "mapped":
        assert done.bog_part[0] > 0


def test_bog_and_the_ground_beside_it_take_the_one_evaporation_asked_for(mapped, rivers, monkeypatch):
    """With `evaporation="sun"` too: both engines drink by the sun, and the store's `pet` by warmth is not looked at."""
    read, f = exchange.read_cells, exchange.fetch().fields
    monkeypatch.setattr(exchange, "read_cells", lambda *a, evaporation=exchange.USUAL: (lambda p, got: (p, got | {"pet": exchange.asked_by(got, evaporation)["pet"]}))(*read(*a)))
    make = lambda by: exchange.MapGround("store", (2000, 4000, 5000, 6000), rivers=rivers, shore=False, bog_water=True, evaporation=by)  # noqa: E731
    was, sun = f["pet"], 0.6 * f.pop("pet_sun")
    warm = run(make("warmth"), 5)
    f["pet"] = sun
    want = run(make("warmth"), 5)
    f["pet"], f["pet_sun"] = np.full_like(was, np.nan), sun
    g = make("sun")
    got = run(g, 5)
    for k in want:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    assert g.mire is not None and g._how["bog_water"] is True and g._how["evaporation"] == "sun" and g.pet_form == "sun"
    bog, plain = [0, 3], [1, 2, 4]
    assert all((got["water_depth"][at] != warm["water_depth"][at]).any() for at in (bog, plain))
    assert all(np.abs(e.residual()).max() < 1e-7 for _, e in g._engines())


def test_texture_water_keeps_the_mapped_bogs_own_store(mapped, rivers):
    g = mapped(1, rivers=rivers, shore=False, awc_structure="moderate")
    loam = 0.3 * 190 + 0.3 * 170
    bog = 0.6 * 1000 * exchange.VALUE["bog_held"]
    np.testing.assert_allclose(g.static()["awc"][g.at], [np.mean([loam, bog, bog]), loam, loam, np.mean([loam, bog, bog]), loam], rtol=1e-6)
