"""Failed, empty and fine-terrain cuts, and what a store says about itself."""

import json

import numpy as np
import pytest
from conftest import BOX, X0, Y0, height, tif

import wold
from wold import card, store
from wold.cut import cut, habitats, plan_sources
from wold.grid import Grid
from wold.sources import ChecksumError, ground, terrain

BNG = "EPSG:27700"
SMALL = Grid(BNG, 1000, X0 + 6000, Y0 + 8000, X0 + 9000, Y0 + 11_000)


def fine_terrain(raw, g):
    x, y = np.meshgrid(g.xmin + (np.arange(g.shape[1]) + 0.5) * g.res, g.ymax - (np.arange(g.shape[0]) + 0.5) * g.res)
    return height(x, y) + np.sin(x / 130) * np.cos(y / 170)


def test_a_failed_cut_keeps_the_old_store(raw, tmp_path, monkeypatch):
    cut(SMALL, "open", tmp_path / "out", raw)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
    monkeypatch.setattr(store, "write_block", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        cut(SMALL, "open", tmp_path / "out", raw, overwrite=True)
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["open"]


@pytest.mark.parametrize("source", ["ea_lidar", "os_terrain50_smooth"])
def test_split_equals_whole_on_fine_terrain(raw, tmp_path, monkeypatch, source):
    monkeypatch.setitem(terrain.ELEVATION, source, fine_terrain)
    box = Grid(BNG, 1000, X0 + 5000, Y0 + 7000, X0 + 13_000, Y0 + 13_000)
    _, plan = plan_sources(box, None, None)
    rain = 200 + 7 * np.arange(48.0).reshape(6, 8)
    a, _ = habitats(raw, box, plan, "mosaic", terrain=source, runoff=rain)
    b, _ = habitats(raw, box, plan, "mosaic", terrain=source, runoff=rain, scratch=tmp_path, group_px=256, block=3)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert a["height_over_stream"].tobytes() == b["height_over_stream"].tobytes()


def test_a_new_download_must_match_the_recorded_checksum(raw):
    raw.download = True

    def write(text):
        return lambda tmp: tmp.write_text(text)

    p = raw.add("chelsa_v21", "x/a.tif", "http://example.invalid", write("one"))
    locked = raw.lock()["x/a.tif"]
    p.unlink()
    with pytest.raises(ChecksumError):
        raw.add("chelsa_v21", "x/a.tif", "http://example.invalid", write("two"))
    assert raw.lock()["x/a.tif"] == locked and not list(p.parent.iterdir())
    assert raw.add("chelsa_v21", "x/a.tif", "http://example.invalid", write("one")).read_text() == "one"


@pytest.mark.parametrize("preset", [None, "mosaic"])
def test_a_box_of_sea_can_be_cut(raw, tmp_path, preset):
    sea = Grid(BNG, 1000, X0 + 2000, Y0 + 2000, X0 + 5000, Y0 + 4000)
    m = cut(sea, "open", tmp_path / "out", raw, habitat_preset=preset)
    t = wold.fetch(sea.bounds, "open", tmp_path / "out", verify=True)
    assert (t.fields["land_fraction"] == 0).all() and m["fields"]["land_fraction"]["status"] == "present"
    assert np.isfinite(t.fields["tas"]).all()


def test_card_describes_the_cut_it_belongs_to(raw, tmp_path, monkeypatch):
    m = cut(SMALL, "everything", tmp_path / "old", raw, use={"climate": ["chelsa_trace21k"]}, habitat_preset="mosaic")
    text = (tmp_path / "old/everything/CARD.md").read_text()
    assert "13.7 ka BP" in text and "1981-2010" not in text.split("## Known faults")[1]
    assert "Terrain pixels are 50 m" in text
    m = json.loads(json.dumps(m))
    m["habitat"]["pixel_m"] = 10.0
    assert "Terrain pixels are 10 m" in card.render(m)
    m["habitat"] = None
    assert "Terrain pixels" not in card.render(m)


def test_every_crop_that_was_read_is_recorded(raw, tmp_path, monkeypatch):
    """The local crop covers the first block and not the second."""
    west = Grid(BNG, 1000, BOX.xmin, BOX.ymin, BOX.xmin + 5000, BOX.ymax)
    url, calls = "http://example.invalid/a.tif", []
    monkeypatch.setattr(ground.rasters, "covers", lambda p, g: "EPSG" in str(p) or g.xmax <= west.xmax)

    def crop(u, g, tmp):
        calls.append(g)
        tif(tmp, np.ones((2, 2), "uint8"), g.transform, g.crs)

    monkeypatch.setattr(ground.rasters, "crop_remote", crop)
    raw.download, raw.reach = True, BOX
    read = {str(ground.cropped(raw, "chelsa_v21", "chelsa_v21/tas_01.tif", url, g)) for g in (west, BOX)}
    listed = {str(raw.find(r)) for r in raw.used["chelsa_v21"]}
    assert read == listed and calls == [BOX]
    wide = Grid(BNG, 1000, BOX.xmin - 50_000, BOX.ymin, BOX.xmax, BOX.ymax)
    ground.cropped(raw, "chelsa_v21", "chelsa_v21/pr_01.tif", url, wide)
    assert calls[-1] == wide


def test_a_box_without_terrain_says_so(raw, tmp_path):
    with pytest.raises(ValueError, match="no terrain"):
        cut(Grid(BNG, 1000, X0 + 60_000, Y0, X0 + 63_000, Y0 + 3000), "open", tmp_path / "out", raw)
    assert not (tmp_path / "out/open").exists()
