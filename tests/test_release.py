"""Failed, empty and fine-terrain cuts, and what a store says about itself."""


import numpy as np
import pytest
from conftest import BOX, tif

import wold
from wold.grid import Grid
from wold.sources import ChecksumError, ground

BNG = "EPSG:27700"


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
