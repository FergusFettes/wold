"""Failed, empty and fine-terrain cuts, and what a store says about itself."""


import pytest
from conftest import tif

import wold
from wold.sources import ChecksumError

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
