import json
import types

import conftest
import numpy as np
import pytest
import rasterio
import requests
from rasterio.errors import RasterioIOError

from wold.grid import Grid
from wold.sources import ChecksumError, Raw, fetching, load_registry, rasters

BOX = Grid("EPSG:27700", 100.0, 0.0, 0.0, 1000.0, 1000.0)


def test_a_file_that_comes_without_its_projection_is_read_again(tmp_path, monkeypatch):
    real, a = rasterio.open, np.arange(400, dtype="float32").reshape(20, 20)
    with real(tmp_path / "far.tif", "w", driver="GTiff", dtype="float32", count=1, width=20, height=20, crs=BOX.crs, transform=rasterio.transform.from_origin(-500, 1500, 100, 100)) as f:
        f.write(a, 1)
    calls = []

    class Half:
        crs = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    def opened(path, *more, **kw):
        if str(path).startswith("/vsicurl/"):
            calls.append(path)
            return Half() if len(calls) < broken else real(tmp_path / "far.tif")
        return real(path, *more, **kw)

    monkeypatch.setattr(rasters.rasterio, "open", opened)
    monkeypatch.setattr(rasters.time, "sleep", lambda s: None)
    broken = 3
    rasters.crop_remote("https://x/far.tif", BOX, tmp_path / "near.tif")
    assert len(calls) == 3
    with real(tmp_path / "near.tif") as f:
        assert f.crs == BOX.crs and f.read(1)[4, 4] == a[5, 5]  # four pixels of margin
    broken = 99
    with pytest.raises(RasterioIOError, match="without its projection"):
        rasters.crop_remote("https://x/far.tif", BOX, tmp_path / "never.tif")
    assert not (tmp_path / "never.tif").exists()


def test_a_file_in_a_larger_unit_is_kept_in_the_old_one(tmp_path, monkeypatch):
    real, a = rasterio.open, np.full((20, 20), 143, "uint16")
    a[5, 5] = 65535
    with real(tmp_path / "far.tif", "w", driver="GTiff", dtype="uint16", count=1, width=20, height=20, crs=BOX.crs, transform=rasterio.transform.from_origin(-500, 1500, 100, 100), nodata=65535) as f:
        f.write(a, 1)
    monkeypatch.setattr(rasters.rasterio, "open", lambda path, *more, **kw: real(tmp_path / "far.tif" if str(path).startswith("/vsicurl/") else path, *more, **kw))
    rasters.crop_remote("https://x/far.tif", BOX, tmp_path / "near.tif", times=100)
    with real(tmp_path / "near.tif") as f:
        near = f.read(1)
    assert near.dtype == "uint16" and near[4, 4] == 65535 and (np.delete(near.ravel(), 4 * near.shape[1] + 4) == 14300).all()
    with pytest.raises(ValueError, match="do not fit"):
        rasters.crop_remote("https://x/far.tif", BOX, tmp_path / "never.tif", times=1000)


def test_sunshine_alone_is_asked_for_a_hundredfold(raw, monkeypatch):
    from wold.sources import climate

    asked, real = {}, climate.cropped
    monkeypatch.setattr(climate, "cropped", lambda r, s, rel, url, grid, times=1: asked.setdefault(url.rsplit("CHELSA_", 1)[1].split("_")[0], set()).add(times) or real(r, s, rel, url, grid, times))
    climate.chelsa_v21(raw, conftest.BOX)
    assert asked == {"tas": {1}, "pr": {1}, "tasmin": {1}, "tasmax": {1}, "rsds": {100}}


def test_every_source_says_how_it_is_had():
    for name, v in load_registry().items():
        assert v["had"], name
        if v["had"] == "command":
            assert all(f["url"].startswith("https://") for f in fetching.files(name)) and fetching.files(name), name
            assert v["mb"] > 0
    assert all(load_registry()[s]["had"] in ("command", "cut") for sources in fetching.FOR.values() for s in sources)


def test_a_collection_is_read_by_the_page_and_a_broken_page_again(monkeypatch):
    asked = []

    def get(url, params, **kw):
        asked.append((params["offset"], params["limit"]))
        if len(asked) == 2:
            raise requests.ConnectionError("dropped")
        n = range(params["offset"], min(params["offset"] + params["limit"], 600))
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"features": list(n), "numberMatched": 600})

    monkeypatch.setattr(fetching.requests, "get", get)
    monkeypatch.setattr(fetching.time, "sleep", lambda s: None)
    assert fetching.pages("https://x/items")["features"] == list(range(600))
    assert asked == [(0, 250), (250, 250), (250, 125), (375, 250)]


def test_what_a_command_may_not_fetch_says_why(tmp_path):
    raw = Raw([tmp_path / "raw"])
    with pytest.raises(ValueError, match="by hand: CEDA"):
        fetching.fetch(raw, "hadukgrid")
    with pytest.raises(ValueError, match="by itself"):
        fetching.fetch(raw, "chelsa_v21")


def test_a_new_edition_is_taken_only_when_asked(tmp_path, monkeypatch):
    raw = Raw([tmp_path / "raw"])
    monkeypatch.setattr(fetching, "pages", lambda url: {"type": "FeatureCollection", "features": [1]})
    with pytest.raises(ChecksumError):
        fetching.fetch(raw, "bgs625k")
    fetching.fetch(raw, "bgs625k", newer=True)
    p = raw.get("bgs625k", "bgs/bedrock625k.geojson")
    assert json.loads(p.read_text())["features"] == [1] and "bgs/bedrock625k.geojson" in raw.lock()
