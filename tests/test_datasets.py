"""Fields with their axes named, and as maps (datasets.py)."""

import socket
import subprocess
import sys
import time

import numpy as np
import pytest
import rasterio
from conftest import BOX

import wold
from wold import datasets


def test_tiles_keep_every_value_and_say_where_it_lies(store):
    root, m, _ = store
    d, t = datasets.tiles(root), wold.fetch(m["bounds"], root=root)
    assert len(d.data_vars) == len(t.fields)
    np.testing.assert_array_equal(d.pr.sel(x=BOX.xmin + 2500, y=BOX.ymax - 1500), t.fields["pr"][1, 2])
    np.testing.assert_array_equal(d.site_fraction_by_class.sel({"class": t.classes[2]["name"]}), t.fields["site_fraction[class]"][..., 2])
    assert d.attrs["crs"] == "EPSG:27700" and d.pr.attrs["units"]


def test_water_in_one_call_is_the_engines(store):
    root, m, _ = store
    d, t = datasets.average_water(root), wold.fetch(m["bounds"], root=root)
    assert d.water_depth.dims == ("y", "x", "class", "month")
    r, c = (int(v[0]) for v in np.nonzero(d.water_depth.notnull().any(("class", "month")).values))
    p, f = wold.read_cells(root, m["bounds"], [r], [c])
    e = wold.Engine(p, ["simple"], ["simple"], ["on"])
    for _ in range(datasets.SETTLED):
        y = e.year({k: np.asarray(f[k], float)[None] for k in ("tas", "pr", "pet")})
    here = t.fields["site_fraction[class]"][r, c] > 0
    assert here.any()
    np.testing.assert_allclose(d.water_depth[r, c].values[here], y["water_depth"][0, 0][here], rtol=1e-5)
    assert np.isnan(d.water_depth[r, c].values[~here]).all()


def test_fine_cells_are_worked_by_the_square(raw, tmp_path):
    from wold.cut import cut
    from wold.grid import Grid

    box = Grid(BOX.crs, 500, BOX.xmin + 3000, BOX.ymin + 2000, BOX.xmin + 6000, BOX.ymin + 5000)
    cut(box, "open", tmp_path, raw, habitat_preset="mosaic")
    d = datasets.average_water(tmp_path)
    assert d.water_depth.shape[:2] == (6, 6) and d.water_depth.notnull().any()
    v = d.water_depth.isel(month=0).values
    for r, c in np.ndindex(3, 3):  # the same kind of ground of one square has one water
        square = v[2 * r : 2 * r + 2, 2 * c : 2 * c + 2].reshape(4, -1)
        for k in square.T:
            assert len(np.unique(k[np.isfinite(k)])) <= 1


def test_a_map_comes_back_as_it_went(store, tmp_path):
    root, *_ = store
    d = datasets.tiles(root)
    datasets.to_geotiff(d.pr, tmp_path / "pr.tif", d.crs)
    with rasterio.open(tmp_path / "pr.tif") as f:
        assert f.count == 12 and f.descriptions[2] == "pr, month 3" and tuple(f.bounds) == BOX.bounds and f.crs.to_epsg() == 27700
        np.testing.assert_array_equal(f.read(3), d.pr.sel(month=3).values)
    with pytest.raises(ValueError, match="crs"):
        datasets.to_geotiff(d.pr, tmp_path / "no.tif")
    with pytest.raises(ValueError, match="evenly"):
        datasets.to_geotiff(d.pr.isel(x=[0, 1, 5]), tmp_path / "no.tif", d.crs)


@pytest.mark.filterwarnings("ignore:today's ground")
def test_from_an_address_to_a_run_is_the_run_from_the_folder(store):
    root, m, _ = store
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", str(root)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        near, far = (wold.MapGround(v, m["bounds"]) for v in (root, f"http://127.0.0.1:{port}"))
        assert near.settings()["given"]["store"]["mark"] == far.settings()["given"]["store"]["mark"]
        water = datasets.average_water(f"http://127.0.0.1:{port}")
    finally:
        srv.terminate()
    a, b = near.forcing(range(1)), far.forcing(range(1))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert water.equals(datasets.average_water(root))
    d = datasets.of_run(near, a, range(1))
    np.testing.assert_array_equal(d.x, water.x)
    np.testing.assert_array_equal(d.y, water.y)
