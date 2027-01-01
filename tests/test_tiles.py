import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import BOX, height

import wold
from wold.cut import _pixel_grid, cut
from wold.grid import Grid, utm_grid
from wold.sources.ground import _drained_length, cut_off
from wold.store import fetch


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def crop(t, g):
    r, c = round((t.grid.ymax - g.ymax) / g.res), round((g.xmin - t.grid.xmin) / g.res)
    return {k: v[r:r + g.shape[0], c:c + g.shape[1]] for k, v in t.fields.items()}


SUB = Grid(BOX.crs, 1000, BOX.xmin + 3000, BOX.ymin + 2000, BOX.xmin + 8000, BOX.ymin + 6000)


def test_values_follow_the_sources(store):
    root, m, _ = store
    t = wold.fetch(BOX.bounds, "open", root)
    ny, nx = BOX.shape
    x = BOX.xmin + 25 + 50 * np.arange(nx * 20)
    y = BOX.ymax - 25 - 50 * np.arange(ny * 20)
    z = height(*np.meshgrid(x, y)).reshape(ny, 20, nx, 20).mean((1, 3))
    np.testing.assert_allclose(t.fields["elevation"], z, atol=0.01)
    assert (t.fields["land_fraction"][-1] == 0).all() and (t.fields["land_fraction"][0] == 1).all()
    assert t.fields["bedrock_class"][0, 0] == 1 and t.fields["bedrock_class"][0, -1] == 3
    assert t.fields["superficial_class"][0, 5] == 4 and t.fields["superficial_class"][0, 0] == 0
    np.testing.assert_allclose(t.fields["pr"][0, -1], 90, atol=0.01)  # CHELSA
    np.testing.assert_allclose(t.fields["pr"][0, 0], 84.2, atol=0.1)  # HadUK-Grid
    assert 0 < m["fields"]["tas"]["sources"]["chelsa_v21"] < 0.5
    west = t.fields["aspect"][5, 1]  # the western side falls east
    assert 45 < west < 135


def test_manifest_declares_blocks_and_missing(store):
    root, m, _ = store
    assert m["fields"]["depth_to_bedrock"]["status"] == "missing"
    assert m["fields"]["soil_depth"]["confidence"] == "prior"
    assert len(m["blocks"]) == len(list((root / "open").rglob("*.tif")))
    wold.fetch(BOX.bounds, "open", root, verify=True)


def test_fetch_equals_crop_and_reads_only_what_it_needs(store):
    root, m, _ = store
    whole, part = wold.fetch(BOX.bounds, "open", root), wold.fetch(SUB.bounds, "open", root)
    same(part.fields, crop(whole, SUB))
    assert len(set(part.blocks_read)) == len(part.blocks_read) < len(m["blocks"])


def test_cut_of_a_part_equals_part_of_the_cut(store, raw, tmp_path):
    root, _, _ = store
    cut(SUB, "open", tmp_path, raw, block=3)
    part = wold.fetch(SUB.bounds, "open", tmp_path)
    whole = crop(wold.fetch(BOX.bounds, "open", root, groups=("static", "climate")), SUB)
    same(part.fields, whole)


def test_fetch_over_http(store):
    root, *_ = store
    # A separate process: GDAL holds the GIL while it waits, which would starve a server thread.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", str(root)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        far = wold.fetch(SUB.bounds, "open", f"http://127.0.0.1:{port}")
    finally:
        srv.terminate()
    same(far.fields, wold.fetch(SUB.bounds, "open", root).fields)


def test_fetch_refuses_wrong_boxes_and_profiles(store):
    root, *_ = store
    with pytest.raises(ValueError, match="outside"):
        wold.fetch((0, 0, 1000, 1000), "open", root)
    with pytest.raises(ValueError, match="multiple"):
        wold.fetch((BOX.xmin + 1, *BOX.bounds[1:]), "open", root)
    with pytest.raises(FileNotFoundError):
        wold.fetch(BOX.bounds, "noncommercial", root)


def test_outside_britain_declares_what_is_missing(raw, tmp_path, davos_box):
    # The fixture CHELSA stops short of the Alps, so the climate is missing too.
    m = cut(davos_box, "open", tmp_path, raw, habitat_preset="mosaic")
    gone = {k for k, v in m["fields"].items() if v["status"] == "missing"}
    assert {"bedrock_class", "superficial_class", "base_status", "depth_to_bedrock", "base_status[class]"} <= gone
    t = wold.fetch(davos_box.bounds, "open", tmp_path)
    assert not gone & {k for k, v in t.fields.items() if np.isfinite(v).any()}
    assert np.nanmin(t.fields["elevation"]) > 500


def test_existing_store_is_kept_unless_told(store, raw):
    root, *_ = store
    with pytest.raises(FileExistsError):
        cut(BOX, "open", root, raw)


def test_lattice_matches_landsims_national_window():
    g = Grid("EPSG:27700", 1000, 360_000, 255_000, 600_000, 530_000)
    assert {k: g.lattice[k] for k in ("y0", "x0", "NY", "NX")} == {"y0": 710, "x0": 610, "NY": 1300, "NX": 1100}
    assert utm_grid(9.6, 46.6, 10.2, 47.0, 1000).crs == "EPSG:32632"


@pytest.mark.parametrize("width_rule", ["hey", "rhs"])
def test_cut_split_by_basin_equals_the_whole(raw, tmp_path, width_rule):
    from wold.cut import habitats, plan_sources

    _, plan = plan_sources(BOX, None, None)
    rain = 200 + np.arange(144.0).reshape(12, 12)
    for mode in ("present", "natural"):
        whole, a = habitats(raw, BOX, plan, "mosaic", runoff=rain, width_rule=width_rule, water_mode=mode)
        parts, b = habitats(raw, BOX, plan, "mosaic", runoff=rain, width_rule=width_rule, water_mode=mode, scratch=tmp_path, group_px=64, block=5)
        assert whole.keys() == parts.keys()
        for k in whole:
            np.testing.assert_array_equal(whole[k], parts[k], err_msg=f"{mode} {k}")
        assert a == b
        if width_rule == "rhs":
            default, _ = habitats(raw, BOX, plan, "mosaic", runoff=rain, water_mode=mode)
            assert not np.array_equal(default["site_fraction"], whole["site_fraction"], equal_nan=True)
    assert not list(tmp_path.glob("split-*"))


def test_weald_is_not_a_runtime_dependency():
    src = Path(wold.__file__).parent
    uses = re.compile(r"^\s*(import|from)\s+weald\b|import_module\(.weald|__import__\(.weald", re.M)
    assert uses.search("    from weald.core import x") and not uses.search("# as in weald")
    assert not [p for p in src.rglob("*.py") if uses.search(p.read_text())]


def test_mapped_rock_limits_the_soil_of_every_habitat(raw, tmp_path):
    cut(BOX, "noncommercial", tmp_path / "rock", raw, use={"depth": ["bgs_sdtm"]}, habitat_preset="mosaic")
    cut(BOX, "noncommercial", tmp_path / "none", raw, habitat_preset="mosaic")
    a, b = (wold.fetch(BOX.bounds, "noncommercial", tmp_path / k).fields for k in ("rock", "none"))
    rock, soil, before = a["depth_to_bedrock"][..., None], a["soil_depth[class]"], b["soil_depth[class]"]
    assert (before > rock).any()
    np.testing.assert_allclose(soil, np.minimum(before, rock), rtol=1e-6)


def test_a_river_cut_off_by_the_window_is_reported(raw, tmp_path):
    a, b = np.array([0, 1, 1, 2]), np.array([1, 2, 3, 3])  # a river that parts and joins
    km = np.array([4.0, 1.0, 1.0, 1.0])[:, None]
    np.testing.assert_allclose(_drained_length(a, b, km)[:, 0], [4, 3, 3, 4])

    south = Grid(BOX.crs, 1000, 409_000, 407_000, 411_000, 409_000)
    share, name = cut_off(raw, south, (400_000, 400_000, 420_000, 420_000))
    assert np.nanmax(share) == 0 and name == ""
    share, name = cut_off(raw, south, (400_000, 400_000, 420_000, 415_000))
    assert np.nanmax(share) == 1 and name == "River Made"
    with pytest.warns(UserWarning, match="River Made"):
        m = cut(BOX, "open", tmp_path / "cut", raw, habitat_preset="mosaic")
    assert m["habitat"]["cut_off_rivers"]["cells"] > 0
    assert "cut off from part of its catchment" in (tmp_path / "cut/open/CARD.md").read_text()


def test_smoothed_heights_do_not_depend_on_the_box(raw):
    from conftest import X0, Y0

    from wold.sources.terrain import os_terrain50, os_terrain50_smooth

    big = Grid("EPSG:27700", 12.5, X0 + 4000, Y0 + 8000, X0 + 12_000, Y0 + 14_000)
    small = Grid("EPSG:27700", 12.5, X0 + 9000, Y0 + 9000, X0 + 11_000, Y0 + 11_000)
    a, b = os_terrain50_smooth(raw, big), os_terrain50_smooth(raw, small)
    assert np.allclose(a[240:400, 400:560], b, atol=1e-6)
    coarse = os_terrain50(raw, Grid("EPSG:27700", 50, *small.bounds))
    assert np.abs(b.reshape(40, 4, 40, 4).mean((1, 3)) - coarse).max() < 0.5


def test_cells_of_25_and_50_m_share_their_wetness(raw, tmp_path):
    from conftest import X0, Y0

    box, got = (X0 + 10_000, Y0 + 12_000, X0 + 11_000, Y0 + 13_000), {}
    for res in (25, 50):
        m = cut(Grid("EPSG:27700", res, *box), "open", tmp_path / str(res), raw, habitat_preset="mosaic", terrain="os_terrain50_smooth")
        f = fetch(box, "open", tmp_path / str(res)).fields
        got[res] = np.nan_to_num(f["wetness[class]"] * f["site_fraction[class]"])[..., 3:].sum(-1) / np.maximum(f["site_fraction[class]"][..., 3:].sum(-1), 1e-9)
    assert {"os_terrain50", "os_terrain50_smooth"} <= set(m["sources"])
    land = got[50] > 0
    assert np.allclose(got[25][::2, ::2][land], got[50][land], rtol=0.2)
    x, y = (v // 600 * 600 for v in box[:2])
    for terrain, res in (("os_terrain50_smooth", 40), ("os_terrain50_smooth", 30), ("ea_lidar", 30)):
        with pytest.raises(ValueError, match="evenly"):
            _pixel_grid(Grid("EPSG:27700", res, x, y, x + 600, y + 600), terrain)
    for terrain, res in (("os_terrain50_smooth", 25), ("os_terrain50_smooth", 50), ("ea_lidar", 20), ("ea_lidar", 40), ("ea_lidar", 50)):
        fine, _, _ = _pixel_grid(Grid("EPSG:27700", res, x, y, x + 600, y + 600), terrain)
        assert all(n * fine.res % 50 == 0 for n in fine.shape)
    with pytest.raises(ValueError, match="share their wetness"):
        cut(Grid("EPSG:27700", 25, box[0] + 25, box[1], box[0] + 525, box[1] + 500), "open", tmp_path / "x", raw, habitat_preset="mosaic", terrain="os_terrain50_smooth")


def test_the_card_of_a_small_cell_says_that_water_wants_a_kilometre(store):
    from wold.card import faults

    m = store[1]
    assert m["res"] == 1000 and not any("valley floor" in v for v in faults(m))
    assert any("valley floor" in v for v in faults(m | {"res": 100}))


def test_lidar_pixels_of_12_m_are_means_of_the_ground_they_cover(monkeypatch, tmp_path):
    import rasterio
    from affine import Affine

    from wold.sources import terrain

    z = np.random.default_rng(2).uniform(0, 50, (500, 500)).astype("f4")
    with rasterio.open(tmp_path / "t.tif", "w", driver="GTiff", dtype="float32", count=1, width=500, height=500, crs="EPSG:27700", transform=Affine(10, 0, 400_000, 0, -10, 405_000), nodata=-9999) as f:
        f.write(z, 1)

    class Held:
        exists = staticmethod(lambda rel: True)
        get = staticmethod(lambda source, rel: tmp_path / "t.tif")

    box = (400_100, 400_100, 400_200, 400_200)
    ten, twelve = (terrain.ea_lidar(Held, Grid("EPSG:27700", r, *box)) for r in (10, 12.5))
    assert twelve.shape == (8, 8) and twelve.mean() == pytest.approx(ten.mean())
    assert twelve[0, 0] == pytest.approx((ten[0, 0] * 100 + ten[0, 1] * 25 + ten[1, 0] * 25 + ten[1, 1] * 6.25) / 156.25)
    with pytest.raises(ValueError, match="multiple"):
        terrain.ea_lidar(Held, Grid("EPSG:27700", 25 / 3, 400_100, 400_100, 400_200, 400_200))


def test_rhs_cut_records_the_fitted_bank_rule(raw, tmp_path):
    from wold import rivers

    with pytest.warns(UserWarning, match="River Made"):
        m = cut(BOX, "open", tmp_path, raw, habitat_preset="mosaic", width_rule="rhs", beds="pixel")
    card = (tmp_path / "open/CARD.md").read_text()
    assert "River Habitat Survey" in card and "bankfull_x_mean" not in card
    params = m["habitat_params"]
    assert "bed_reach_m" not in params and "bed_reach_m" not in card
    assert "bank_top_min_width_m" in params and "bank_top_min_width_m" in card
    assert "bankfull_x_mean" not in params and "width_coef" not in params
    for key in ("bankfull_at_mean", "bankfull_exp"):
        assert params[key] == dict(zip(("value", "source"), rivers.PARAMS[key], strict=True))


@pytest.mark.parametrize(("width_rule", "heights"), [("hey", "water"), ("rhs", "water"), ("rhs", "ground"), ("hey", "ground")])
def test_survey_credit_follows_the_fitted_parameters(raw, tmp_path, width_rule, heights):
    with pytest.warns(UserWarning, match="River Made"):
        m = cut(BOX, "open", tmp_path, raw, habitat_preset="mosaic", width_rule=width_rule, heights=heights)
    report = (tmp_path / "open/LICENCE.md").read_text()
    assert {s for s, v in m["sources"].items() if v["files"]} == {s for s, files in raw.used.items() if files}
    expected = []
    if heights == "water":
        expected.extend(["bank_top_coef", "bank_top_exponent"])
    if width_rule == "rhs":
        expected.extend(["bankfull_at_mean", "bankfull_exp"])
    card = (tmp_path / "open/CARD.md").read_text()
    params = m["habitat_params"]
    assert ("Bankfull widths use" in card) == (width_rule == "rhs")
    assert ("Bank heights use" in card) == (heights == "water")
    for key in ("bank_top_coef", "bank_top_exponent", "bank_top_min_width_m", "bed_reach_m"):
        assert (key in params) == (heights == "water")
    detail = next(line for line in card.splitlines() if line.startswith("- `height_over_stream[class]`"))
    assert detail.count("`river_carve_m`") == 1
    for key in ("bed_reach_m", "bank_top_min_width_m", "bankfull_x_mean"):
        assert (key in detail) == (key in params)
    assert ("rhs" in m["sources"]) == ("(`rhs`)" in report) == bool(expected)
    if expected:
        survey = m["sources"]["rhs"]
        assert survey["fitted_params"] == expected
        assert survey["files"] == {} and not raw.used.get("rhs")
        assert survey["licence"]["attribution"] in report
        assert all(key in report and key in m["habitat_params"] for key in expected)
