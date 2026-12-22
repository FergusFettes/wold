"""A cut tile satisfies weald's ground contract through a small adapter. weald is a test-only
dependency; the real reader belongs to weald."""

import json
import os
import pathlib

import numpy as np
import pytest
from conftest import BOX

import wold

contract = pytest.importorskip("weald.ground.contract")
from weald.ground import synthetic  # noqa: E402
from weald.processes import water  # noqa: E402


class TileGround:
    def __init__(self, tile):
        f, lat = dict(tile.fields), tile.grid.lattice
        for k in ("base_status", "base_status[class]"):  # no geology outside Britain
            f.setdefault(k, np.full(f["site_fraction[class]"].shape[:3 if "class" in k else 2], 0.5))
        land = f["land_fraction"] >= 0.5
        self.grid = contract.Grid(*tile.grid.shape, tile.grid.res, land=land, y0=lat["y0"], x0=lat["x0"],
                                  NY=lat["NY"], NX=lat["NX"])
        keys = ("name", "wetness", "treeless", "flood_days", "soil_depth", "scour")
        self.classes = tuple(contract.SiteClass(**{k: c[k] for k in keys}) for c in tile.classes)
        self.f = {k: np.where(np.isfinite(v), v, 0.0) for k, v in f.items()}

    def static(self):
        return {k: self.f[k] for k in ("elevation", "soil_depth", "base_status")}

    def forcing(self, years):
        f, n = self.f, len(self.classes)
        pet = f["pet"]
        d = synthetic.drivers_from_monthly(f["tas"], f["pr"], pet, synthetic.AWC_PER_M * f["soil_depth"])
        top, sub = water.two_layer(f["pr"][..., None, :], pet[..., None, :], f["soil_depth[class]"])
        bundle = {k: np.broadcast_to([getattr(c, k) for c in self.classes], (*self.grid.shape, n)) for k in ("flood_days", "scour")}
        d |= bundle | {"tas": f["tas"], "pr": f["pr"], "pet": pet, "swc_top": top, "swc_sub": sub,
                       "site_fraction": f["site_fraction[class]"], "soil_depth": f["soil_depth[class]"],
                       "base_status": f["base_status[class]"]}
        return {k: np.stack([np.asarray(v)] * len(years)) for k, v in d.items()}

    def accept(self, year, fields):
        pass


@pytest.mark.parametrize("path", [p for p in os.environ.get("WOLD_REAL_TILES", "").split(":") if p] or [None])
def test_real_tile_passes_check_ground(path):
    if path is None:
        pytest.skip("set WOLD_REAL_TILES to store directories, each with an optional @xmin,ymin,xmax,ymax")
    path, _, box = path.partition("@")
    bounds = [float(v) for v in box.split(",")] if box else json.loads((pathlib.Path(path) / "open/manifest.json").read_text())["bounds"]
    g = TileGround(wold.fetch(bounds, "open", path))
    for water_owner in ("supplied", "tracked"):
        contract.check_ground(g, contract.Ownership(soil="tracked", water=water_owner), range(0, 10))
    assert all(np.isfinite(v).all() for v in g.forcing(range(1)).values())


def test_cut_tile_passes_check_ground(store):
    root, *_ = store
    g = TileGround(wold.fetch(BOX.bounds, "open", root))
    assert isinstance(g, contract.Ground)
    contract.check_ground(g, contract.Ownership(soil="tracked", water="supplied"), range(0, 10))
    contract.check_ground(g, contract.Ownership(soil="tracked", water="tracked"), range(0, 10))
    f = g.forcing(range(2))
    assert f["site_fraction"].shape == (2, *BOX.shape, len(g.classes))
    assert all(np.isfinite(v).all() for v in f.values())
    ids = g.grid.global_cells()
    assert len(np.unique(ids)) == ids.size
    assert g.classes[1].name == "riverbank" and g.classes[1].scour > 0


def test_weald_is_not_a_runtime_dependency():
    src = pathlib.Path(wold.__file__).parent
    assert not [p for p in src.rglob("*.py") if "weald" in p.read_text()]
