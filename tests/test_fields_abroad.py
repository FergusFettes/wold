"""Fields abroad: demand by land, and the measures."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import fields_abroad as fa  # noqa: E402

LAND = pd.DataFrame({"wood": [0.0, 0.5, 0.0], "grass": [1.0, 0.0, 0.0], "crops": [0.0, 0.5, 1.0], "towns": [0.0, 0.0, 0.0]})


def test_grass_asks_as_grass_and_all_crops_ask_as_the_crop():
    got = fa.thirst("fields", "CAMELS-DE", LAND)[:, 0]
    assert np.allclose(got[0], 1) and np.allclose(got[2], fa.CROP) and np.allclose(got[1], (1 + fa.CROP) / 2)


def test_wood_leaves_its_share_out_of_the_open_ground():
    a, b = (fa.thirst(k, "CAMELS-DK", LAND)[:, 0] for k in ("as grown", "wood"))
    assert np.allclose(b[1], a[2])


def test_crops_sown_are_whole():
    assert all(sum(v) == pytest.approx(1) and len(v) == len(fa.GROWN) for v in fa.SOWN.values())


def test_a_river_that_is_wold_has_no_miss():
    off, on = np.random.default_rng(1).gamma(3, 10, (4, 12, 12)), np.ones((4, 12), bool)
    flow = (1 - fa.sc.SHARE) * off + fa.sc.SHARE * fa.sc.waited(off, fa.sc.SLOW)
    m = fa.measures(off, on, flow, fa.sc.shape(flow, on))
    assert np.allclose(m["month"], 0) and np.allclose(m["swing"], 0) and np.allclose(m["year"], 1, atol=0.05)


def test_passing_rain_leaves_earlier_and_grass_is_as_before():
    rng = np.random.default_rng(2)
    tas, pr, pet = np.full((3, 2, 12), 9.0), rng.gamma(4, 18, (3, 2, 12)), np.full((3, 2, 12), 45.0)
    was = fa.leaves(tas, pr, pet)
    assert np.allclose(was, fa.sc.leaves(tas, pr, pet))
    assert fa.leaves(tas, pr, pet, passes=2.0).sum() > was.sum()
