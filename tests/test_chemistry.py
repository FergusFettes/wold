import numpy as np
import pytest
from test_engine import PLACES

from wold.engine.chemistry import Chemistry, calcite_ph
from wold.engine.params import EXCHANGE

LITTER = np.array([0.0, 0.05, 0.35])
N = len(PLACES.names)
ROCKS, COVERS = ["chalk", "mudstone", "sandstone"][:N], ["none", "till", "blown_sand"][:N]
SHAPE = (len(LITTER), *PLACES.area.shape)
RAIN, DRAIN = np.full(SHAPE[:2], 0.9), np.stack([np.full(SHAPE, 0.6), np.full(SHAPE, 0.4)], -1)


def soil(**k):
    k = {"start": 0.9, "carbonate": np.full((N, 2), 0.01)} | k
    return Chemistry(PLACES, ROCKS, COVERS, np.full(N, 9.0), LITTER, **k)


def test_calcite_ph_in_plain_air():
    assert calcite_ph(10**-3.5, 25.0) == pytest.approx(8.3, abs=0.05)  # activity effects left out


@pytest.mark.parametrize("acid", [0.0, 0.1])
def test_bases_balance_through_carbonate_loss_and_edits(acid):
    c = soil(acid=np.full(3, acid))
    for y in range(2000):
        c.year(RAIN, DRAIN)
        if y == 1000:
            assert np.all(c.edit("bases", -1.0, "harvest") <= 0)
            c.edit("carbonate", 5.0, "liming")
    assert np.abs(c.residual()).max() < 1e-7
    assert np.nanmin(c.state["bases"]) >= 0 and np.all(c.base_saturation <= 1)
    assert (c.state["carbonate"] == 0).any()


def test_halving_the_step_changes_little():
    a, b = soil(), soil()
    on = PLACES.area > 0
    gap = np.max([np.abs(a.year(RAIN, DRAIN)["ph"] - b.year(RAIN, DRAIN, steps=2)["ph"])[:, on].max() for _ in range(1500)][50:])
    late = np.abs(a.ph - b.ph)[:, on].max()
    assert late < 0.02 and gap < 0.6  # the wide gaps fall in the one year in which a layer runs out of carbonate


def test_richer_litter_and_less_drainage_keep_soil_less_acid():
    wet, dry = soil(carbonate=np.zeros((N, 2))), soil(carbonate=np.zeros((N, 2)))
    for _ in range(500):
        wet.year(RAIN, DRAIN)
        dry.year(RAIN, DRAIN / 3)
    on = PLACES.area > 0
    top = wet.ph[:, on][..., 0]
    assert np.all(np.diff(top, axis=0) > 0)
    assert np.all(dry.base_saturation[:, on] >= wet.base_saturation[:, on] - 1e-9)


def test_off_holds_ph_at_the_base_status():
    b = np.full(PLACES.area.shape, 0.25)
    c = soil(level="off", base_status=b)
    assert np.allclose(c.year(RAIN, DRAIN)["ph"], 4.5)
    assert set(EXCHANGE) == {"sand", "loess", "clay", "peat"}
