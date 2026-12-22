import numpy as np
import pytest
from test_engine import PLACES

from wold.engine.chemistry import Chemistry, calcite_ph, organic
from wold.engine.params import EXCHANGE, ORGANIC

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


# Stutter et al. 2011, table 3: medians of soil water at three Scottish and Pennine sites. H uM; Na, K, Ca, Mg, Al,
# NO3-N, Cl, SO4-S, carbon mg/l. Medians of separate series, so their charge need not balance exactly; iron left out.
@pytest.mark.parametrize("h,na,k,ca,mg,al,no3,cl,so4,doc", [(75.89, 4.95, 0.58, 0.30, 0.40, 0.61, 0.03, 6.79, 1.13, 18.04),
                                                          (65.05, 4.53, 0.85, 0.79, 0.57, 0.75, 0.05, 6.63, 1.21, 17.44)])
def test_organic_charge_at_measured_carbon_suits_podzol_water(h, na, k, ca, mg, al, no3, cl, so4, doc):
    """Chose between two published models; not an independent check, nor one of how much carbon is dissolved."""
    ph = 6 - np.log10(h)
    gap = h / 1000 + na / 22.99 + k / 39.1 + ca / 20.04 + mg / 12.15 - no3 / 14 - cl / 35.45 - so4 / 16.03
    charge = {name: organic(ph, doc, 0.0, *m) for name, m in ORGANIC.items()}
    assert gap * 0.9 < charge["oliver"] < gap + 3 * al / 26.98
    assert charge["santore"] < gap / 5


@pytest.mark.parametrize("carbonate", [0.0, 0.01])
def test_solver_closes_and_no_layer_holds_more_than_it_can(carbonate):
    c = soil(carbonate=np.full((N, 2), carbonate))
    for _ in range(1500):
        c.year(RAIN, DRAIN)
    assert c.unsolved.max() < 1e-8
    assert c.base_saturation.max() <= 1 + 1e-12 and not c.stagnant.any()


def test_without_drainage_nothing_leaves_and_the_layer_is_flagged():
    c, still = soil(carbonate=np.zeros((N, 2))), DRAIN * [1.0, 0.0]
    for _ in range(3000):
        c.year(RAIN, still)
    on = PLACES.area > 0
    assert np.all(c.stagnant[:, on][..., 1]) and not c.stagnant[..., 0].any()
    assert np.all(c.last[..., 1, 3] == 0)
    assert np.all(c.base_saturation <= 1 + 1e-12) and np.nanmax(c.ph) <= c.limit.max() + 1e-9
    assert np.abs(c.residual()).max() < 1e-7 and c.unsolved.max() < 1e-8


def test_measured_works_at_every_level():
    assert np.isfinite(soil(level="off").measured()[:, PLACES.area > 0]).any()
